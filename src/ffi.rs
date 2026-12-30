//! C ABI for embedding the engine in other programs (the Flutter app).
//!
//! Ownership rules:
//! - [`mmte_version`] and [`mmte_last_error`] return pointers owned by
//!   this library. Do NOT free them. The `mmte_last_error` pointer is
//!   valid until the next `mmte_*` call on the same thread.
//! - [`mmte_predict_json`], [`mmte_predict_ensemble_json`],
//!   [`mmte_predict_ensemble_base64_json`], [`mmte_chat_json`],
//!   [`mmte_chat_with_sampling_json`],
//!   [`mmte_model_info_json`], [`mmte_train_text_json`],
//!   [`mmte_train_image_json`], [`mmte_predict_image_json`],
//!   [`mmte_train_audio_json`], [`mmte_predict_audio_json`],
//!   [`mmte_train_forecast_json`],
//!   [`mmte_predict_forecast_json`], [`mmte_tune_json`],
//!   [`mmte_cv_json`], [`mmte_train_ensemble_json`],
//!   [`mmte_explain_json`], [`mmte_explain_ensemble_json`] and
//!   [`mmte_evaluate_json`] return
//!   heap-allocated C strings owned by the caller; free each exactly
//!   once with [`mmte_free_string`].
//! - [`mmte_export_gguf`] returns a heap-allocated byte buffer owned
//!   by the caller; free it exactly once with [`mmte_free_bytes`],
//!   passing back the length it reported through `out_len`.
//! - Input strings and model byte buffers are borrowed for the
//!   duration of the call only.
//!
//! Every function is null-safe and panic-safe (`catch_unwind`): bad
//! input to the JSON functions yields a `{"error": "..."}` JSON
//! string, bad input to [`mmte_export_gguf`] yields null, and both
//! set [`mmte_last_error`] — never a crash across the FFI boundary.
//! This is deliberate — the app treats the native library as an
//! enhancement and falls back to its pure-Dart engine if loading or
//! calling fails.

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::checkpoint::{
    llama_model_from_gguf, parse_model_json, AnyModelFile, ImageModelFile, LlamaModelFile,
    TextModelFile,
};
use crate::cnn::{Cnn, CnnConfig};
use crate::formats::{
    object_field, parse_json_document, qa_prompt, text_records_from_jsonl_str, Json, TextDocument,
};
use crate::gguf::Quantization;
use crate::gguf::{
    architecture, image_from_gguf, mlp_from_gguf, parse_gguf_bytes, text_from_gguf,
    write_gguf_bytes, MetaValue,
};
use crate::gpt::{Gpt, GptConfig, MaskedSequence, SamplingConfig};
use crate::image::{parse_image, ImageDataset};
use crate::llama::{Llama, LlamaConfig};
use crate::rng::Rng;
use crate::serve::{
    ModelRuntime, CHAT_MAX_TOKENS, CHAT_REPETITION_PENALTY, CHAT_TEMPERATURE, CHAT_TOP_K,
    CHAT_TOP_P,
};
use crate::tokenizer::{Tokenizer, BASE_VOCAB, EOS_ID};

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

/// Free a string returned by [`mmte_predict_json`],
/// [`mmte_predict_ensemble_json`], [`mmte_chat_json`],
/// [`mmte_chat_with_sampling_json`],
/// [`mmte_model_info_json`], [`mmte_train_text_json`],
/// [`mmte_train_image_json`] or [`mmte_predict_image_json`]. Null is a
/// no-op. Freeing any other
/// pointer (or freeing twice) is undefined behaviour, as with C `free`.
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
    into_c_string(json)
}

/// Hand a JSON string to the caller (free with [`mmte_free_string`]).
/// Null only if allocating the C string itself fails; the JSON text
/// never contains an interior NUL because [`json_escape`] escapes it.
fn into_c_string(json: String) -> *mut c_char {
    match CString::new(json) {
        Ok(c_string) => c_string.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Largest GGUF model accepted over the FFI boundary. The app holds
/// the picked file's bytes in memory and passes them on every call,
/// so an implausible length is a caller bug, not a model to parse.
const MAX_MODEL_BYTES: usize = 512 * 1024 * 1024;
/// Largest chat question accepted (bytes of UTF-8). The tiny GPT's
/// context window is far smaller; this only bounds tokenizer work.
const MAX_QUESTION_BYTES: usize = 16 * 1024;
/// Fixed generation seed (the CLI `chat` default), so the same model
/// + question always gives the same answer in the app.
const CHAT_SEED: u64 = 42;

/// Borrow the caller's model byte buffer as a slice, with the
/// null/empty/implausible-length checks every GGUF entry point needs.
///
/// # Safety
/// A non-null `ptr` must point to `len` readable bytes that stay
/// valid for the call duration (the documented FFI contract).
unsafe fn borrow_model_bytes<'a>(
    ptr: *const u8,
    len: usize,
    caller: &str,
) -> Result<&'a [u8], String> {
    if ptr.is_null() {
        return Err(format!("{caller}: model_bytes is null"));
    }
    if len == 0 {
        return Err(format!("{caller}: model_bytes is empty"));
    }
    if len > MAX_MODEL_BYTES {
        return Err(format!(
            "{caller}: model is {len} bytes, over the {MAX_MODEL_BYTES}-byte limit"
        ));
    }
    // SAFETY: per this function's contract above.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// Parse GGUF bytes into a validated model of whichever kind the
/// `general.architecture` metadata names — the bytes twin of
/// `checkpoint::load_any_model`, which works from a path. Returns
/// the model plus its architecture string. Foreign GGUF files are
/// a clear error: the custom architectures (`mmte-mlp` / `mmte-gpt`
/// / `mmte-cnn`) plus tiny `llama`-architecture models trained by
/// this engine (capped in `llama_model_from_gguf`; a real Llama
/// download is refused with a pointer at llama.cpp).
fn any_model_from_gguf_bytes(bytes: &[u8]) -> Result<(AnyModelFile, String), String> {
    let file = parse_gguf_bytes(bytes).map_err(|e| e.to_string())?;
    let arch = architecture(&file).map(|a| a.to_owned());
    let model = match arch.as_deref() {
        Some("mmte-mlp") => AnyModelFile::Mlp(mlp_from_gguf(&file).map_err(|e| e.to_string())?),
        Some("mmte-gpt") => AnyModelFile::Text(text_from_gguf(&file).map_err(|e| e.to_string())?),
        Some("mmte-cnn") => AnyModelFile::Image(image_from_gguf(&file).map_err(|e| e.to_string())?),
        Some("llama") => {
            AnyModelFile::Llama(llama_model_from_gguf(&file).map_err(|e| e.to_string())?)
        }
        Some("mmte-audio") => {
            AnyModelFile::Audio(crate::gguf::audio_from_gguf(&file).map_err(|e| e.to_string())?)
        }
        Some("mmte-forecast") => AnyModelFile::Forecast(
            crate::gguf::forecast_from_gguf(&file).map_err(|e| e.to_string())?,
        ),
        Some("mmte-ensemble") => {
            return Err(
                "gguf: this is an ensemble bundle (mmte-ensemble); predict it with \
                 mmte_predict_ensemble_json / mmte_predict_ensemble_base64_json \
                 (mmte_model_info_json describes it)"
                    .into(),
            )
        }
        Some(other) => {
            return Err(format!(
                "gguf: architecture {other:?} is not an Mm AI Train Engine model \
                 (expected mmte-mlp/mmte-ensemble/mmte-gpt/mmte-cnn/mmte-audio/mmte-forecast/llama); other GGUF runners' models \
                 cannot be loaded by this engine"
            ))
        }
        None => return Err("gguf: missing general.architecture metadata".into()),
    };
    Ok((model, arch.expect("architecture checked above")))
}

fn model_info_inner(bytes: &[u8]) -> Result<String, String> {
    // Ensemble bundles have no AnyModelFile variant; describe them
    // through the same runtime info body the web server serves
    // (kind "ensemble", features/classes/outputs, member count) so
    // the app Bot page can build its feature form before predicting
    // with mmte_predict_ensemble_json.
    if crate::ensemble::is_ensemble_gguf(bytes) {
        let ensemble =
            crate::ensemble::load_ensemble_gguf_bytes(bytes).map_err(|e| e.to_string())?;
        let runtime = ModelRuntime::new_ensemble(ensemble).map_err(|e| e.to_string())?;
        let info = runtime.info_json();
        let body = info.strip_suffix('}').unwrap_or(&info);
        // info_json already carries architecture mmte-ensemble.
        return Ok(format!("{body},\"is_text\":false}}"));
    }
    let (model, arch) = any_model_from_gguf_bytes(bytes)?;
    // Building the runtime validates the model end to end (tokenizer
    // + GPT for text, MLP shapes for tabular), so a model that
    // reports info here is one chat/predict can actually run.
    let runtime = ModelRuntime::new(model).map_err(|e| e.to_string())?;
    let is_text = runtime.kind() == "text";
    // Reuse the web server's /api/info body (kind, name, task, config
    // fields) and add the two fields the app needs to decide whether
    // this file can chat: architecture + is_text.
    let info = runtime.info_json();
    let body = info.strip_suffix('}').unwrap_or(&info);
    // Text info already carries "architecture" (mmte-gpt / llama,
    // from serve::info_json — one source of truth); only append it
    // for the kinds whose info body lacks it (mlp / image).
    if info.contains("\"architecture\"") {
        Ok(format!("{body},\"is_text\":{is_text}}}"))
    } else {
        Ok(format!(
            "{body},\"architecture\":{},\"is_text\":{is_text}}}",
            json_escape(&arch)
        ))
    }
}

/// Describe a GGUF model held in memory, so the app can validate a
/// picked file before entering chat mode.
///
/// - `model_bytes` / `model_len`: the whole `.gguf` file's bytes,
///   borrowed for the call duration.
///
/// Returns a caller-owned JSON string (free with
/// [`mmte_free_string`]): `{"kind": "text"|"mlp"|"image", "name":
/// "...", "architecture": "mmte-gpt"|..., "is_text": bool, ...}`
/// (plus the same config fields the web server's `/api/info`
/// reports), or `{"error": "..."}` on any bad input — not GGUF,
/// truncated, a foreign architecture, or tensors that do not match
/// the metadata. Never returns null for bad input; null only if
/// allocating the result string itself fails.
#[no_mangle]
pub extern "C" fn mmte_model_info_json(model_bytes: *const u8, model_len: usize) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: non-null pointers are the caller's responsibility
        // to make valid for model_len bytes (documented contract).
        let bytes =
            match unsafe { borrow_model_bytes(model_bytes, model_len, "mmte_model_info_json") } {
                Ok(bytes) => bytes,
                Err(message) => return error_json(&message),
            };
        match model_info_inner(bytes) {
            Ok(json) => {
                clear_last_error();
                json
            }
            Err(message) => error_json(&message),
        }
    }));
    let json = match result {
        Ok(json) => json,
        Err(_) => error_json("mmte_model_info_json: internal panic caught"),
    };
    into_c_string(json)
}

/// Generation options for [`mmte_chat_with_sampling_json`], parsed
/// from its `options_json` argument. The defaults are exactly the
/// [`mmte_chat_json`] behaviour.
struct ChatOptions {
    max_tokens: usize,
    sampling: SamplingConfig,
    seed: u64,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            max_tokens: CHAT_MAX_TOKENS,
            sampling: SamplingConfig {
                temperature: CHAT_TEMPERATURE,
                top_k: CHAT_TOP_K,
                top_p: CHAT_TOP_P,
                repetition_penalty: CHAT_REPETITION_PENALTY,
            },
            seed: CHAT_SEED,
        }
    }
}

/// Parse the optional `options_json` of
/// [`mmte_chat_with_sampling_json`]: null/empty/`{}` = defaults.
/// Recognized fields, all optional (JSON null = absent, as in the
/// train requests): `temperature`, `top_k`, `top_p`,
/// `repetition_penalty`, `tokens`, `seed`. A wrong type, an
/// unknown field, or an out-of-range sampling value is a clear
/// error — never silently clamped into different behaviour. The
/// two count fields follow the web server's caps instead:
/// `tokens` clamps to `1..=512`, `top_k` to at most 1000.
fn parse_chat_options(options_json: Option<&str>) -> Result<ChatOptions, String> {
    let mut options = ChatOptions::default();
    let Some(text) = options_json.map(str::trim).filter(|t| !t.is_empty()) else {
        return Ok(options);
    };
    let entries = match parse_json_document(text)
        .map_err(|e| format!("mmte_chat_with_sampling_json: malformed options_json: {e}"))?
    {
        Json::Obj(entries) => entries,
        _ => return Err("mmte_chat_with_sampling_json: options_json must be a JSON object".into()),
    };
    for (name, _) in &entries {
        if !matches!(
            name.as_str(),
            "temperature" | "top_k" | "top_p" | "repetition_penalty" | "tokens" | "seed"
        ) {
            return Err(format!(
                "mmte_chat_with_sampling_json: unknown options field {name:?} \
                 (expected temperature/top_k/top_p/repetition_penalty/tokens/seed)"
            ));
        }
    }
    let number = |name: &str| -> Result<Option<f64>, String> {
        match object_field(&entries, name) {
            None | Some(Json::Null) => Ok(None),
            Some(Json::Num(n)) if n.is_finite() => Ok(Some(*n)),
            Some(_) => Err(format!(
                "mmte_chat_with_sampling_json: options field {name:?} must be a number"
            )),
        }
    };
    let integer = |name: &str| -> Result<Option<f64>, String> {
        match number(name)? {
            Some(n) if n >= 0.0 && n.fract() == 0.0 => Ok(Some(n)),
            Some(_) => Err(format!(
                "mmte_chat_with_sampling_json: options field {name:?} \
                 must be a non-negative integer"
            )),
            None => Ok(None),
        }
    };
    if let Some(n) = number("temperature")? {
        options.sampling.temperature = n as f32;
    }
    if let Some(n) = number("top_p")? {
        options.sampling.top_p = n as f32;
    }
    if let Some(n) = number("repetition_penalty")? {
        options.sampling.repetition_penalty = n as f32;
    }
    if let Some(n) = integer("top_k")? {
        options.sampling.top_k = (n as usize).min(1000);
    }
    if let Some(n) = integer("tokens")? {
        options.max_tokens = (n as usize).clamp(1, 512);
    }
    if let Some(n) = integer("seed")? {
        options.seed = n as u64;
    }
    // Out-of-range sampling values (top_p outside (0, 1],
    // repetition_penalty <= 0, non-finite temperature after the
    // f32 cast) are errors naming the field, not clamps.
    options
        .sampling
        .validate()
        .map_err(|e| format!("mmte_chat_with_sampling_json: options {e}"))?;
    Ok(options)
}

fn chat_inner(bytes: &[u8], question: &str) -> Result<String, String> {
    chat_inner_with_options(bytes, question, &ChatOptions::default())
}

fn chat_inner_with_options(
    bytes: &[u8],
    question: &str,
    options: &ChatOptions,
) -> Result<String, String> {
    let question = question.trim();
    if question.is_empty() {
        return Err("question must be a non-empty string".into());
    }
    if question.len() > MAX_QUESTION_BYTES {
        return Err(format!(
            "question is {} bytes, over the {MAX_QUESTION_BYTES}-byte limit",
            question.len()
        ));
    }
    let (model, _arch) = any_model_from_gguf_bytes(bytes)?;
    let runtime = ModelRuntime::new(model).map_err(|e| e.to_string())?;
    if runtime.kind() != "text" {
        return Err(format!(
            "this GGUF is a {} model, not a text (mmte-gpt/llama) model; \
             pick a text model GGUF for chat",
            runtime.kind()
        ));
    }
    // Same Q&A prompt as the CLI `chat` command and the web server
    // (serve::ModelRuntime::chat_with_sampling); generation options
    // default to the CLI `chat` defaults. The model is re-parsed
    // from bytes on every call — the FFI surface stays stateless
    // and the app owns the bytes; fine for the tiny models this
    // engine trains, and the honest limit to know.
    let answer = runtime
        .chat_with_sampling(
            question,
            options.max_tokens,
            &options.sampling,
            options.seed,
        )
        .map_err(|(_status, message)| message)?;
    Ok(format!("{{\"answer\": {}}}", json_escape(&answer)))
}

/// Answer one question with a text (tiny GPT or tiny llama) GGUF model held in
/// memory — the app Bot page's text Q&A.
///
/// - `model_bytes` / `model_len`: the whole `.gguf` file's bytes
///   (`general.architecture = "mmte-gpt"` or `"llama"`, as
///   `mm-ai-train train-text` writes), borrowed for the call
///   duration.
/// - `question`: NUL-terminated UTF-8 question, borrowed likewise.
///
/// Returns a caller-owned JSON string (free with
/// [`mmte_free_string`]): `{"answer": "..."}` (the answer may be
/// empty if the model generates nothing — the caller shows its own
/// "no reply" message), or `{"error": "..."}` on any bad input:
/// null/empty/oversized buffers, non-UTF-8 or empty question, not
/// GGUF, or a non-text (MLP/CNN/foreign) model. Generation uses the
/// CLI `chat` defaults (80 tokens, temperature 0.7, top-k 40, seed
/// 42), so answers are deterministic per model + question. Never
/// returns null for bad input; null only if allocating the result
/// string itself fails.
#[no_mangle]
pub extern "C" fn mmte_chat_json(
    model_bytes: *const u8,
    model_len: usize,
    question: *const c_char,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if question.is_null() {
            return error_json("mmte_chat_json: question is null");
        }
        // SAFETY: as in mmte_predict_json, non-null pointers must be
        // valid for the call duration (documented contract).
        let bytes = match unsafe { borrow_model_bytes(model_bytes, model_len, "mmte_chat_json") } {
            Ok(bytes) => bytes,
            Err(message) => return error_json(&message),
        };
        let question_text = match unsafe { CStr::from_ptr(question) }.to_str() {
            Ok(text) => text,
            Err(_) => return error_json("mmte_chat_json: question is not valid UTF-8"),
        };
        match chat_inner(bytes, question_text) {
            Ok(json) => {
                clear_last_error();
                json
            }
            Err(message) => error_json(&message),
        }
    }));
    let json = match result {
        Ok(json) => json,
        Err(_) => error_json("mmte_chat_json: internal panic caught"),
    };
    into_c_string(json)
}

/// [`mmte_chat_json`] with caller-chosen generation options — the
/// app Bot page's sampling controls (top-p nucleus, repetition
/// penalty) without giving up the stateless bytes-in/JSON-out
/// shape.
///
/// - `model_bytes` / `model_len`, `question`: as in
///   [`mmte_chat_json`].
/// - `options_json`: NUL-terminated UTF-8 JSON object, or null /
///   empty for the defaults. Every field is optional:
///   `temperature` (default 0.7, `<= 0` = greedy), `top_k`
///   (default 40, `0` = off, capped at 1000), `top_p` (default
///   1.0 = off, must be in `(0, 1]`), `repetition_penalty`
///   (default 1.0 = off, must be `> 0`), `tokens` (default 80,
///   clamped to `1..=512`) and `seed` (default 42). Null field
///   values count as absent. A wrong type, an unknown field, or an
///   out-of-range sampling value is a `{"error": "..."}` reply
///   naming the field — sampling values are never silently
///   clamped.
///
/// Returns the same caller-owned JSON string as
/// [`mmte_chat_json`]: `{"answer": "..."}` or
/// `{"error": "..."}`. With null/empty options the answer is
/// identical to [`mmte_chat_json`]'s.
#[no_mangle]
pub extern "C" fn mmte_chat_with_sampling_json(
    model_bytes: *const u8,
    model_len: usize,
    question: *const c_char,
    options_json: *const c_char,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if question.is_null() {
            return error_json("mmte_chat_with_sampling_json: question is null");
        }
        // SAFETY: non-null pointers must be valid for the call
        // duration (documented contract), as in mmte_chat_json.
        let bytes = match unsafe {
            borrow_model_bytes(model_bytes, model_len, "mmte_chat_with_sampling_json")
        } {
            Ok(bytes) => bytes,
            Err(message) => return error_json(&message),
        };
        let question_text = match unsafe { CStr::from_ptr(question) }.to_str() {
            Ok(text) => text,
            Err(_) => {
                return error_json("mmte_chat_with_sampling_json: question is not valid UTF-8")
            }
        };
        let options_text = if options_json.is_null() {
            None
        } else {
            match unsafe { CStr::from_ptr(options_json) }.to_str() {
                Ok(text) => Some(text),
                Err(_) => {
                    return error_json(
                        "mmte_chat_with_sampling_json: options_json is not valid UTF-8",
                    )
                }
            }
        };
        let options = match parse_chat_options(options_text) {
            Ok(options) => options,
            Err(message) => return error_json(&message),
        };
        match chat_inner_with_options(bytes, question_text, &options) {
            Ok(json) => {
                clear_last_error();
                json
            }
            Err(message) => error_json(&message),
        }
    }));
    let json = match result {
        Ok(json) => json,
        Err(_) => error_json("mmte_chat_with_sampling_json: internal panic caught"),
    };
    into_c_string(json)
}

/// Largest training `data` string accepted by
/// [`mmte_train_text_json`] (bytes of UTF-8). Bigger data is a clear
/// error, never silently truncated — train it with the CLI
/// (`mm-ai-train train-text`) instead. This is an honest on-device
/// limit: the whole dataset, tokenizer training and every epoch run
/// in memory on the phone/desktop CPU.
const MAX_TRAIN_DATA_BYTES: usize = 256 * 1024;
/// Largest whole input JSON accepted (the `data` string plus JSON
/// escaping overhead). Bounds the parser before `data` is measured.
const MAX_TRAIN_INPUT_BYTES: usize = 2 * 1024 * 1024;
/// On-device hyper-parameter ceilings for [`mmte_train_text_json`].
/// Values above a ceiling are clamped to it (and the reply echoes
/// the epochs actually run); values below the floor are clamped up.
/// `data` over [`MAX_TRAIN_DATA_BYTES`] is the one hard error, so
/// training data is never silently dropped.
const MAX_TRAIN_EPOCHS: usize = 200;
const MAX_TRAIN_D_MODEL: usize = 128;
const MAX_TRAIN_LAYERS: usize = 4;
const MAX_TRAIN_HEADS: usize = 8;
const MAX_TRAIN_CONTEXT: usize = 128;
const MAX_TRAIN_MERGES: usize = 768;
/// Work budget, in "token-epochs" scaled to the default model size
/// (`d_model` 64, 2 layers): `epochs * train_tokens *
/// (d_model/64)^2 * (n_layer/2)`. The individual ceilings above can
/// combine into hours of CPU on a phone (256 KB x 200 epochs at
/// d_model 128), so a request over this budget is a clear error
/// asking for fewer epochs / less data / a smaller model, rather
/// than a training run that appears hung. The app defaults
/// (a dozen Q&A pairs, 60 epochs) use well under 1% of it.
const MAX_TRAIN_WORK: f64 = 6_000_000.0;

/// Standard base64 (RFC 4648, with padding), own implementation —
/// the crate is std-only and this is the one place bytes must cross
/// inside a JSON string (the trained GGUF).
fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(triple >> 18) as usize & 63] as char);
        out.push(ALPHABET[(triple >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(triple >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[triple as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// One optional integer field of the train request, clamped into
/// `min..=max`. Absent (or JSON null) = `default`; a present
/// non-number / non-integer / non-finite value is a clear error.
fn train_int_field(
    entries: &[(String, Json)],
    name: &str,
    default: usize,
    min: usize,
    max: usize,
) -> Result<usize, String> {
    match object_field(entries, name) {
        None | Some(Json::Null) => Ok(default),
        Some(Json::Num(n)) if n.is_finite() && n.fract() == 0.0 => {
            // Clamp in f64 space so huge/negative values cannot wrap.
            Ok(n.clamp(min as f64, max as f64) as usize)
        }
        Some(_) => Err(format!("train request: {name:?} must be an integer")),
    }
}

/// GGUF bytes for a trained text model: the same metadata
/// `gguf::save_text_gguf` writes for a path, built here from the
/// public gguf API so the bytes can cross the FFI boundary without
/// a temporary file (the twin of `export_gguf_inner` for MLP).
/// Keep the keys in sync with `gguf::text_from_gguf`, which reads
/// them back — `train_text_inner` round-trips through it before
/// returning, so a drift fails loudly here, not in the app.
fn text_gguf_bytes(model: &TextModelFile) -> Result<Vec<u8>, String> {
    let merges: Vec<String> = model
        .merges
        .iter()
        .map(|(a, b)| format!("{a} {b}"))
        .collect();
    let metadata = vec![
        (
            "general.architecture".into(),
            MetaValue::Str("mmte-gpt".into()),
        ),
        (
            "general.name".into(),
            MetaValue::Str("mm-ai-train-engine text model".into()),
        ),
        (
            "mmte-gpt.context_length".into(),
            MetaValue::U32(model.config.context as u32),
        ),
        (
            "mmte-gpt.embedding_length".into(),
            MetaValue::U32(model.config.d_model as u32),
        ),
        (
            "mmte-gpt.block_count".into(),
            MetaValue::U32(model.config.n_layer as u32),
        ),
        (
            "mmte-gpt.attention.head_count".into(),
            MetaValue::U32(model.config.n_head as u32),
        ),
        (
            "mmte.vocab_size".into(),
            MetaValue::U32(model.config.vocab_size as u32),
        ),
        (
            "tokenizer.ggml.model".into(),
            MetaValue::Str("mmte-bpe".into()),
        ),
        ("tokenizer.ggml.merges".into(), MetaValue::ArrayStr(merges)),
        ("mmte.final_loss".into(), MetaValue::F64(model.final_loss)),
        (
            "mmte.train_tokens".into(),
            MetaValue::U32(model.train_tokens as u32),
        ),
    ];
    write_gguf_bytes(&metadata, &model.params).map_err(|e| e.to_string())
}

fn train_text_inner(input_json: &str) -> Result<String, String> {
    if input_json.len() > MAX_TRAIN_INPUT_BYTES {
        return Err(format!(
            "train request is {} bytes, over the {MAX_TRAIN_INPUT_BYTES}-byte limit",
            input_json.len()
        ));
    }
    let value = parse_json_document(input_json).map_err(|e| format!("train request json: {e}"))?;
    let entries = match &value {
        Json::Obj(entries) => entries,
        _ => return Err("train request: expected a JSON object".into()),
    };
    let data = match object_field(entries, "data") {
        Some(Json::Str(s)) => s.as_str(),
        Some(_) => return Err("train request: \"data\" must be a string".into()),
        None => return Err("train request: \"data\" is required".into()),
    };
    if data.trim().is_empty() {
        return Err("train request: \"data\" is empty — paste Q&A or text first".into());
    }
    if data.len() > MAX_TRAIN_DATA_BYTES {
        return Err(format!(
            "train data is {} bytes, over the on-device limit of \
             {MAX_TRAIN_DATA_BYTES} bytes (256 KB); use fewer pairs or \
             train larger data with the CLI (mm-ai-train train-text)",
            data.len()
        ));
    }
    // Format: "qa" = JSONL Q&A ({"question","answer"} / {"text"}
    // lines, exactly the CLI train-text .jsonl format), "text" =
    // one plain-text document (the CLI .txt format). Absent =
    // inferred from the first non-space character.
    let format = match object_field(entries, "format") {
        None | Some(Json::Null) => {
            if data.trim_start().starts_with('{') {
                "qa"
            } else {
                "text"
            }
        }
        Some(Json::Str(s)) if s == "qa" || s == "text" => {
            if s == "qa" {
                "qa"
            } else {
                "text"
            }
        }
        Some(Json::Str(s)) => {
            return Err(format!(
                "train request: \"format\" must be \"qa\" or \"text\", got {s:?}"
            ))
        }
        Some(_) => return Err("train request: \"format\" must be a string".into()),
    };
    // Architecture: "mmte" (default, tiny GPT) or "llama" (tiny
    // llama-architecture model saved as a llama GGUF). Absent/null
    // is mmte, so older app builds keep working; the reply echoes
    // the arch actually trained so the app can refuse a mismatch.
    let arch = match object_field(entries, "arch") {
        None | Some(Json::Null) => "mmte",
        Some(Json::Str(s)) if s == "mmte" || s == "llama" => {
            if s == "llama" {
                "llama"
            } else {
                "mmte"
            }
        }
        Some(Json::Str(s)) => {
            return Err(format!(
                "train request: \"arch\" must be \"mmte\" or \"llama\", got {s:?}"
            ))
        }
        Some(_) => return Err("train request: \"arch\" must be a string".into()),
    };
    if arch == "mmte" {
        for field in ["ffn_dim", "kv_heads", "rope_theta", "rms_eps"] {
            if !matches!(object_field(entries, field), None | Some(Json::Null)) {
                return Err(format!(
                    "train request: {field:?} only applies with \"arch\": \"llama\""
                ));
            }
        }
    }
    let epochs = train_int_field(entries, "epochs", 60, 1, MAX_TRAIN_EPOCHS)?;
    let d_model = train_int_field(entries, "d_model", 64, 16, MAX_TRAIN_D_MODEL)?;
    let n_layer = train_int_field(entries, "n_layer", 2, 1, MAX_TRAIN_LAYERS)?;
    let mut n_head = train_int_field(entries, "n_head", 4, 1, MAX_TRAIN_HEADS)?;
    // Heads must divide d_model; reduce rather than fail a clamped
    // combination (e.g. d_model 100 with 8 heads -> 4 heads).
    while d_model % n_head != 0 {
        n_head -= 1;
    }
    let context = train_int_field(entries, "context", 64, 16, MAX_TRAIN_CONTEXT)?;
    let merges = train_int_field(entries, "merges", 256, 0, MAX_TRAIN_MERGES)?;
    let lr = match object_field(entries, "lr") {
        None | Some(Json::Null) => 0.005f32,
        Some(Json::Num(n)) if n.is_finite() => n.clamp(0.0001, 0.05) as f32,
        Some(_) => return Err("train request: \"lr\" must be a number".into()),
    };
    let seed = match object_field(entries, "seed") {
        None | Some(Json::Null) => 42u64,
        Some(Json::Num(n)) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => *n as u64,
        Some(_) => return Err("train request: \"seed\" must be a non-negative integer".into()),
    };

    // Llama-only hyper-parameters (the app does not send them in
    // v1; defaults mirror the CLI: ffn_dim 8*d/3 rounded up to 8,
    // kv_heads = n_head, rope_theta 10000, rms_eps 1e-5). Clamped
    // like the shared fields; kv_heads is reduced until it divides
    // n_head, and n_head until head_dim is even (RoPE pairs).
    let mut n_head = n_head;
    if arch == "llama" {
        while n_head > 1 && (d_model / n_head) % 2 != 0 {
            n_head -= 1;
        }
    }
    let ffn_dim = train_int_field(
        entries,
        "ffn_dim",
        LlamaConfig::default_ffn_dim(d_model),
        8,
        512,
    )?;
    let mut kv_heads = train_int_field(entries, "kv_heads", n_head, 1, n_head)?;
    while n_head % kv_heads != 0 {
        kv_heads -= 1;
    }
    let rope_theta = match object_field(entries, "rope_theta") {
        None | Some(Json::Null) => 10_000.0f32,
        Some(Json::Num(n)) if n.is_finite() => n.clamp(1.0, 1_000_000.0) as f32,
        Some(_) => return Err("train request: \"rope_theta\" must be a number".into()),
    };
    let rms_eps = match object_field(entries, "rms_eps") {
        None | Some(Json::Null) => 1e-5f32,
        Some(Json::Num(n)) if n.is_finite() => n.clamp(1e-8, 0.1) as f32,
        Some(_) => return Err("train request: \"rms_eps\" must be a number".into()),
    };

    // Documents, keeping the Q&A boundary so the prompt can be
    // masked out of the loss (same records the CLI builds).
    let records: Vec<TextDocument> = if format == "qa" {
        text_records_from_jsonl_str(data).map_err(|e| {
            format!(
                "{e} (\"qa\" format is JSONL: one \
                 {{\"question\": \"...\", \"answer\": \"...\"}} per line; \
                 use \"text\" format for plain text)"
            )
        })?
    } else {
        vec![TextDocument::Text(data.to_string())]
    };
    let pairs = records
        .iter()
        .filter(|r| matches!(r, TextDocument::Qa { .. }))
        .count();
    let documents = records.len();
    let corpus = records
        .iter()
        .map(|r| r.text())
        .collect::<Vec<_>>()
        .join("\n");
    let tokenizer = Tokenizer::train(&corpus, BASE_VOCAB + merges).map_err(|e| e.to_string())?;
    // One sequence per document, each terminated with <eos>; Q&A
    // prompt tokens condition the model but contribute no loss —
    // only answer + <eos> tokens are trained on. This is exactly
    // the CLI train-text --mask-prompt default construction.
    let sequences: Vec<MaskedSequence> = records
        .iter()
        .map(|record| match record {
            TextDocument::Qa { question, answer } => {
                let prompt_tokens = tokenizer.encode(&qa_prompt(question));
                let prompt_len = prompt_tokens.len();
                let mut seq = prompt_tokens;
                seq.extend(tokenizer.encode(&format!(" {}", answer.trim())));
                seq.push(EOS_ID);
                MaskedSequence::with_prompt_len(seq, prompt_len).map_err(|e| e.to_string())
            }
            TextDocument::Text(_) => {
                let mut seq = tokenizer.encode(&record.text());
                seq.push(EOS_ID);
                Ok(MaskedSequence::unmasked(seq))
            }
        })
        .collect::<Result<Vec<_>, String>>()?;
    let train_tokens: usize = sequences.iter().map(|seq| seq.tokens.len()).sum();
    if train_tokens < 2 {
        return Err("not enough text to train on".into());
    }
    // SwiGLU cost is approximated by the same d_model^2 term; the
    // llama FFN (3 matrices at 8d/3) costs about the GPT MLP's.
    let work = epochs as f64
        * train_tokens as f64
        * (d_model as f64 / 64.0).powi(2)
        * (n_layer as f64 / 2.0);
    if work > MAX_TRAIN_WORK {
        return Err(format!(
            "training request is too large for on-device training \
             ({documents} document(s), {train_tokens} tokens, {epochs} epochs, \
             d_model {d_model}, {n_layer} layer(s)); reduce epochs, data or \
             model size, or train with the CLI (mm-ai-train train-text)"
        ));
    }

    let vocab_size = tokenizer.vocab_size();
    let mut loss_first = f64::NAN;
    let (loss_last, gguf) = if arch == "llama" {
        let config = LlamaConfig {
            vocab_size,
            context,
            d_model,
            n_layer,
            n_head,
            n_kv_head: kv_heads,
            ffn_dim,
            rope_theta,
            rms_eps,
            tied_embeddings: false,
        };
        let mut model = Llama::new(config, &mut Rng::new(seed)).map_err(|e| e.to_string())?;
        let loss_last = model
            .train_on_masked_sequences(&sequences, epochs, lr, seed, |epoch, loss| {
                if epoch == 1 {
                    loss_first = loss;
                }
            })
            .map_err(|e| e.to_string())?;
        let model_file = LlamaModelFile {
            config,
            merges: tokenizer.merges().to_vec(),
            final_loss: Some(loss_last),
            train_tokens: Some(train_tokens),
            params: model.params().to_vec(),
        };
        let gguf = model_file
            .gguf_bytes(Quantization::F32)
            .map_err(|e| e.to_string())?;
        (loss_last, gguf)
    } else {
        let config = GptConfig {
            vocab_size,
            context,
            d_model,
            n_layer,
            n_head,
        };
        let mut model = Gpt::new(config, &mut Rng::new(seed)).map_err(|e| e.to_string())?;
        let loss_last = model
            .train_on_masked_sequences(&sequences, epochs, lr, seed, |epoch, loss| {
                if epoch == 1 {
                    loss_first = loss;
                }
            })
            .map_err(|e| e.to_string())?;
        let model_file = TextModelFile {
            config,
            merges: tokenizer.merges().to_vec(),
            final_loss: loss_last,
            train_tokens,
            params: model.params().to_vec(),
        };
        (loss_last, text_gguf_bytes(&model_file)?)
    };
    if !loss_first.is_finite() || !loss_last.is_finite() {
        return Err(format!(
            "training produced a non-finite loss ({loss_first} -> {loss_last}); \
             try a smaller learning rate"
        ));
    }
    // Round-trip before returning: bytes that do not load back as
    // the requested architecture must fail here, not when the app
    // tries to chat.
    let (_model, parsed_arch) = any_model_from_gguf_bytes(&gguf)?;
    let expected_arch = if arch == "llama" { "llama" } else { "mmte-gpt" };
    if parsed_arch != expected_arch {
        return Err(format!(
            "trained GGUF architecture is {parsed_arch:?}, expected {expected_arch:?}"
        ));
    }
    Ok(format!(
        "{{\"ok\":true,\"arch\":{},\"loss_first\":{loss_first:?},\"loss_last\":{loss_last:?},\
         \"epochs\":{epochs},\"pairs\":{pairs},\"documents\":{documents},\
         \"train_tokens\":{train_tokens},\"vocab_size\":{vocab_size},\
         \"gguf_base64\":\"{}\"}}",
        json_escape(arch),
        base64_encode(&gguf)
    ))
}

/// Train a tiny GPT (or tiny llama) on Q&A / plain text,
/// on-device — the app Train page's Text Q&A mode. This is the FFI
/// twin of the CLI `mm-ai-train train-text` (same tokenizer, same
/// Q&A prompt masking, same GGUF output); it runs synchronously on
/// the calling thread, so the app calls it from a background
/// isolate.
///
/// - `input_json`: `{"data": "...", "format": "qa"|"text",
///   "arch": "mmte"|"llama", "epochs": N, "lr": f, "d_model": N,
///   "n_layer": N, "n_head": N, "context": N, "merges": N,
///   "seed": N}` plus llama-only `"ffn_dim"`, `"kv_heads"`,
///   `"rope_theta"`, `"rms_eps"`. Only `data` is required.
///   `format` absent is inferred (`{` first = `"qa"`, else
///   `"text"`); `arch` absent is `"mmte"`. `"qa"` data is JSONL,
///   one `{"question": "...", "answer": "..."}` (or
///   `{"text": "..."}`) per line; `"text"` data is one plain-text
///   document. Unknown fields are ignored; llama-only fields with
///   `"arch": "mmte"` are an error, never silently ignored.
///
/// Defaults (small, phone-sized): epochs 60, lr 0.005, d_model 64,
/// n_layer 2, n_head 4, context 64, merges 256, seed 42.
/// On-device limits: `data` over 256 KB is a clear error (never
/// silently truncated); hyper-parameters are clamped (epochs
/// 1..=200, d_model 16..=128, n_layer 1..=4, n_head 1..=8 reduced
/// until it divides d_model, context 16..=128, merges 0..=768,
/// lr 0.0001..=0.05), and a combined work budget rejects
/// combinations that would run for a very long time on a phone —
/// the error says what to reduce. Bigger training belongs to the
/// CLI.
///
/// Returns a caller-owned JSON string (free with
/// [`mmte_free_string`]): success `{"ok": true, "arch":
/// "mmte"|"llama", "loss_first": f, "loss_last": f, "epochs": N,
/// "pairs": N, "documents": N, "train_tokens": N, "vocab_size": N,
/// "gguf_base64": "..."}` where the base64 decodes to a text GGUF
/// (`mmte-gpt`, or `llama` for `"arch": "llama"` — the files
/// `train-text --out model.gguf` writes) that
/// [`mmte_chat_json`] / [`mmte_model_info_json`] accept directly.
/// The reply echoes the architecture actually trained, so an app
/// talking to an older native build can detect a mismatch;
/// failure `{"ok": false, "error": "..."}` (also in
/// [`mmte_last_error`]). `pairs` counts Q&A records (0 for plain
/// text); `epochs` echoes the clamped value actually run. Never
/// returns null for bad input; null only if allocating the result
/// string itself fails.
#[no_mangle]
pub extern "C" fn mmte_train_text_json(input_json: *const c_char) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if input_json.is_null() {
            return train_error_json("mmte_train_text_json: null argument");
        }
        // SAFETY: as in mmte_predict_json, a non-null pointer must be
        // a valid NUL-terminated string for the call duration.
        let input_text = match unsafe { CStr::from_ptr(input_json) }.to_str() {
            Ok(text) => text,
            Err(_) => {
                return train_error_json("mmte_train_text_json: input_json is not valid UTF-8")
            }
        };
        match train_text_inner(input_text) {
            Ok(json) => {
                clear_last_error();
                json
            }
            Err(message) => train_error_json(&message),
        }
    }));
    let json = match result {
        Ok(json) => json,
        Err(_) => train_error_json("mmte_train_text_json: internal panic caught"),
    };
    into_c_string(json)
}

/// Train failures carry `"ok": false` (the train reply contract),
/// unlike the older entry points' bare `{"error": ...}`.
fn train_error_json(message: &str) -> String {
    set_last_error(message);
    format!("{{\"ok\":false,\"error\":{}}}", json_escape(message))
}

// ------------------------------------------------------- image train/predict

/// Largest whole input JSON accepted by [`mmte_train_image_json`]:
/// the base64 images (16 MiB decoded = ~21.3 MiB of base64) plus
/// JSON overhead. Bounds the parser before any image is decoded.
const MAX_IMAGE_TRAIN_INPUT_BYTES: usize = 24 * 1024 * 1024;
/// Largest total decoded image bytes in one training request.
/// Bigger datasets are a clear error, never silently dropped —
/// train them with the CLI (`mm-ai-train train-image`) instead.
/// This is an honest on-device limit: every image is decoded,
/// resized and held in memory on the phone/desktop CPU.
const MAX_IMAGE_TOTAL_BYTES: usize = 16 * 1024 * 1024;
/// Largest single image (decoded bytes) accepted for training or
/// prediction. Phone photos are usually well under this; a bigger
/// file should be resized first or trained with the CLI.
const MAX_IMAGE_BYTES: usize = 4 * 1024 * 1024;
/// Class-count and image-count ceilings for on-device training.
const MAX_IMAGE_CLASSES: usize = 20;
const MAX_TRAIN_IMAGES: usize = 500;
/// Decoded-dimension ceilings: a side over 4096 px or over 8
/// megapixels total is rejected after decoding (the PNG/JPEG/PNM
/// decoders have their own larger internal caps; these tighter
/// ones bound the f32 pixel buffer a phone must hold). Images are
/// resized to the model's small square input either way, so huge
/// originals buy nothing here.
const MAX_IMAGE_DIMENSION: usize = 4096;
const MAX_IMAGE_PIXELS: usize = 8 * 1024 * 1024;
/// On-device hyper-parameter ceilings for
/// [`mmte_train_image_json`]. Values outside a range are clamped
/// into it (the reply echoes the values actually run), mirroring
/// [`mmte_train_text_json`]; the byte/count/work caps above are
/// the hard errors, so training data is never silently dropped.
const MAX_IMAGE_EPOCHS: usize = 100;
const MAX_IMAGE_SIZE: usize = 32;
const MAX_IMAGE_CHANNELS1: usize = 16;
const MAX_IMAGE_CHANNELS2: usize = 32;
/// Work budget, in "image-epochs" scaled to the default model
/// (16x16 input, channels 8/16): `epochs * images * (size/16)^2 *
/// (channels1 + channels1*channels2/4) / 40`, where the channel
/// term tracks the two convolutions' multiply counts. The
/// individual ceilings can combine into a very long phone run
/// (500 images x 100 epochs at 32x32), so a request over this
/// budget is a clear error asking for fewer epochs / images or a
/// smaller model, rather than a run that appears hung. The app
/// defaults (tens of images, 30 epochs, 16x16) use a few percent.
const MAX_IMAGE_TRAIN_WORK: f64 = 40_000.0;

/// Decode standard base64 (RFC 4648; padding optional, no
/// whitespace or `data:` prefix — the app sends raw
/// `base64Encode` output). `what` names the value in errors, and
/// `max_bytes` is checked from the encoded length *before*
/// allocating, so an oversized string fails without a big buffer.
fn base64_decode(text: &str, what: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let text = text.trim();
    if text.is_empty() {
        return Err(format!("{what}: empty base64 string"));
    }
    // 4 base64 chars encode at most 3 bytes.
    if text.len() / 4 * 3 > max_bytes {
        return Err(format!(
            "{what}: image is over the {max_bytes}-byte limit \
             ({} base64 characters); resize it smaller or use the \
             CLI (mm-ai-train train-image)",
            text.len()
        ));
    }
    fn value(byte: u8) -> Option<u32> {
        match byte {
            b'A'..=b'Z' => Some((byte - b'A') as u32),
            b'a'..=b'z' => Some((byte - b'a' + 26) as u32),
            b'0'..=b'9' => Some((byte - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let bytes = text.as_bytes();
    let padding = bytes.iter().rev().take_while(|&&b| b == b'=').count();
    if padding > 2 {
        return Err(format!("{what}: invalid base64 (too much padding)"));
    }
    let body = &bytes[..bytes.len() - padding];
    if body.len() % 4 == 1 {
        return Err(format!("{what}: invalid base64 length"));
    }
    let mut out = Vec::with_capacity(body.len() / 4 * 3 + 3);
    let mut accumulator: u32 = 0;
    let mut bits = 0u32;
    for &byte in body {
        let digit = value(byte)
            .ok_or_else(|| format!("{what}: invalid base64 character {:?}", byte as char))?;
        accumulator = (accumulator << 6) | digit;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((accumulator >> bits) as u8);
        }
    }
    if out.len() > max_bytes {
        return Err(format!(
            "{what}: image is {} bytes, over the {max_bytes}-byte limit",
            out.len()
        ));
    }
    Ok(out)
}

/// Decode one base64 image (PNG/JPEG/PGM/PPM, format sniffed from
/// the bytes, EXIF orientation applied — the same
/// [`crate::image::parse_image`] the CLI uses), enforce the
/// dimension caps, and resize to the model's square grayscale
/// input. Colour is converted to grayscale and the aspect ratio
/// is squashed to square, exactly like CLI `train-image`.
fn decode_image_for_model(
    base64: &str,
    what: &str,
    size: usize,
) -> Result<(Vec<f32>, usize), String> {
    let bytes = base64_decode(base64, what, MAX_IMAGE_BYTES)?;
    let byte_len = bytes.len();
    let image = parse_image(&bytes).map_err(|e| {
        format!(
            "{what}: cannot decode image ({e}); use PNG, JPEG, \
             PGM (P2/P5) or PPM (P3/P6)"
        )
    })?;
    if image.width > MAX_IMAGE_DIMENSION
        || image.height > MAX_IMAGE_DIMENSION
        || image.width * image.height > MAX_IMAGE_PIXELS
    {
        return Err(format!(
            "{what}: image is {}x{}, over the on-device limit of \
             {MAX_IMAGE_DIMENSION}px per side / {} megapixels; \
             resize it smaller first",
            image.width,
            image.height,
            MAX_IMAGE_PIXELS / (1024 * 1024)
        ));
    }
    Ok((image.resized_square(size).pixels, byte_len))
}

/// Stratified train/validation split, mirroring CLI
/// `train-image`: per class, a seeded shuffle sends `fraction`
/// to validation; classes with fewer than 5 images stay entirely
/// in training so validation never starves a class.
fn split_image_dataset(
    dataset: &ImageDataset,
    fraction: f64,
    seed: u64,
) -> (ImageDataset, Option<ImageDataset>) {
    if fraction <= 0.0 {
        return (dataset.clone(), None);
    }
    let mut rng = Rng::new(seed);
    let mut train = ImageDataset {
        size: dataset.size,
        class_names: dataset.class_names.clone(),
        images: Vec::new(),
        labels: Vec::new(),
    };
    let mut val = train.clone();
    for class in 0..dataset.num_classes() {
        let mut indices: Vec<usize> = dataset
            .labels
            .iter()
            .enumerate()
            .filter(|(_, &label)| label == class)
            .map(|(i, _)| i)
            .collect();
        rng.shuffle(&mut indices);
        let val_count = if indices.len() >= 5 {
            ((indices.len() as f64 * fraction).round() as usize).clamp(1, indices.len() - 1)
        } else {
            0
        };
        for (position, &index) in indices.iter().enumerate() {
            let target = if position < val_count {
                &mut val
            } else {
                &mut train
            };
            target.images.push(dataset.images[index].clone());
            target.labels.push(dataset.labels[index]);
        }
    }
    if val.is_empty() {
        (train, None)
    } else {
        (train, Some(val))
    }
}

/// GGUF bytes for a trained image model: the same metadata
/// `gguf::save_image_gguf` writes for a path, built here from the
/// public gguf API so the bytes can cross the FFI boundary
/// without a temporary file. Keep the keys in sync with
/// `gguf::image_from_gguf`, which reads them back —
/// `train_image_inner` round-trips through it before returning,
/// so a drift fails loudly here, not in the app.
fn image_gguf_bytes(model: &ImageModelFile) -> Result<Vec<u8>, String> {
    let metadata = vec![
        (
            "general.architecture".into(),
            MetaValue::Str("mmte-cnn".into()),
        ),
        (
            "general.name".into(),
            MetaValue::Str("mm-ai-train-engine image model".into()),
        ),
        (
            "mmte.input_size".into(),
            MetaValue::U32(model.config.input_size as u32),
        ),
        (
            "mmte.channels1".into(),
            MetaValue::U32(model.config.channels1 as u32),
        ),
        (
            "mmte.channels2".into(),
            MetaValue::U32(model.config.channels2 as u32),
        ),
        (
            "mmte.num_classes".into(),
            MetaValue::U32(model.config.num_classes as u32),
        ),
        (
            "mmte.class_names".into(),
            MetaValue::ArrayStr(model.class_names.clone()),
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
        (
            "mmte.train_images".into(),
            MetaValue::U32(model.train_images as u32),
        ),
    ];
    write_gguf_bytes(&metadata, &model.params).map_err(|e| e.to_string())
}

fn train_image_inner(input_json: &str) -> Result<String, String> {
    if input_json.len() > MAX_IMAGE_TRAIN_INPUT_BYTES {
        return Err(format!(
            "train request is {} bytes, over the \
             {MAX_IMAGE_TRAIN_INPUT_BYTES}-byte limit; use fewer or \
             smaller images, or train with the CLI \
             (mm-ai-train train-image)",
            input_json.len()
        ));
    }
    let value = parse_json_document(input_json).map_err(|e| format!("train request json: {e}"))?;
    let entries = match &value {
        Json::Obj(entries) => entries,
        _ => return Err("train request: expected a JSON object".into()),
    };
    let class_items = match object_field(entries, "classes") {
        Some(Json::Arr(items)) => items,
        Some(_) => {
            return Err("train request: \"classes\" must be an array of \
                 {\"name\": \"...\", \"images\": [\"<base64>\", ...]}"
                .into())
        }
        None => return Err("train request: \"classes\" is required".into()),
    };
    if class_items.len() < 2 {
        return Err(format!(
            "train request: need at least 2 classes, got {}; \
             name 2 or more classes with images each",
            class_items.len()
        ));
    }
    if class_items.len() > MAX_IMAGE_CLASSES {
        return Err(format!(
            "train request: {} classes, over the on-device limit \
             of {MAX_IMAGE_CLASSES} classes",
            class_items.len()
        ));
    }
    // Class names + image lists first (counts checked before any
    // decoding, so an oversized request fails fast).
    let mut class_names: Vec<String> = Vec::with_capacity(class_items.len());
    let mut class_images: Vec<&Vec<Json>> = Vec::with_capacity(class_items.len());
    let mut total_images = 0usize;
    for (index, item) in class_items.iter().enumerate() {
        let class_entries = match item {
            Json::Obj(entries) => entries,
            _ => {
                return Err(format!(
                    "train request: classes[{index}] must be an object \
                     {{\"name\": \"...\", \"images\": [...]}}"
                ))
            }
        };
        let name = match object_field(class_entries, "name") {
            Some(Json::Str(s)) => s.trim().to_string(),
            Some(_) => {
                return Err(format!(
                    "train request: classes[{index}] \"name\" must be a string"
                ))
            }
            None => {
                return Err(format!(
                    "train request: classes[{index}] \"name\" is required"
                ))
            }
        };
        if name.is_empty() {
            return Err(format!(
                "train request: classes[{index}] name is empty — name every class"
            ));
        }
        if name.chars().count() > 64 {
            return Err(format!(
                "train request: class name {name:?} is over 64 characters"
            ));
        }
        if class_names
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(&name))
        {
            return Err(format!(
                "train request: duplicate class name {name:?}; \
                 every class needs its own name"
            ));
        }
        let images = match object_field(class_entries, "images") {
            Some(Json::Arr(items)) => items,
            Some(_) => {
                return Err(format!(
                    "train request: class {name:?} \"images\" must be an \
                     array of base64 strings"
                ))
            }
            None => {
                return Err(format!(
                    "train request: class {name:?} \"images\" is required"
                ))
            }
        };
        if images.is_empty() {
            return Err(format!(
                "train request: class {name:?} has no images; \
                 add at least 1 image per class (10 or more is better)"
            ));
        }
        total_images += images.len();
        class_names.push(name);
        class_images.push(images);
    }
    if total_images > MAX_TRAIN_IMAGES {
        return Err(format!(
            "train request: {total_images} images, over the \
             on-device limit of {MAX_TRAIN_IMAGES} images; use \
             fewer images or train with the CLI \
             (mm-ai-train train-image)"
        ));
    }

    let epochs = train_int_field(entries, "epochs", 30, 1, MAX_IMAGE_EPOCHS)?;
    // "image_size" is the documented field; "size" is accepted as
    // the CLI flag's name for the same knob.
    let size = match object_field(entries, "image_size") {
        None | Some(Json::Null) => train_int_field(entries, "size", 16, 8, MAX_IMAGE_SIZE)?,
        _ => train_int_field(entries, "image_size", 16, 8, MAX_IMAGE_SIZE)?,
    };
    let channels1 = train_int_field(entries, "channels1", 8, 2, MAX_IMAGE_CHANNELS1)?;
    let channels2 = train_int_field(entries, "channels2", 16, 2, MAX_IMAGE_CHANNELS2)?;
    let batch_size = train_int_field(entries, "batch_size", 32, 1, 64)?;
    let lr = match object_field(entries, "lr") {
        None | Some(Json::Null) => 0.005f32,
        Some(Json::Num(n)) if n.is_finite() => n.clamp(0.0001, 0.05) as f32,
        Some(_) => return Err("train request: \"lr\" must be a number".into()),
    };
    let seed = match object_field(entries, "seed") {
        None | Some(Json::Null) => 42u64,
        Some(Json::Num(n)) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => *n as u64,
        Some(_) => return Err("train request: \"seed\" must be a non-negative integer".into()),
    };
    let val_split = match object_field(entries, "val_split") {
        None | Some(Json::Null) => 0.2f64,
        Some(Json::Num(n)) if n.is_finite() => n.clamp(0.0, 0.5),
        Some(_) => return Err("train request: \"val_split\" must be a number".into()),
    };
    let work = epochs as f64
        * total_images as f64
        * (size as f64 / 16.0).powi(2)
        * ((channels1 as f64 + channels1 as f64 * channels2 as f64 / 4.0) / 40.0);
    if work > MAX_IMAGE_TRAIN_WORK {
        return Err(format!(
            "training request is too large for on-device training \
             ({total_images} images, {epochs} epochs, {size}x{size} \
             input, channels {channels1}/{channels2}); reduce \
             epochs, images or model size, or train with the CLI \
             (mm-ai-train train-image)"
        ));
    }

    // Decode + resize every image to the square grayscale input.
    let mut images: Vec<Vec<f32>> = Vec::with_capacity(total_images);
    let mut labels: Vec<usize> = Vec::with_capacity(total_images);
    let mut total_bytes = 0usize;
    for (label, (name, items)) in class_names.iter().zip(&class_images).enumerate() {
        for (index, item) in items.iter().enumerate() {
            let base64 = match item {
                Json::Str(s) => s.as_str(),
                _ => {
                    return Err(format!(
                        "train request: class {name:?} image {} must be \
                         a base64 string",
                        index + 1
                    ))
                }
            };
            let what = format!("class {name:?} image {}", index + 1);
            let (pixels, byte_len) = decode_image_for_model(base64, &what, size)?;
            total_bytes += byte_len;
            if total_bytes > MAX_IMAGE_TOTAL_BYTES {
                return Err(format!(
                    "train request: images total over the on-device \
                     limit of {MAX_IMAGE_TOTAL_BYTES} bytes (16 MiB); \
                     use fewer or smaller images, or train with the \
                     CLI (mm-ai-train train-image)"
                ));
            }
            images.push(pixels);
            labels.push(label);
        }
    }
    let class_counts: Vec<usize> = class_images.iter().map(|items| items.len()).collect();
    let dataset = ImageDataset {
        size,
        class_names: class_names.clone(),
        images,
        labels,
    };
    let (train_set, val_set) = split_image_dataset(&dataset, val_split, seed);

    let config = CnnConfig {
        input_size: size,
        channels1,
        channels2,
        num_classes: class_names.len(),
    };
    let mut model = Cnn::new(config, &mut Rng::new(seed)).map_err(|e| e.to_string())?;
    let mut history: Vec<(usize, f64, f64)> = Vec::with_capacity(epochs);
    let (loss_last, accuracy_last) = model
        .train(
            &train_set,
            epochs,
            batch_size,
            lr,
            seed,
            |epoch, loss, acc| {
                history.push((epoch, loss, acc));
            },
        )
        .map_err(|e| e.to_string())?;
    let (loss_first, accuracy_first) = history
        .first()
        .map(|&(_, loss, acc)| (loss, acc))
        .unwrap_or((loss_last, accuracy_last));
    if !loss_first.is_finite() || !loss_last.is_finite() {
        return Err(format!(
            "training produced a non-finite loss ({loss_first} -> \
             {loss_last}); try a smaller learning rate"
        ));
    }
    // Held-out accuracy when a validation split was possible
    // (every class needs 5+ images for its share), else the
    // final train accuracy — the CLI train-image semantics. The
    // reply keeps both numbers separate so the app can label
    // them honestly.
    let validation_accuracy = match &val_set {
        Some(val) => Some(model.accuracy(val).map_err(|e| e.to_string())?),
        None => None,
    };
    let final_accuracy = validation_accuracy.unwrap_or(accuracy_last);
    let model_file = ImageModelFile {
        config,
        class_names: class_names.clone(),
        final_loss: loss_last,
        final_accuracy: Some(final_accuracy),
        train_images: train_set.len(),
        params: model.params().to_vec(),
    };
    if model_file
        .params
        .iter()
        .any(|p| p.data.iter().any(|v| !v.is_finite()))
    {
        return Err("training produced non-finite weights; try a smaller learning rate".into());
    }
    let gguf = image_gguf_bytes(&model_file)?;
    // Round-trip before returning: bytes that do not load back as
    // an image model must fail here, not when the app predicts.
    let parsed = parse_gguf_bytes(&gguf).map_err(|e| e.to_string())?;
    image_from_gguf(&parsed).map_err(|e| e.to_string())?;

    let classes_json: Vec<String> = class_names.iter().map(|c| json_escape(c)).collect();
    let counts_json: Vec<String> = class_counts.iter().map(|n| n.to_string()).collect();
    let history_json: Vec<String> = history
        .iter()
        .map(|(epoch, loss, acc)| {
            format!("{{\"epoch\":{epoch},\"loss\":{loss:?},\"accuracy\":{acc:?}}}")
        })
        .collect();
    let validation_json = match validation_accuracy {
        Some(acc) => format!("{acc:?}"),
        None => "null".to_string(),
    };
    Ok(format!(
        "{{\"ok\":true,\"loss_first\":{loss_first:?},\"loss_last\":{loss_last:?},\
         \"accuracy_first\":{accuracy_first:?},\"accuracy_last\":{accuracy_last:?},\
         \"validation_accuracy\":{validation_json},\"epochs\":{epochs},\
         \"images\":{total_images},\"train_images\":{},\
         \"classes\":[{}],\"class_counts\":[{}],\"input_size\":{size},\
         \"history\":[{}],\"gguf_base64\":\"{}\"}}",
        train_set.len(),
        classes_json.join(","),
        counts_json.join(","),
        history_json.join(","),
        base64_encode(&gguf)
    ))
}

/// Train a tiny CNN on labelled images, on-device — the app Train
/// page's Image mode. This is the FFI twin of the CLI
/// `mm-ai-train train-image` (same CNN, same grayscale square
/// resize, same stratified validation split, same GGUF output);
/// it runs synchronously on the calling thread, so the app calls
/// it from a background isolate.
///
/// - `input_json`: `{"classes": [{"name": "cat", "images":
///   ["<base64 PNG/JPEG/PGM/PPM>", ...]}, ...], "epochs": N,
///   "image_size": N, "channels1": N, "channels2": N,
///   "batch_size": N, "lr": f, "val_split": f, "seed": N}`. Only
///   `classes` is required (2+ classes, 1+ image each; names are
///   trimmed, must be non-empty, unique ignoring case, and at
///   most 64 characters). Images are raw base64 file bytes (no
///   `data:` prefix); the format is sniffed from the bytes and
///   EXIF orientation is applied. Colour becomes grayscale and
///   the aspect ratio is squashed to the square input — the
///   honest limits of this tiny CNN. Unknown fields are ignored.
///
/// Defaults (small, phone-sized; the CLI defaults): epochs 30,
/// image_size 16, channels 8/16, batch_size 32, lr 0.005,
/// val_split 0.2, seed 42. On-device limits: at most 20 classes
/// and 500 images, each image at most 4 MiB decoded and 4096px /
/// 8 megapixels, 16 MiB decoded total (24 MiB input JSON) — over
/// a limit is a clear error naming the class and image, never
/// silent truncation. Hyper-parameters are clamped (epochs
/// 1..=100, image_size 8..=32, channels1 2..=16, channels2
/// 2..=32, batch_size 1..=64, lr 0.0001..=0.05, val_split
/// 0..=0.5), and a combined work budget rejects combinations
/// that would run for a very long time on a phone — the error
/// says what to reduce. Bigger training belongs to the CLI.
///
/// Returns a caller-owned JSON string (free with
/// [`mmte_free_string`]): success `{"ok": true, "loss_first": f,
/// "loss_last": f, "accuracy_first": f, "accuracy_last": f,
/// "validation_accuracy": f|null, "epochs": N, "images": N,
/// "train_images": N, "classes": [...], "class_counts": [...],
/// "input_size": N, "history": [{"epoch", "loss", "accuracy"}],
/// "gguf_base64": "..."}` where the base64 decodes to an image
/// GGUF (`mmte-cnn`, the file `train-image --out model.gguf`
/// writes) that [`mmte_predict_image_json`] /
/// [`mmte_model_info_json`] accept directly; failure
/// `{"ok": false, "error": "..."}` (also in
/// [`mmte_last_error`]). `accuracy_last` is the final epoch's
/// train accuracy; `validation_accuracy` is held-out accuracy,
/// or null when no class had the 5+ images a validation split
/// needs. `epochs`/`input_size` echo the clamped values actually
/// run. Never returns null for bad input; null only if
/// allocating the result string itself fails.
#[no_mangle]
pub extern "C" fn mmte_train_image_json(input_json: *const c_char) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if input_json.is_null() {
            return train_error_json("mmte_train_image_json: null argument");
        }
        // SAFETY: as in mmte_predict_json, a non-null pointer must be
        // a valid NUL-terminated string for the call duration.
        let input_text = match unsafe { CStr::from_ptr(input_json) }.to_str() {
            Ok(text) => text,
            Err(_) => {
                return train_error_json("mmte_train_image_json: input_json is not valid UTF-8")
            }
        };
        match train_image_inner(input_text) {
            Ok(json) => {
                clear_last_error();
                json
            }
            Err(message) => train_error_json(&message),
        }
    }));
    let json = match result {
        Ok(json) => json,
        Err(_) => train_error_json("mmte_train_image_json: internal panic caught"),
    };
    into_c_string(json)
}

fn predict_image_inner(bytes: &[u8], image_base64: &str) -> Result<String, String> {
    let (model, arch) = any_model_from_gguf_bytes(bytes)?;
    let file = match model {
        AnyModelFile::Image(file) => file,
        AnyModelFile::Text(_) | AnyModelFile::Llama(_) => {
            return Err("this GGUF is a text (mmte-gpt/llama) model, not an \
                 image (mmte-cnn) model; pick an image model GGUF for \
                 image prediction"
                .into())
        }
        AnyModelFile::Mlp(_) => {
            return Err("this GGUF is an MLP (mmte-mlp) model, not an image \
                 (mmte-cnn) model; pick an image model GGUF for \
                 image prediction"
                .into())
        }
        AnyModelFile::Audio(_) | AnyModelFile::Forecast(_) => {
            return Err("this GGUF is an audio/forecast model, not an image \
                 (mmte-cnn) model; pick an image model GGUF for \
                 image prediction"
                .into())
        }
    };
    let _ = arch;
    let cnn = file.to_cnn().map_err(|e| e.to_string())?;
    let (pixels, _byte_len) =
        decode_image_for_model(image_base64, "image", file.config.input_size)?;
    let probabilities = cnn.predict_proba(&pixels).map_err(|e| e.to_string())?;
    if probabilities.len() != file.class_names.len() || probabilities.iter().any(|p| !p.is_finite())
    {
        return Err("prediction produced invalid probabilities".into());
    }
    let best = probabilities
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let classes: Vec<String> = file.class_names.iter().map(|c| json_escape(c)).collect();
    let probs: Vec<String> = probabilities.iter().map(|p| format!("{p:?}")).collect();
    Ok(format!(
        "{{\"ok\":true,\"classes\":[{}],\"probabilities\":[{}],\
         \"predicted\":{},\"predicted_index\":{best},\"input_size\":{}}}",
        classes.join(","),
        probs.join(","),
        json_escape(&file.class_names[best]),
        file.config.input_size
    ))
}

/// Predict one image with an image (tiny CNN) GGUF model held in
/// memory — the app Bot page's image prediction. The FFI twin of
/// the CLI `mm-ai-train predict-image` (same grayscale square
/// resize to the model's input size, EXIF orientation applied).
///
/// - `model_bytes` / `model_len`: the whole `.gguf` file's bytes
///   (`general.architecture = "mmte-cnn"`, as `mm-ai-train
///   train-image --out model.gguf` writes), borrowed for the
///   call duration. The model is re-parsed from bytes on every
///   call — the FFI surface stays stateless and the app owns the
///   bytes; fine for the tiny models this engine trains.
/// - `image_base64`: raw base64 PNG/JPEG/PGM/PPM file bytes (no
///   `data:` prefix), at most 4 MiB decoded and 4096px / 8
///   megapixels — over a limit is a clear error.
///
/// Returns a caller-owned JSON string (free with
/// [`mmte_free_string`]): success `{"ok": true, "classes": [...],
/// "probabilities": [...], "predicted": "...",
/// "predicted_index": N, "input_size": N}` (probabilities in
/// class order, summing to ~1); failure `{"ok": false, "error":
/// "..."}` (also in [`mmte_last_error`]) on any bad input:
/// null/empty/oversized buffers, non-UTF-8 or invalid base64, an
/// undecodable or oversized image, not GGUF, or a non-image
/// (MLP/text/foreign) model. Never returns null for bad input;
/// null only if allocating the result string itself fails.
#[no_mangle]
pub extern "C" fn mmte_predict_image_json(
    model_bytes: *const u8,
    model_len: usize,
    image_base64: *const c_char,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if image_base64.is_null() {
            return train_error_json("mmte_predict_image_json: image_base64 is null");
        }
        // SAFETY: as in mmte_predict_json, non-null pointers must be
        // valid for the call duration (documented contract).
        let bytes = match unsafe {
            borrow_model_bytes(model_bytes, model_len, "mmte_predict_image_json")
        } {
            Ok(bytes) => bytes,
            Err(message) => return train_error_json(&message),
        };
        let image_text = match unsafe { CStr::from_ptr(image_base64) }.to_str() {
            Ok(text) => text,
            Err(_) => {
                return train_error_json("mmte_predict_image_json: image_base64 is not valid UTF-8")
            }
        };
        match predict_image_inner(bytes, image_text) {
            Ok(json) => {
                clear_last_error();
                json
            }
            Err(message) => train_error_json(&message),
        }
    }));
    let json = match result {
        Ok(json) => json,
        Err(_) => train_error_json("mmte_predict_image_json: internal panic caught"),
    };
    into_c_string(json)
}

// ------------------------------------------------- audio/forecast train/predict

const MAX_AUDIO_TRAIN_INPUT_BYTES: usize = 48 * 1024 * 1024;
const MAX_AUDIO_TOTAL_BYTES: usize = 32 * 1024 * 1024;
const MAX_AUDIO_FILE_BYTES: usize = 16 * 1024 * 1024;
const MAX_AUDIO_CLASSES: usize = 20;
const MAX_TRAIN_AUDIO_FILES: usize = 500;
const MAX_AUDIO_EPOCHS: usize = 300;
const MAX_FORECAST_INPUT_BYTES: usize = 4 * 1024 * 1024;
/// Largest whole input JSON accepted by
/// [`mmte_predict_forecast_json`]: the base64 GGUF model dominates
/// (same ceiling as the audio predict request, whose model also
/// crosses base64-encoded in the single JSON argument).
const MAX_FORECAST_PREDICT_INPUT_BYTES: usize = 48 * 1024 * 1024;
/// Most recent values accepted by [`mmte_predict_forecast_json`]
/// (the same series-length ceiling forecast training uses; only
/// the last `window` values are actually read).
const MAX_FORECAST_PREDICT_VALUES: usize = 100_000;

fn train_audio_inner(input_json: &str) -> Result<String, String> {
    if input_json.len() > MAX_AUDIO_TRAIN_INPUT_BYTES {
        return Err(format!(
            "train request is {} bytes, over the {MAX_AUDIO_TRAIN_INPUT_BYTES}-byte limit; \
             use fewer or smaller WAV files, or train with the CLI (mm-ai-train train-audio)",
            input_json.len()
        ));
    }
    let value = parse_json_document(input_json).map_err(|e| format!("train request json: {e}"))?;
    let entries = match &value {
        Json::Obj(entries) => entries,
        _ => return Err("train request: expected a JSON object".into()),
    };
    let class_items = match object_field(entries, "classes") {
        Some(Json::Arr(items)) => items,
        _ => {
            return Err("train request: \"classes\" must be an array of \
                 {\"name\": \"...\", \"files_b64\": [\"<wav base64>\", ...]}"
                .into())
        }
    };
    if class_items.len() < 2 || class_items.len() > MAX_AUDIO_CLASSES {
        return Err(format!(
            "train request: need 2..={MAX_AUDIO_CLASSES} classes, got {}",
            class_items.len()
        ));
    }
    let mut class_names: Vec<String> = Vec::new();
    let mut features: Vec<Vec<f32>> = Vec::new();
    let mut labels: Vec<usize> = Vec::new();
    let mut total_bytes = 0usize;
    let mut sample_rate = 0u32;
    for (label, item) in class_items.iter().enumerate() {
        let class_entries = match item {
            Json::Obj(entries) => entries,
            _ => return Err(format!("train request: classes[{label}] must be an object")),
        };
        let name = match object_field(class_entries, "name") {
            Some(Json::Str(s)) if !s.trim().is_empty() && s.chars().count() <= 64 => {
                s.trim().to_string()
            }
            _ => {
                return Err(format!(
                "train request: classes[{label}] \"name\" must be a non-empty string (<=64 chars)"
            ))
            }
        };
        if class_names.iter().any(|n| n.eq_ignore_ascii_case(&name)) {
            return Err(format!("train request: duplicate class name {name:?}"));
        }
        let files = match object_field(class_entries, "files_b64") {
            Some(Json::Arr(items)) if !items.is_empty() => items,
            _ => {
                return Err(format!(
                    "train request: class {name:?} \"files_b64\" must be a non-empty array"
                ))
            }
        };
        for (index, file) in files.iter().enumerate() {
            let base64 = match file {
                Json::Str(s) => s.as_str(),
                _ => {
                    return Err(format!(
                        "train request: class {name:?} file {} must be a base64 string",
                        index + 1
                    ))
                }
            };
            let what = format!("class {name:?} file {}", index + 1);
            let bytes = base64_decode(base64, &what, MAX_AUDIO_FILE_BYTES)?;
            total_bytes += bytes.len();
            if total_bytes > MAX_AUDIO_TOTAL_BYTES {
                return Err(format!(
                    "train request: WAV files total over the on-device limit of \
                     {MAX_AUDIO_TOTAL_BYTES} bytes; use fewer/smaller files or the CLI"
                ));
            }
            let wav = crate::audio::decode_audio(&bytes)
                .map_err(|e| format!("{what}: cannot decode audio ({e}); use WAV or FLAC"))?;
            if sample_rate == 0 {
                sample_rate = wav.sample_rate;
            }
            features.push(crate::audio::extract_features(
                &wav.samples,
                wav.sample_rate,
            ));
            labels.push(label);
            if features.len() > MAX_TRAIN_AUDIO_FILES {
                return Err(format!(
                    "train request: over the on-device limit of {MAX_TRAIN_AUDIO_FILES} files"
                ));
            }
        }
        class_names.push(name);
    }
    let epochs = train_int_field(entries, "epochs", 60, 1, MAX_AUDIO_EPOCHS)?;
    let hidden: Vec<usize> = match object_field(entries, "hidden") {
        None | Some(Json::Null) => vec![32],
        Some(Json::Arr(items)) if !items.is_empty() && items.len() <= 4 => {
            let mut out = Vec::new();
            for item in items {
                match item {
                    Json::Num(n) if n.is_finite() && n.fract() == 0.0 => {
                        out.push(n.clamp(4.0, 256.0) as usize)
                    }
                    _ => {
                        return Err("train request: \"hidden\" must be an array of integers".into())
                    }
                }
            }
            out
        }
        Some(_) => {
            return Err("train request: \"hidden\" must be an array of 1..=4 integers".into())
        }
    };
    let lr = match object_field(entries, "lr") {
        None | Some(Json::Null) => 0.01f32,
        Some(Json::Num(n)) if n.is_finite() => n.clamp(0.0001, 0.1) as f32,
        Some(_) => return Err("train request: \"lr\" must be a number".into()),
    };
    let seed = match object_field(entries, "seed") {
        None | Some(Json::Null) => 42u64,
        Some(Json::Num(n)) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => *n as u64,
        Some(_) => return Err("train request: \"seed\" must be a non-negative integer".into()),
    };
    let train_files = features.len();
    let (classifier, report) = crate::audio::AudioClassifier::train_at_sample_rate(
        &features,
        &labels,
        class_names.clone(),
        &hidden,
        epochs,
        lr,
        seed,
        sample_rate,
    )
    .map_err(|e| e.to_string())?;
    if !report.final_loss.is_finite() {
        return Err("training produced a non-finite loss; try a smaller learning rate".into());
    }
    let model_file = crate::checkpoint::AudioModelFile {
        classifier,
        final_loss: report.final_loss,
        final_accuracy: Some(report.accuracy as f64),
        train_files,
    };
    let gguf = crate::gguf::audio_gguf_bytes_quantized(&model_file, Quantization::F32)
        .map_err(|e| e.to_string())?;
    let parsed = parse_gguf_bytes(&gguf).map_err(|e| e.to_string())?;
    crate::gguf::audio_from_gguf(&parsed).map_err(|e| e.to_string())?;
    let classes_json: Vec<String> = class_names.iter().map(|c| json_escape(c)).collect();
    let encoded = base64_encode(&gguf);
    Ok(format!(
        "{{\"ok\":true,\"loss\":{:?},\"accuracy\":{:?},\"epochs\":{epochs},\
         \"files\":{train_files},\"classes\":[{}],\"gguf_b64\":\"{encoded}\",\
         \"gguf_base64\":\"{encoded}\"}}",
        report.final_loss,
        report.accuracy,
        classes_json.join(",")
    ))
}

/// Train a log-mel audio classifier on labelled WAV clips, on-device
/// (app Train page Audio mode; FFI twin of CLI `train-audio`).
/// Input: `{"classes":[{"name":"cat","files_b64":["<wav b64>"]}],
/// "epochs":60,"hidden":[32]}`. Returns `{"ok":true,"loss":f,
/// "accuracy":f,"classes":[...],"gguf_b64":"..."}` (mmte-audio GGUF)
/// or `{"ok":false,"error":"..."}`. Caller frees with
/// [`mmte_free_string`]. Null-safe and panic-safe.
#[no_mangle]
pub extern "C" fn mmte_train_audio_json(input_json: *const c_char) -> *mut c_char {
    json_ffi_entry(input_json, "mmte_train_audio_json", train_audio_inner)
}

fn predict_audio_inner(input_json: &str) -> Result<String, String> {
    if input_json.len() > MAX_AUDIO_TRAIN_INPUT_BYTES {
        return Err("predict request is over the size limit".into());
    }
    let value =
        parse_json_document(input_json).map_err(|e| format!("predict request json: {e}"))?;
    let entries = match &value {
        Json::Obj(entries) => entries,
        _ => return Err("predict request: expected a JSON object".into()),
    };
    let gguf_b64 =
        match object_field(entries, "gguf_b64").or_else(|| object_field(entries, "gguf_base64")) {
            Some(Json::Str(s)) => s.as_str(),
            _ => return Err("predict request: \"gguf_b64\" is required".into()),
        };
    let wav_b64 = match object_field(entries, "wav_b64") {
        Some(Json::Str(s)) => s.as_str(),
        _ => return Err("predict request: \"wav_b64\" is required".into()),
    };
    let gguf = base64_decode(gguf_b64, "model", MAX_MODEL_BYTES)?;
    let (model, _arch) = any_model_from_gguf_bytes(&gguf)?;
    let file = match model {
        AnyModelFile::Audio(file) => file,
        _ => {
            return Err(
                "this GGUF is not an audio (mmte-audio) model; pick an audio model GGUF".into(),
            )
        }
    };
    let wav_bytes = base64_decode(wav_b64, "wav", MAX_AUDIO_FILE_BYTES)?;
    let wav = crate::audio::decode_audio(&wav_bytes)
        .map_err(|e| format!("cannot decode audio ({e}); use WAV or FLAC"))?;
    let probabilities = file.classifier.predict_wav(&wav);
    let best = probabilities
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let classes = file.classifier.classes();
    let classes_json: Vec<String> = classes.iter().map(|c| json_escape(c)).collect();
    let probs_json: Vec<String> = probabilities.iter().map(|p| format!("{p:?}")).collect();
    Ok(format!(
        "{{\"ok\":true,\"label\":{},\"predicted\":{},\"predicted_index\":{best},\
         \"classes\":[{}],\"probabilities\":[{}]}}",
        json_escape(&classes[best]),
        json_escape(&classes[best]),
        classes_json.join(","),
        probs_json.join(",")
    ))
}

/// Predict one WAV clip with an mmte-audio GGUF (app Bot page).
/// Input: `{"gguf_b64":"...","wav_b64":"..."}`. Returns
/// `{"ok":true,"label":"cat","classes":[...],"probabilities":[...]}`
/// or `{"ok":false,"error":"..."}`. Caller frees with
/// [`mmte_free_string`].
#[no_mangle]
pub extern "C" fn mmte_predict_audio_json(input_json: *const c_char) -> *mut c_char {
    json_ffi_entry(input_json, "mmte_predict_audio_json", predict_audio_inner)
}

/// Largest CSV accepted by [`mmte_tune_json`] (bytes of UTF-8 in the
/// `csv` field; the whole input JSON is capped separately).
const MAX_TUNE_CSV_BYTES: usize = 256 * 1024;
/// Largest whole input JSON accepted by [`mmte_tune_json`].
const MAX_TUNE_INPUT_BYTES: usize = 2 * 1024 * 1024;
/// Most trials one app tune search may run (the CLI allows more).
const MAX_TUNE_TRIALS: usize = 100;
/// Tune work budget in row-epochs across all trials (plus the final
/// retrain): rows x (sum of trial epochs + best epochs). Bounds a
/// phone run to seconds; over-budget requests are a clear error.
const MAX_TUNE_WORK: f64 = 2_000_000.0;

/// Optional `columns` field of a forecast request: trimmed non-empty
/// names, at most 64, no duplicates. Absent/null = `None`.
fn forecast_columns_field(entries: &[(String, Json)]) -> Result<Option<Vec<String>>, String> {
    match object_field(entries, "columns") {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Arr(items)) if !items.is_empty() && items.len() <= 64 => {
            let mut columns: Vec<String> = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Json::Str(s) if !s.trim().is_empty() && s.trim().chars().count() <= 128 => {
                        let name = s.trim().to_string();
                        if columns.contains(&name) {
                            return Err(format!("train request: duplicate column name {name:?}"));
                        }
                        columns.push(name);
                    }
                    _ => {
                        return Err(
                            "train request: \"columns\" must be non-empty name strings".into()
                        )
                    }
                }
            }
            Ok(Some(columns))
        }
        Some(_) => Err("train request: \"columns\" must be 1..=64 name strings".into()),
    }
}

/// Optional `target` field of a forecast request.
fn forecast_target_field(entries: &[(String, Json)]) -> Result<Option<String>, String> {
    match object_field(entries, "target") {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Str(s)) if !s.trim().is_empty() => Ok(Some(s.trim().to_string())),
        Some(_) => Err("train request: \"target\" must be a non-empty string".into()),
    }
}

/// `"columns":[...],"target":"..."` echo fragment (no leading comma),
/// or empty when there is nothing to echo.
fn forecast_echo_json(columns: Option<&[String]>, target: Option<&str>) -> String {
    match (columns, target) {
        (Some(columns), Some(target)) => {
            let names: Vec<String> = columns.iter().map(|c| json_escape(c)).collect();
            format!(
                ",\"columns\":[{}],\"target\":{}",
                names.join(","),
                json_escape(target)
            )
        }
        _ => String::new(),
    }
}

fn train_forecast_inner(input_json: &str) -> Result<String, String> {
    if input_json.len() > MAX_FORECAST_INPUT_BYTES {
        return Err(format!(
            "train request is {} bytes, over the {MAX_FORECAST_INPUT_BYTES}-byte limit",
            input_json.len()
        ));
    }
    let value = parse_json_document(input_json).map_err(|e| format!("train request json: {e}"))?;
    let entries = match &value {
        Json::Obj(entries) => entries,
        _ => return Err("train request: expected a JSON object".into()),
    };
    // Multivariate shape: {"rows":[[...],...],"columns":[...],
    // "target":"..."} (one row per time step, values in columns
    // order). Legacy shape: {"series":[...]} optionally naming its
    // single column via columns/target. Both present is ambiguous.
    let columns = forecast_columns_field(entries)?;
    let target = forecast_target_field(entries)?;
    let rows_field = object_field(entries, "rows");
    let series_field = object_field(entries, "series");
    if rows_field.is_some() && series_field.is_some() {
        return Err(
            "train request: send either \"series\" (univariate) or \"rows\" \
             (multivariate), not both"
                .into(),
        );
    }
    let multi_rows: Option<Vec<Vec<f32>>> = match rows_field {
        None | Some(Json::Null) => None,
        Some(Json::Arr(items)) if !items.is_empty() && items.len() <= 100_000 => {
            let width = columns.as_ref().map_or(0, |c| c.len());
            if width == 0 {
                return Err("train request: \"rows\" needs \"columns\" naming each value".into());
            }
            let mut rows = Vec::with_capacity(items.len());
            for (r, item) in items.iter().enumerate() {
                let cells = match item {
                    Json::Arr(cells) if cells.len() == width => cells,
                    _ => {
                        return Err(format!(
                            "train request: \"rows\"[{r}] must hold {width} numbers \
                             (one per column)"
                        ))
                    }
                };
                let mut row = Vec::with_capacity(width);
                for cell in cells {
                    match cell {
                        Json::Num(n) if n.is_finite() && (*n as f32).is_finite() => {
                            row.push(*n as f32)
                        }
                        _ => {
                            return Err(
                                "train request: \"rows\" values must be finite numbers".into()
                            )
                        }
                    }
                }
                rows.push(row);
            }
            Some(rows)
        }
        Some(_) => {
            return Err("train request: \"rows\" must be a non-empty array of number rows".into())
        }
    };
    let series: Vec<f32> = match series_field {
        Some(Json::Arr(items)) if !items.is_empty() && items.len() <= 100_000 => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Json::Num(n) if n.is_finite() && (*n as f32).is_finite() => out.push(*n as f32),
                    _ => return Err("train request: \"series\" must be finite numbers".into()),
                }
            }
            out
        }
        _ if multi_rows.is_some() => Vec::new(),
        _ => return Err("train request: \"series\" must be a non-empty number array".into()),
    };
    let window = train_int_field(entries, "window", 24, 1, 512)?;
    let horizon = train_int_field(entries, "horizon", 6, 1, 128)?;
    let epochs = train_int_field(entries, "epochs", 100, 1, 2000)?;
    let hidden: Vec<usize> = match object_field(entries, "hidden") {
        None | Some(Json::Null) => vec![64, 32],
        Some(Json::Arr(items)) if !items.is_empty() && items.len() <= 4 => {
            let mut out = Vec::new();
            for item in items {
                match item {
                    Json::Num(n) if n.is_finite() && n.fract() == 0.0 => {
                        out.push(n.clamp(4.0, 512.0) as usize)
                    }
                    _ => return Err("train request: \"hidden\" must be integers".into()),
                }
            }
            out
        }
        Some(_) => return Err("train request: \"hidden\" must be 1..=4 integers".into()),
    };
    let lr = match object_field(entries, "lr") {
        None | Some(Json::Null) => 0.01f32,
        Some(Json::Num(n)) if n.is_finite() => n.clamp(0.0001, 0.1) as f32,
        Some(_) => return Err("train request: \"lr\" must be a number".into()),
    };
    let seed = match object_field(entries, "seed") {
        None | Some(Json::Null) => 42u64,
        Some(Json::Num(n)) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => *n as u64,
        Some(_) => return Err("train request: \"seed\" must be a non-negative integer".into()),
    };
    let kind = match object_field(entries, "model") {
        None | Some(Json::Null) => crate::forecast::ForecastKind::Mlp,
        Some(Json::Str(name)) => crate::forecast::ForecastKind::from_name(name)
            .ok_or_else(|| "train request: \"model\" must be \"mlp\" or \"gru\"".to_string())?,
        Some(_) => return Err("train request: \"model\" must be \"mlp\" or \"gru\"".into()),
    };
    let hidden = if kind == crate::forecast::ForecastKind::Gru
        && object_field(entries, "hidden").is_none()
    {
        vec![32]
    } else {
        hidden
    };
    let (model, report, forecast, train_points, echo) = if let Some(rows) = &multi_rows {
        let columns = columns.clone().expect("rows validated with columns");
        let target = target.clone().ok_or(
            "train request: multivariate \"rows\" needs \"target\" naming the \
             column to forecast",
        )?;
        let target_idx = columns.iter().position(|c| c == &target).ok_or_else(|| {
            format!("train request: \"target\" {target:?} is not one of \"columns\"")
        })?;
        // Column-major for the core trainer.
        let multi: Vec<Vec<f32>> = (0..columns.len())
            .map(|c| rows.iter().map(|row| row[c]).collect())
            .collect();
        let (mut model, report) = crate::forecast::ForecastModel::train_multi_with_kind(
            kind, &multi, target_idx, window, horizon, &hidden, epochs, lr, seed,
        )
        .map_err(|e| e.to_string())?;
        model
            .set_column_names(columns.clone())
            .map_err(|e| e.to_string())?;
        let forecast = model
            .predict_multi_columns(&multi)
            .map_err(|e| e.to_string())?;
        let echo = forecast_echo_json(Some(&columns), Some(&target));
        (model, report, forecast, rows.len(), echo)
    } else {
        // Legacy univariate. columns/target may name the single
        // column; when they do, echo them back (and store the name)
        // so the app can tell a named model from an old build. A
        // multi-column list with a flat series is an error, never a
        // silent univariate train.
        let (mut model, report) = crate::forecast::ForecastModel::train_with_kind(
            kind, &series, window, horizon, &hidden, epochs, lr, seed,
        )
        .map_err(|e| e.to_string())?;
        let forecast = model.predict(&series).map_err(|e| e.to_string())?;
        let echo = match (&columns, &target) {
            (None, None) => String::new(),
            (Some(columns), target) if columns.len() == 1 => {
                let target = target.clone().unwrap_or_else(|| columns[0].clone());
                if target != columns[0] {
                    return Err(format!(
                        "train request: \"target\" {target:?} is not the single \
                         \"columns\" entry {:?}",
                        columns[0]
                    ));
                }
                model
                    .set_column_names(columns.clone())
                    .map_err(|e| e.to_string())?;
                forecast_echo_json(Some(columns), Some(&target))
            }
            (Some(columns), _) => {
                return Err(format!(
                    "train request: {} \"columns\" with a flat \"series\"; \
                     send \"rows\" for multivariate training",
                    columns.len()
                ))
            }
            (None, Some(target)) => {
                model
                    .set_column_names(vec![target.clone()])
                    .map_err(|e| e.to_string())?;
                forecast_echo_json(Some(std::slice::from_ref(target)), Some(target))
            }
        };
        (model, report, forecast, series.len(), echo)
    };
    let model_file = crate::checkpoint::ForecastModelFile {
        model,
        val_mae: report.val_mae as f64,
        val_rmse: report.val_rmse as f64,
        naive_val_mae: report.naive_val_mae as f64,
        naive_val_rmse: report.naive_val_rmse as f64,
        train_points,
    };
    let gguf = crate::gguf::forecast_gguf_bytes_quantized(&model_file, Quantization::F32)
        .map_err(|e| e.to_string())?;
    let parsed = parse_gguf_bytes(&gguf).map_err(|e| e.to_string())?;
    crate::gguf::forecast_from_gguf(&parsed).map_err(|e| e.to_string())?;
    let forecast_json: Vec<String> = forecast.iter().map(|v| format!("{v:?}")).collect();
    let encoded = base64_encode(&gguf);
    Ok(format!(
        "{{\"ok\":true,\"val_mae\":{:?},\"val_rmse\":{:?},\"naive_val_mae\":{:?},\
         \"naive_val_rmse\":{:?},\"train_mae\":{:?},\"forecast\":[{}]{echo},\
         \"gguf_b64\":\"{encoded}\",\"gguf_base64\":\"{encoded}\"}}",
        report.val_mae,
        report.val_rmse,
        report.naive_val_mae,
        report.naive_val_rmse,
        report.train_mae,
        forecast_json.join(",")
    ))
}

/// Train a forecast model on-device (app Train page Forecast mode;
/// FFI twin of CLI `train-forecast`).
/// Univariate input: `{"series":[1.0,...],"window":24,"horizon":6,
/// "epochs":100}` (optionally `"columns":["sales"],"target":"sales"`
/// naming the single column). Multivariate input:
/// `{"rows":[[12.0,30.0],...],"columns":["sales","temp"],
/// "target":"sales",...}` — one row per time step, values in
/// `columns` order; the model forecasts the target column only.
/// Returns `{"ok":true,"val_mae":f,"naive_val_mae":f,"forecast":[...],
/// "gguf_b64":"..."}` (mmte-forecast GGUF), echoing
/// `"columns"`/`"target"` whenever the request named them, or the
/// `{"ok":false,"error":"..."}` shape. Caller frees with
/// [`mmte_free_string`].
#[no_mangle]
pub extern "C" fn mmte_train_forecast_json(input_json: *const c_char) -> *mut c_char {
    json_ffi_entry(input_json, "mmte_train_forecast_json", train_forecast_inner)
}

fn predict_forecast_inner(input_json: &str) -> Result<String, String> {
    if input_json.len() > MAX_FORECAST_PREDICT_INPUT_BYTES {
        return Err(format!(
            "predict request is {} bytes, over the \
             {MAX_FORECAST_PREDICT_INPUT_BYTES}-byte limit",
            input_json.len()
        ));
    }
    let value =
        parse_json_document(input_json).map_err(|e| format!("predict request json: {e}"))?;
    let entries = match &value {
        Json::Obj(entries) => entries,
        _ => return Err("predict request: expected a JSON object".into()),
    };
    let gguf_b64 =
        match object_field(entries, "gguf_b64").or_else(|| object_field(entries, "gguf_base64")) {
            Some(Json::Str(s)) => s.as_str(),
            _ => return Err("predict request: \"gguf_b64\" is required".into()),
        };
    let gguf = base64_decode(gguf_b64, "model", MAX_MODEL_BYTES)?;
    let (model, _arch) = any_model_from_gguf_bytes(&gguf)?;
    let file = match model {
        AnyModelFile::Forecast(file) => file,
        _ => {
            return Err("this GGUF is not a forecast (mmte-forecast) model; \
                 pick a forecast model GGUF"
                .into())
        }
    };
    let window = file.model.window();
    let horizon = file.model.horizon();
    // Multivariate shape: {"rows":[[...],...]} — one row per time
    // step, values in the model's stored columns order. Legacy
    // shape: {"values":[...]} (aliases "recent"/"series"). The two
    // never mix, and each model kind accepts only its own shape, so
    // a multi-column model can never silently predict from one
    // column (or the reverse).
    let rows_field = object_field(entries, "rows");
    let values_field = object_field(entries, "values")
        .or_else(|| object_field(entries, "recent"))
        .or_else(|| object_field(entries, "series"));
    if rows_field.is_some() && values_field.is_some() {
        return Err(
            "predict request: send either \"values\" (univariate) or \"rows\" \
             (multivariate), not both"
                .into(),
        );
    }
    let (forecast, echo) = if let Some(rows_field) = rows_field {
        if !file.model.is_multivariate() {
            return Err(
                "predict request: \"rows\" needs a multivariate forecast model; \
                 this model is univariate (send \"values\")"
                    .into(),
            );
        }
        let items = match rows_field {
            Json::Arr(items) if !items.is_empty() => items,
            _ => {
                return Err(
                    "predict request: \"rows\" must be a non-empty array of number rows".into(),
                )
            }
        };
        if items.len() > MAX_FORECAST_PREDICT_VALUES {
            return Err(format!(
                "predict request: {} rows, over the {MAX_FORECAST_PREDICT_VALUES}-row limit",
                items.len()
            ));
        }
        let width = file.model.n_columns();
        let mut rows: Vec<Vec<f32>> = Vec::with_capacity(items.len());
        for (r, item) in items.iter().enumerate() {
            let cells = match item {
                Json::Arr(cells) if cells.len() == width => cells,
                _ => {
                    return Err(format!(
                        "predict request: \"rows\"[{r}] must hold {width} numbers \
                         (columns {})",
                        file.model.column_names().join(", ")
                    ))
                }
            };
            let mut row = Vec::with_capacity(width);
            for cell in cells {
                match cell {
                    Json::Num(n) if n.is_finite() && (*n as f32).is_finite() => row.push(*n as f32),
                    _ => {
                        return Err("predict request: \"rows\" values must be finite numbers".into())
                    }
                }
            }
            rows.push(row);
        }
        if rows.len() < window {
            return Err(format!(
                "predict request: need at least {window} recent rows \
                 (this model's window), got {}",
                rows.len()
            ));
        }
        // Extra older rows are ignored (predict_multi reads the tail).
        let forecast = file.model.predict_multi(&rows).map_err(|e| e.to_string())?;
        let echo = forecast_echo_json(Some(file.model.column_names()), file.model.target_name());
        (forecast, echo)
    } else {
        if file.model.is_multivariate() {
            return Err(format!(
                "predict request: this is a multivariate forecast model \
                 (columns {}, target {}); send \"rows\" with one row per time step",
                file.model.column_names().join(", "),
                file.model.target_name().unwrap_or("?")
            ));
        }
        let value_items = match values_field {
            Some(Json::Arr(items)) if !items.is_empty() => items,
            _ => {
                return Err(
                    "predict request: \"values\" must be a non-empty array of numbers".into(),
                )
            }
        };
        if value_items.len() > MAX_FORECAST_PREDICT_VALUES {
            return Err(format!(
                "predict request: {} values, over the {MAX_FORECAST_PREDICT_VALUES}-value limit",
                value_items.len()
            ));
        }
        let mut values: Vec<f32> = Vec::with_capacity(value_items.len());
        for (index, item) in value_items.iter().enumerate() {
            match item {
                Json::Num(n) if n.is_finite() && (*n as f32).is_finite() => values.push(*n as f32),
                _ => {
                    return Err(format!(
                        "predict request: \"values\"[{index}] must be a finite number"
                    ))
                }
            }
        }
        if values.len() < window {
            return Err(format!(
                "predict request: need at least {window} recent values \
                 (this model's window), got {}",
                values.len()
            ));
        }
        // Extra older values are ignored: predict reads the last
        // `window` values (the CLI `predict-forecast` behaviour).
        let forecast = file.model.predict(&values).map_err(|e| e.to_string())?;
        (forecast, String::new())
    };
    if forecast.len() != horizon || forecast.iter().any(|v| !v.is_finite()) {
        return Err("prediction produced invalid forecast values".into());
    }
    let forecast_json: Vec<String> = forecast.iter().map(|v| format!("{v:?}")).collect();
    Ok(format!(
        "{{\"ok\":true,\"forecast\":[{}],\"window\":{window},\"horizon\":{horizon}{echo}}}",
        forecast_json.join(",")
    ))
}

/// Predict the next `horizon` values with an mmte-forecast GGUF
/// (app Bot page; FFI twin of CLI `predict-forecast`).
/// Univariate input: `{"gguf_b64":"...","values":[1.0,...]}`.
/// Multivariate input: `{"gguf_b64":"...","rows":[[12.0,30.0],...]}`
/// (one row per time step, values in the model's stored `columns`
/// order; the reply echoes `columns`/`target`). The model
/// crosses base64-encoded in the single JSON argument (the
/// [`mmte_predict_audio_json`] convention), and `values` are the
/// recent values oldest-first: at least the model's `window` of
/// them, at most 100,000, all finite; extra older values are
/// ignored. Returns `{"ok":true,"forecast":[...],"window":W,
/// "horizon":H}` (exactly `horizon` values, original units) or
/// `{"ok":false,"error":"..."}` on any bad input: oversized
/// request, missing/invalid base64, not GGUF, a non-forecast
/// model, or too few / non-finite values. Caller frees with
/// [`mmte_free_string`]. Null-safe and panic-safe.
#[no_mangle]
pub extern "C" fn mmte_predict_forecast_json(input_json: *const c_char) -> *mut c_char {
    json_ffi_entry(
        input_json,
        "mmte_predict_forecast_json",
        predict_forecast_inner,
    )
}

fn tune_inner(input_json: &str) -> Result<String, String> {
    if input_json.len() > MAX_TUNE_INPUT_BYTES {
        return Err(format!(
            "tune request is {} bytes, over the {MAX_TUNE_INPUT_BYTES}-byte limit",
            input_json.len()
        ));
    }
    let value = parse_json_document(input_json).map_err(|e| format!("tune request json: {e}"))?;
    let entries = match &value {
        Json::Obj(entries) => entries,
        _ => return Err("tune request: expected a JSON object".into()),
    };
    let csv = match object_field(entries, "csv") {
        Some(Json::Str(s)) if !s.trim().is_empty() => s.as_str(),
        _ => return Err("tune request: \"csv\" must be the pasted CSV text".into()),
    };
    if csv.len() > MAX_TUNE_CSV_BYTES {
        return Err(format!(
            "tune request: csv is {} bytes, over the {MAX_TUNE_CSV_BYTES}-byte limit; \
             paste fewer rows or use the CLI (mm-ai-train tune)",
            csv.len()
        ));
    }
    let label = match object_field(entries, "label") {
        Some(Json::Str(s)) if !s.trim().is_empty() => s.trim().to_string(),
        _ => return Err("tune request: \"label\" must name the label column".into()),
    };
    let search = match object_field(entries, "search") {
        None | Some(Json::Null) => crate::tune::SearchKind::Random,
        Some(Json::Str(name)) => crate::tune::SearchKind::from_name(name)
            .ok_or_else(|| "tune request: \"search\" must be \"grid\" or \"random\"".to_string())?,
        Some(_) => return Err("tune request: \"search\" must be \"grid\" or \"random\"".into()),
    };
    let trials = train_int_field(entries, "trials", 12, 1, MAX_TUNE_TRIALS)?;
    let seed = match object_field(entries, "seed") {
        None | Some(Json::Null) => 42u64,
        Some(Json::Num(n)) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => *n as u64,
        Some(_) => return Err("tune request: \"seed\" must be a non-negative integer".into()),
    };

    // Classification only in the app (the CLI `tune --task regression`
    // covers regression): every column except the label is a numeric
    // feature, exactly like the app CSV trainer.
    let columns = crate::formats::csv_columns(csv).map_err(|e| e.to_string())?;
    if !columns.contains(&label) {
        return Err(format!(
            "tune request: label column {label:?} is not in the CSV header {columns:?}"
        ));
    }
    let feature_names: Vec<String> = columns.iter().filter(|c| **c != label).cloned().collect();
    if feature_names.is_empty() {
        return Err("tune request: CSV needs at least one feature column".into());
    }
    let feature_refs: Vec<&str> = feature_names.iter().map(|s| s.as_str()).collect();
    let (dataset, class_names) =
        crate::formats::classification_from_csv_str_labeled(csv, &feature_refs, &label)
            .map_err(|e| e.to_string())?;

    // Standardize features like the CLI `train`/`tune` commands; the
    // stats travel in the saved model so prediction applies the same
    // transform.
    let dim = dataset.input_dim();
    let n = dataset.len() as f32;
    let mut mean = vec![0.0f32; dim];
    for row in dataset.inputs() {
        for (i, v) in row.iter().enumerate() {
            mean[i] += v / n;
        }
    }
    let mut var = vec![0.0f32; dim];
    for row in dataset.inputs() {
        for (i, v) in row.iter().enumerate() {
            var[i] += (v - mean[i]) * (v - mean[i]) / n;
        }
    }
    let std: Vec<f32> = var
        .iter()
        .map(|v| {
            let s = v.sqrt();
            if s < 1e-8 {
                1.0
            } else {
                s
            }
        })
        .collect();
    let inputs: Vec<Vec<f32>> = dataset
        .inputs()
        .iter()
        .map(|row| {
            row.iter()
                .zip(&mean)
                .zip(&std)
                .map(|((x, m), s)| (x - m) / s)
                .collect()
        })
        .collect();
    let standardized = crate::data::Dataset::classification(inputs, dataset.labels().to_vec())
        .map_err(|e| e.to_string())?;

    // App search space: random draws sample lr log-uniformly and
    // width/epochs from small lists; grid is the 3x2 default product.
    let config = match search {
        crate::tune::SearchKind::Grid => crate::tune::TuneConfig {
            search,
            seed,
            ..crate::tune::TuneConfig::default()
        },
        crate::tune::SearchKind::Random => crate::tune::TuneConfig {
            search,
            lrs: vec![0.001, 0.01, 0.05],
            hidden_sizes: vec![8, 16, 32, 64],
            epochs_list: vec![30, 60, 100],
            trials,
            seed,
            log_uniform_lr: true,
            lr_range: Some((0.0001, 0.1)),
            ..crate::tune::TuneConfig::default()
        },
    };
    let max_epochs = config.epochs_list.iter().max().copied().unwrap_or(0) as f64;
    let trial_count = match search {
        crate::tune::SearchKind::Grid => {
            (config.lrs.len() * config.hidden_sizes.len() * config.epochs_list.len()) as f64
        }
        crate::tune::SearchKind::Random => trials as f64,
    };
    let work = dataset.len() as f64 * max_epochs * (trial_count + 1.0);
    if work > MAX_TUNE_WORK {
        return Err(format!(
            "tune request: {} rows x {trial_count:.0} trials is over the on-device \
             work budget; paste fewer rows, ask for fewer trials, or use the CLI \
             (mm-ai-train tune)",
            dataset.len()
        ));
    }

    let result = crate::tune::tune_mlp(&standardized, &config).map_err(|e| e.to_string())?;
    let best = result.best_params();
    // Retrain the winner on ALL rows for the model the app keeps.
    let (model, final_loss) = crate::tune::train_with_params(
        &standardized,
        &best,
        config.batch_size,
        config.activation,
        config.seed,
    )
    .map_err(|e| e.to_string())?;
    let flat_inputs: Vec<f32> = standardized.inputs().iter().flatten().copied().collect();
    let final_accuracy = crate::train::accuracy(&model, &flat_inputs, standardized.labels())
        .map_err(|e| e.to_string())? as f64;
    let model_file = crate::checkpoint::ModelFile {
        sizes: model.sizes(),
        activation: config.activation,
        classification: true,
        feature_names,
        label_name: label,
        class_names,
        output_names: Vec::new(),
        mean,
        std,
        target_mean: Vec::new(),
        target_std: Vec::new(),
        final_loss,
        final_accuracy: Some(final_accuracy),
        params: model.params().to_vec(),
    };
    let model_json =
        crate::checkpoint::model_to_json_string(&model_file).map_err(|e| e.to_string())?;
    // GGUF via the same builder mmte_export_gguf uses, then verify it
    // parses back before it crosses the boundary.
    let gguf = export_gguf_inner(&model_json)?;
    let parsed = parse_gguf_bytes(&gguf).map_err(|e| e.to_string())?;
    mlp_from_gguf(&parsed).map_err(|e| e.to_string())?;
    let trials_json: Vec<String> = result
        .trials
        .iter()
        .map(|trial| {
            format!(
                "{{\"lr\":{:?},\"hidden\":{},\"epochs\":{},\"val_metric\":{:?}}}",
                trial.params.lr, trial.params.hidden, trial.params.epochs, trial.val_metric
            )
        })
        .collect();
    Ok(format!(
        "{{\"ok\":true,\"best\":{{\"lr\":{:?},\"hidden\":{},\"epochs\":{}}},\
         \"val_metric\":{:?},\"trials\":[{}],\
         \"model_gguf_base64\":\"{}\",\"model_json\":{}}}",
        best.lr,
        best.hidden,
        best.epochs,
        result.best_val_metric(),
        trials_json.join(","),
        base64_encode(&gguf),
        json_escape(&model_json)
    ))
}

/// Hyperparameter search on pasted CSV (app Train page tune mode; FFI
/// twin of CLI `tune`, classification only).
/// Input: `{"csv":"x1,x2,label\n...","label":"label",
/// "search":"random","trials":12,"seed":42}` — `search` is `grid`
/// (fixed 3x2 product, `trials` ignored) or `random` (`trials` draws,
/// at most 100, lr log-uniform in 0.0001..=0.1). CSV is capped at
/// 256 KB and the whole search at an on-device work budget; over-cap
/// requests are clear errors, never silent truncation. Each trial
/// trains a single-hidden-layer MLP on part of the rows and is scored
/// by held-out validation accuracy; the winner is retrained on all
/// rows. Returns `{"ok":true,"best":{"lr":f,"hidden":n,"epochs":n},
/// "val_metric":f,"trials":[{"lr":f,"hidden":n,"epochs":n,
/// "val_metric":f},...],"model_gguf_base64":"...","model_json":"..."}`
/// (best model as mmte-mlp GGUF plus the app/CLI model JSON) or the
/// `{"ok":false,"error":"..."}` shape. Caller frees with
/// [`mmte_free_string`]. Null-safe and panic-safe.
#[no_mangle]
pub extern "C" fn mmte_tune_json(input_json: *const c_char) -> *mut c_char {
    json_ffi_entry(input_json, "mmte_tune_json", tune_inner)
}

/// Shared tabular-CSV request parsing for [`mmte_cv_json`] and
/// [`mmte_train_ensemble_json`] (same conventions as [`mmte_tune_json`],
/// plus `task`/`hidden`/`epochs`/`lr` from the app Train page).
/// Returns the standardized dataset and the metadata a saved model
/// needs. Standardization uses all rows, like CLI `train`.
struct TabularRequest {
    standardized: crate::data::Dataset,
    raw: crate::data::Dataset,
    feature_names: Vec<String>,
    label: String,
    class_names: Vec<String>,
    output_names: Vec<String>,
    mean: Vec<f32>,
    std: Vec<f32>,
    target_mean: Vec<f32>,
    target_std: Vec<f32>,
    regression: bool,
    hidden: usize,
    epochs: usize,
    lr: f32,
    seed: u64,
}

fn tabular_request(input_json: &str, who: &str) -> Result<TabularRequest, String> {
    if input_json.len() > MAX_TUNE_INPUT_BYTES {
        return Err(format!(
            "{who} request is {} bytes, over the {MAX_TUNE_INPUT_BYTES}-byte limit",
            input_json.len()
        ));
    }
    let value = parse_json_document(input_json).map_err(|e| format!("{who} request json: {e}"))?;
    let entries = match &value {
        Json::Obj(entries) => entries,
        _ => return Err(format!("{who} request: expected a JSON object")),
    };
    let csv = match object_field(entries, "csv") {
        Some(Json::Str(s)) if !s.trim().is_empty() => s.as_str(),
        _ => {
            return Err(format!(
                "{who} request: \"csv\" must be the pasted CSV text"
            ))
        }
    };
    if csv.len() > MAX_TUNE_CSV_BYTES {
        return Err(format!(
            "{who} request: csv is {} bytes, over the {MAX_TUNE_CSV_BYTES}-byte limit; \
             paste fewer rows or use the CLI",
            csv.len()
        ));
    }
    let label = match object_field(entries, "label") {
        Some(Json::Str(s)) if !s.trim().is_empty() => s.trim().to_string(),
        _ => {
            return Err(format!(
                "{who} request: \"label\" must name the label column"
            ))
        }
    };
    let regression = match object_field(entries, "task") {
        None | Some(Json::Null) => false,
        Some(Json::Str(name)) if name == "classification" => false,
        Some(Json::Str(name)) if name == "regression" => true,
        Some(_) => {
            return Err(format!(
                "{who} request: \"task\" must be \"classification\" or \"regression\""
            ))
        }
    };
    let hidden = match object_field(entries, "hidden") {
        None | Some(Json::Null) => 32usize,
        Some(Json::Arr(items)) if !items.is_empty() && items.len() <= 4 => match &items[0] {
            Json::Num(n) if n.is_finite() && n.fract() == 0.0 => n.clamp(4.0, 512.0) as usize,
            _ => return Err(format!("{who} request: \"hidden\" must be integers")),
        },
        Some(Json::Num(n)) if n.is_finite() && n.fract() == 0.0 => n.clamp(4.0, 512.0) as usize,
        Some(_) => return Err(format!("{who} request: \"hidden\" must be an integer list")),
    };
    let epochs = train_int_field(entries, "epochs", 60, 1, 2000)?;
    let lr = match object_field(entries, "lr") {
        None | Some(Json::Null) => 0.01f32,
        Some(Json::Num(n)) if n.is_finite() => n.clamp(0.0001, 0.1) as f32,
        Some(_) => return Err(format!("{who} request: \"lr\" must be a number")),
    };
    let seed = match object_field(entries, "seed") {
        None | Some(Json::Null) => 42u64,
        Some(Json::Num(n)) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => *n as u64,
        Some(_) => {
            return Err(format!(
                "{who} request: \"seed\" must be a non-negative integer"
            ))
        }
    };
    let columns = crate::formats::csv_columns(csv).map_err(|e| e.to_string())?;
    if !columns.contains(&label) {
        return Err(format!(
            "{who} request: label column {label:?} is not in the CSV header {columns:?}"
        ));
    }
    let feature_names: Vec<String> = columns.iter().filter(|c| **c != label).cloned().collect();
    if feature_names.is_empty() {
        return Err(format!(
            "{who} request: CSV needs at least one feature column"
        ));
    }
    let feature_refs: Vec<&str> = feature_names.iter().map(|s| s.as_str()).collect();
    let (raw, class_names, output_names) = if regression {
        let dataset =
            crate::formats::regression_from_csv_str(csv, &feature_refs, &[label.as_str()])
                .map_err(|e| e.to_string())?;
        (dataset, Vec::new(), vec![label.clone()])
    } else {
        let (dataset, class_names) =
            crate::formats::classification_from_csv_str_labeled(csv, &feature_refs, &label)
                .map_err(|e| e.to_string())?;
        (dataset, class_names, Vec::new())
    };
    let stats = |rows: &[Vec<f32>]| -> (Vec<f32>, Vec<f32>) {
        let dim = rows.first().map(|r| r.len()).unwrap_or(0);
        let n = rows.len().max(1) as f32;
        let mut mean = vec![0.0f32; dim];
        for row in rows {
            for (i, v) in row.iter().enumerate() {
                mean[i] += v / n;
            }
        }
        let mut var = vec![0.0f32; dim];
        for row in rows {
            for (i, v) in row.iter().enumerate() {
                var[i] += (v - mean[i]) * (v - mean[i]) / n;
            }
        }
        let std: Vec<f32> = var
            .iter()
            .map(|v| {
                let s = v.sqrt();
                if s < 1e-8 {
                    1.0
                } else {
                    s
                }
            })
            .collect();
        (mean, std)
    };
    let (mean, std) = stats(raw.inputs());
    let (target_mean, target_std) = if regression {
        stats(raw.targets())
    } else {
        (Vec::new(), Vec::new())
    };
    let inputs: Vec<Vec<f32>> = raw
        .inputs()
        .iter()
        .map(|row| {
            row.iter()
                .zip(&mean)
                .zip(&std)
                .map(|((x, m), s)| (x - m) / s)
                .collect()
        })
        .collect();
    let standardized = if regression {
        let targets: Vec<Vec<f32>> = raw
            .targets()
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&target_mean)
                    .zip(&target_std)
                    .map(|((y, m), s)| (y - m) / s)
                    .collect()
            })
            .collect();
        crate::data::Dataset::regression(inputs, targets).map_err(|e| e.to_string())?
    } else {
        crate::data::Dataset::classification(inputs, raw.labels().to_vec())
            .map_err(|e| e.to_string())?
    };
    Ok(TabularRequest {
        standardized,
        raw,
        feature_names,
        label,
        class_names,
        output_names,
        mean,
        std,
        target_mean,
        target_std,
        regression,
        hidden,
        epochs,
        lr,
        seed,
    })
}

fn cv_inner(input_json: &str) -> Result<String, String> {
    let value = parse_json_document(input_json).map_err(|e| format!("cv request json: {e}"))?;
    let entries = match &value {
        Json::Obj(entries) => entries,
        _ => return Err("cv request: expected a JSON object".into()),
    };
    let folds = train_int_field(entries, "folds", 5, 2, 20)?;
    let req = tabular_request(input_json, "cv")?;
    let work = req.raw.len() as f64 * req.epochs as f64 * folds as f64;
    if work > MAX_TUNE_WORK {
        return Err(format!(
            "cv request: {} rows x {folds} folds x {} epochs is over the on-device \
             work budget; paste fewer rows, lower epochs, or use the CLI (mm-ai-train cv)",
            req.raw.len(),
            req.epochs
        ));
    }
    let config = crate::cv::CvConfig {
        folds,
        hidden: req.hidden,
        lr: req.lr,
        epochs: req.epochs,
        batch_size: 32,
        seed: req.seed,
        shuffle: true,
    };
    let result =
        crate::cv::cross_validate(&req.standardized, &config).map_err(|e| e.to_string())?;
    // Regression RMSE back to raw target units (single target here).
    let scale = if req.regression && req.target_std.len() == 1 {
        req.target_std[0] as f64
    } else {
        1.0
    };
    let fold_metrics: Vec<String> = result
        .folds
        .iter()
        .map(|fold| {
            let metric = if req.regression {
                fold.rmse.unwrap_or(f64::INFINITY) * scale
            } else {
                fold.accuracy.unwrap_or(0.0) as f64
            };
            if metric.is_finite() {
                format!("{metric:?}")
            } else {
                // JSON has no infinity; a diverged fold is an error,
                // never a fake number.
                "null".to_string()
            }
        })
        .collect();
    if fold_metrics.iter().any(|m| m == "null")
        || !result.primary_mean.is_finite()
        || !result.primary_std.is_finite()
    {
        return Err(
            "cv request: a fold diverged (non-finite metric); lower the learning rate".into(),
        );
    }
    Ok(format!(
        "{{\"ok\":true,\"folds\":{},\"metric\":\"{}\",\"fold_metrics\":[{}],\
         \"mean_metric\":{:?},\"std_metric\":{:?}}}",
        folds,
        result.metric.name(),
        fold_metrics.join(","),
        result.primary_mean * scale,
        result.primary_std * scale
    ))
}

/// K-fold cross-validation on pasted CSV (app Train page CV mode; FFI
/// twin of CLI `cv`). Input: `{"csv":"...","label":"label","folds":5,
/// "seed":42,"task":"classification","hidden":[16],"epochs":60,
/// "lr":0.01}`. Returns `{"ok":true,"folds":n,"metric":"accuracy"|"rmse",
/// "fold_metrics":[...],"mean_metric":f,"std_metric":f}` (regression
/// RMSE in raw target units) or `{"ok":false,"error":"..."}`. Caller
/// frees with [`mmte_free_string`]. Null-safe and panic-safe.
#[no_mangle]
pub extern "C" fn mmte_cv_json(input_json: *const c_char) -> *mut c_char {
    json_ffi_entry(input_json, "mmte_cv_json", cv_inner)
}

/// Largest whole input JSON accepted by the tabular explain /
/// evaluate entry points ([`mmte_explain_json`],
/// [`mmte_explain_ensemble_json`], [`mmte_evaluate_json`]): an
/// ensemble request carries the base64 GGUF bundle, so this
/// matches the ensemble predict ceiling; the `csv` field
/// (256 KB) and a `model_json` field (2 MB, the old
/// whole-request cap) are capped separately, and the decoded
/// bundle at `MAX_ENSEMBLE_MODEL_BYTES`.
const MAX_TABULAR_INPUT_BYTES: usize = 48 * 1024 * 1024;
/// Largest `model_json` text accepted by the explain / evaluate
/// entry points (the pre-ensemble whole-request cap, kept for
/// single models).
const MAX_TABULAR_MODEL_JSON_BYTES: usize = 2 * 1024 * 1024;
/// Eval rows at/above which the reply's `ece_reliable` flag is
/// true. Mirrors the small-sample calibration caveat in
/// [`crate::evaluate`] (below ~100 rows most of the default 10
/// calibration bins hold a handful of examples, so ECE is noisy);
/// a heuristic flag for the UI, not a statistical guarantee.
const ECE_RELIABLE_MIN_ROWS: usize = 100;

/// The model one explain / evaluate request names: a single
/// tabular model (`model_json`) or an ensemble GGUF bundle
/// (`model_gguf_base64`, scored on its averaged predictions).
enum TabularModel {
    Single(crate::checkpoint::ModelFile),
    Ensemble(crate::ensemble::EnsembleModel),
}

impl TabularModel {
    fn classification(&self) -> bool {
        match self {
            TabularModel::Single(model) => model.classification,
            // load_ensemble_gguf_bytes validated the members, so a
            // first member always exists.
            TabularModel::Ensemble(model) => model.classification().unwrap_or(true),
        }
    }
    fn feature_names(&self) -> &[String] {
        match self {
            TabularModel::Single(model) => &model.feature_names,
            TabularModel::Ensemble(model) => &model.members[0].feature_names,
        }
    }
    fn class_names(&self) -> &[String] {
        match self {
            TabularModel::Single(model) => &model.class_names,
            TabularModel::Ensemble(model) => &model.members[0].class_names,
        }
    }
    fn label_name(&self) -> &str {
        match self {
            TabularModel::Single(model) => &model.label_name,
            TabularModel::Ensemble(model) => &model.members[0].label_name,
        }
    }
}

/// Labelled dataset for one explain run: CSV columns picked by the
/// model's feature names, classification labels remapped onto the
/// model's class order (an unknown class is a clear error).
fn explain_dataset(
    model: &TabularModel,
    csv: &str,
    label: &str,
) -> Result<crate::data::Dataset, String> {
    let feature_refs: Vec<&str> = model.feature_names().iter().map(|f| f.as_str()).collect();
    if model.classification() {
        let (raw, csv_classes) =
            crate::formats::classification_from_csv_str_labeled(csv, &feature_refs, label)
                .map_err(|e| e.to_string())?;
        let mut labels = Vec::with_capacity(raw.len());
        for &id in raw.labels() {
            let name = &csv_classes[id];
            let mapped = model
                .class_names()
                .iter()
                .position(|c| c == name)
                .ok_or_else(|| {
                    format!(
                        "explain request: class {name:?} is not a model class ({})",
                        model.class_names().join(", ")
                    )
                })?;
            labels.push(mapped);
        }
        crate::data::Dataset::classification(raw.inputs().to_vec(), labels)
            .map_err(|e| e.to_string())
    } else {
        crate::formats::regression_from_csv_str(csv, &feature_refs, &[label])
            .map_err(|e| e.to_string())
    }
}

/// Parse one tabular explain / evaluate request object, enforcing
/// the shared whole-input cap. `who` is `"explain"` or
/// `"evaluate"` and prefixes every error (`"explain request: …"`),
/// matching the CLI twin named in the size-cap hints.
fn tabular_request_entries(input_json: &str, who: &str) -> Result<Vec<(String, Json)>, String> {
    if input_json.len() > MAX_TABULAR_INPUT_BYTES {
        return Err(format!(
            "{who} request is {} bytes, over the {MAX_TABULAR_INPUT_BYTES}-byte limit; \
             {who} bigger bundles with the CLI (mm-ai-train {who})",
            input_json.len()
        ));
    }
    let value = parse_json_document(input_json).map_err(|e| format!("{who} request json: {e}"))?;
    match value {
        Json::Obj(entries) => Ok(entries),
        _ => Err(format!("{who} request: expected a JSON object")),
    }
}

/// The model one tabular request names. Exactly one model source:
/// `"model_json"` (single tabular model, the original v1.8 explain
/// shape) or `"model_gguf_base64"` (an mmte-ensemble GGUF bundle,
/// scored on its averaged predictions; gguf_base64 / gguf_b64
/// aliases match ensemble predict).
fn parse_tabular_model(entries: &[(String, Json)], who: &str) -> Result<TabularModel, String> {
    let model_json = match object_field(entries, "model_json") {
        Some(Json::Str(text)) if !text.trim().is_empty() => Some(text.clone()),
        Some(Json::Null) | None => None,
        Some(_) => {
            return Err(format!(
                "{who} request: \"model_json\" must be the model JSON text"
            ))
        }
    };
    let mut model_b64: Option<&str> = None;
    for field in ["model_gguf_base64", "gguf_base64", "gguf_b64"] {
        match object_field(entries, field) {
            Some(Json::Str(text)) if !text.trim().is_empty() => {
                model_b64 = Some(text);
                break;
            }
            Some(Json::Null) | None => {}
            Some(_) => {
                return Err(format!(
                    "{who} request: \"{field}\" must be a base64 string"
                ))
            }
        }
    }
    match (model_json, model_b64) {
        (Some(_), Some(_)) => Err(format!(
            "{who} request: pass exactly one of \"model_json\" (single model) \
             or \"model_gguf_base64\" (ensemble GGUF bundle), not both"
        )),
        (Some(text), None) => {
            if text.len() > MAX_TABULAR_MODEL_JSON_BYTES {
                return Err(format!(
                    "{who} request: model_json is {} bytes, over the \
                     {MAX_TABULAR_MODEL_JSON_BYTES}-byte limit",
                    text.len()
                ));
            }
            Ok(TabularModel::Single(
                parse_model_json(&text).map_err(|e| e.to_string())?,
            ))
        }
        (None, Some(b64)) => {
            let bytes = base64_decode(b64, "model", MAX_ENSEMBLE_MODEL_BYTES)?;
            if !crate::ensemble::is_ensemble_gguf(&bytes) {
                // Name what was actually passed, like ensemble predict.
                if crate::gguf::is_gguf(&bytes) {
                    if let Ok(file) = parse_gguf_bytes(&bytes) {
                        if let Some(arch) = architecture(&file) {
                            return Err(format!(
                                "{who} request: expected an mmte-ensemble GGUF bundle, \
                                 got architecture {arch:?}; single MLP models {who} \
                                 with \"model_json\""
                            ));
                        }
                    }
                }
                return Err(format!(
                    "{who} request: model is not an mmte-ensemble GGUF bundle \
                     (train --ensemble / mmte_train_ensemble_json output)"
                ));
            }
            Ok(TabularModel::Ensemble(
                crate::ensemble::load_ensemble_gguf_bytes(&bytes).map_err(|e| e.to_string())?,
            ))
        }
        (None, None) => Err(format!(
            "{who} request: \"model_json\" (single model) or \
             \"model_gguf_base64\" (ensemble GGUF bundle) is required"
        )),
    }
}

/// The request's labelled CSV text, capped like tune/explain
/// (256 KB; bigger data goes through the CLI twin).
fn tabular_csv(entries: &[(String, Json)], who: &str) -> Result<String, String> {
    let csv = match object_field(entries, "csv") {
        Some(Json::Str(text)) if !text.trim().is_empty() => text.clone(),
        _ => {
            return Err(format!(
                "{who} request: \"csv\" must be the pasted CSV text"
            ))
        }
    };
    if csv.len() > MAX_TUNE_CSV_BYTES {
        return Err(format!(
            "{who} request: csv is {} bytes, over the {MAX_TUNE_CSV_BYTES}-byte limit; paste fewer rows or use the CLI (mm-ai-train {who})",
            csv.len()
        ));
    }
    Ok(csv)
}

/// The request's explicit label/target column, or `None` when
/// absent/empty (the caller then falls back to the model's stored
/// label/output names). A non-string label is a clear error, not
/// silently ignored.
fn tabular_label(entries: &[(String, Json)], who: &str) -> Result<Option<String>, String> {
    match object_field(entries, "label") {
        Some(Json::Str(text)) if !text.trim().is_empty() => Ok(Some(text.trim().to_string())),
        Some(Json::Str(_)) | Some(Json::Null) | None => Ok(None),
        Some(_) => Err(format!(
            "{who} request: \"label\" must name the label column"
        )),
    }
}

/// `"kind":…` reply fields naming what was scored, spliced after
/// `"ok":true` so the app checks one shape for every tabular
/// entry point.
fn tabular_kind_fields(model: &TabularModel) -> String {
    match model {
        TabularModel::Single(_) => "\"kind\":\"mlp\",".to_string(),
        TabularModel::Ensemble(model) => format!(
            "\"kind\":\"ensemble\",\"architecture\":\"mmte-ensemble\",\"members\":{},",
            model.len()
        ),
    }
}

fn explain_inner(input_json: &str) -> Result<String, String> {
    let entries = tabular_request_entries(input_json, "explain")?;
    let model = parse_tabular_model(&entries, "explain")?;
    let csv = tabular_csv(&entries, "explain")?;
    let label = match tabular_label(&entries, "explain")? {
        Some(label) => label,
        None if !model.label_name().is_empty() => model.label_name().to_string(),
        None => return Err("explain request: \"label\" must name the label column".into()),
    };
    let repeats = train_int_field(&entries, "repeats", 10, 1, crate::explain::MAX_REPEATS)?;
    let seed = match object_field(&entries, "seed") {
        None | Some(Json::Null) => 42u64,
        Some(Json::Num(n)) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => *n as u64,
        Some(_) => return Err("explain request: \"seed\" must be a non-negative integer".into()),
    };
    let dataset = explain_dataset(&model, &csv, &label)?;
    let config = crate::explain::ExplainConfig::default()
        .with_repeats(repeats)
        .with_seed(seed);
    let result = match &model {
        TabularModel::Single(model) => {
            crate::explain::permutation_importance_model_file(model, &dataset, &config)
                .map_err(|e| e.to_string())?
        }
        TabularModel::Ensemble(model) => {
            // Averaged predictions: mean class probabilities /
            // mean outputs, exactly what Bot ensemble predict runs.
            crate::explain::permutation_importance_ensemble(model, &dataset, &config)
                .map_err(|e| e.to_string())?
        }
    };
    // ExplainResult::to_json has no "ok" field; splice it (plus the
    // model kind / member count) in so the app checks one shape for
    // every tabular entry point.
    let body = result.to_json();
    Ok(format!(
        "{{\"ok\":true,{}{}",
        tabular_kind_fields(&model),
        &body[1..]
    ))
}

fn evaluate_inner(input_json: &str) -> Result<String, String> {
    let entries = tabular_request_entries(input_json, "evaluate")?;
    let model = parse_tabular_model(&entries, "evaluate")?;
    let csv = tabular_csv(&entries, "evaluate")?;
    let label = tabular_label(&entries, "evaluate")?;
    // Clamped like explain's repeats; EvaluateConfig::validate
    // re-checks the range inside the evaluate entry points.
    let calibration_bins = train_int_field(
        &entries,
        "calibration_bins",
        crate::evaluate::DEFAULT_CALIBRATION_BINS,
        2,
        crate::evaluate::MAX_CALIBRATION_BINS,
    )?;
    let mut config =
        crate::evaluate::EvaluateConfig::default().with_calibration_bins(calibration_bins);
    if let Some(label) = label {
        config = config.with_label(label);
    }
    // Optional drift reference (e.g. the training CSV when the
    // eval CSV is held out). Absent/null/empty skips drift; a
    // present non-string or an over-cap reference is a clear
    // error, never silently ignored. Capped like `csv`.
    match object_field(&entries, "reference_csv") {
        None | Some(Json::Null) => {}
        Some(Json::Str(text)) if text.trim().is_empty() => {}
        Some(Json::Str(text)) => {
            if text.len() > MAX_TUNE_CSV_BYTES {
                let bytes = text.len();
                return Err(format!(
                    "evaluate request: reference_csv is {bytes} bytes, over the \
                     {MAX_TUNE_CSV_BYTES}-byte limit; paste fewer rows or use \
                     the CLI (mm-ai-train evaluate)"
                ));
            }
            config = config.with_reference_csv(text.clone());
        }
        Some(_) => {
            return Err("evaluate request: \"reference_csv\" must be the reference CSV text".into())
        }
    }
    // No label in the request: evaluate resolves the model's
    // stored label/output name(s) itself and errors clearly when
    // it carries none. Ensemble members are scored on their
    // averaged predictions (mean probabilities / mean outputs).
    let report = match &model {
        TabularModel::Single(model) => crate::evaluate::evaluate_model_file(model, &csv, &config),
        TabularModel::Ensemble(model) => crate::evaluate::evaluate_ensemble(model, &csv, &config),
    }
    .map_err(|e| e.to_string())?;
    // Small-n ECE reliability flag for the UI (see
    // ECE_RELIABLE_MIN_ROWS); null for regression, where there is
    // no calibration to judge. The report notes carry the same
    // caveat in words.
    let ece_reliable = if report.classification.is_some() {
        if report.rows >= ECE_RELIABLE_MIN_ROWS {
            "true"
        } else {
            "false"
        }
    } else {
        "null"
    };
    // EvaluateReport::to_json has no "ok" field; splice it (plus
    // the model kind / member count and the ECE flag) in, exactly
    // like explain. Undefined metrics inside are already null,
    // never NaN, by evaluate's construction.
    let body = report.to_json();
    Ok(format!(
        "{{\"ok\":true,{} \"ece_reliable\":{},{}",
        tabular_kind_fields(&model),
        ece_reliable,
        &body[1..]
    ))
}

/// Permutation feature importance for a trained tabular model (app
/// Train page "Explain features"; FFI twin of CLI `explain`). Input:
/// `{"model_json":"...","csv":"...","label":"label","repeats":10,
/// "seed":42}` for a single model, or the same with
/// `"model_gguf_base64":"..."` (an `mmte-ensemble` GGUF bundle)
/// instead of `model_json` to explain the ensemble's averaged
/// predictions. Returns `{"ok":true,"kind":"mlp"|"ensemble",
/// "members":n (ensemble only),"metric","baseline","rows",
/// "features":[{name,importance,std,share,...}]}` or
/// `{"ok":false,"error":"..."}`. Caller frees with
/// [`mmte_free_string`]. Null-safe and panic-safe.
#[no_mangle]
pub extern "C" fn mmte_explain_json(input_json: *const c_char) -> *mut c_char {
    json_ffi_entry(input_json, "mmte_explain_json", explain_inner)
}

/// Ensemble twin of [`mmte_explain_json`]: identical request/reply
/// (the ensemble form carries `model_gguf_base64`), present as its
/// own symbol so the app can tell an engine build that explains
/// ensembles from an older one that only explains single models —
/// the Train page then explains honestly instead of failing.
/// Caller frees with [`mmte_free_string`]. Null-safe and
/// panic-safe.
#[no_mangle]
pub extern "C" fn mmte_explain_ensemble_json(input_json: *const c_char) -> *mut c_char {
    json_ffi_entry(input_json, "mmte_explain_ensemble_json", explain_inner)
}

/// Held-out-style metrics for a trained tabular model on labelled
/// CSV (app Train page "Evaluate model"; FFI twin of CLI
/// `evaluate`). Input mirrors explain's request so the app reuses
/// its payload building: `{"model_json":"...","csv":"...",
/// "label":"label"}` for a single model, or the same with
/// `"model_gguf_base64":"..."` (an `mmte-ensemble` GGUF bundle,
/// scored on its averaged predictions) instead of `model_json`.
/// `"label"` may be omitted when the model stores its
/// label/output name(s) (regression with several outputs names
/// them comma-separated); optional `"calibration_bins"` (clamped
/// 2..=50, default 10) sets the calibration bin count. Optional
/// `"reference_csv"` (same feature columns, label column not
/// required; e.g. the training CSV when `csv` is held out) turns
/// on feature drift against that reference — absent/null/empty
/// skips drift, a non-string or over-cap value is an error.
/// Same caps as explain: 48 MB whole request, 2 MB
/// `model_json`, 256 KB `csv` and 256 KB `reference_csv`,
/// decoded bundle at `MAX_ENSEMBLE_MODEL_BYTES`.
///
/// Returns `{"ok":true,"kind":"mlp"|"ensemble","members":n
/// (ensemble only),"ece_reliable":bool|null,` plus the
/// [`crate::evaluate::EvaluateReport::to_json`] body:
/// `"task":"classification"|"regression","model","rows",
/// "label_column","feature_names","classification":{class_names,
/// accuracy,log_loss,brier_score,brier_score_binary,
/// roc_auc_macro_ovr,pr_auc_macro_ovr,calibration:{ece,bins[…]},
/// per_class:[{name,precision,recall,f1,support,predicted}],
/// macro_avg,weighted_avg,confusion_matrix,…}|null,
/// "regression":{outputs:[{name,mae,rmse,r2,…}],mae,rmse,r2}|null,
/// "drift":{reference_rows,eval_rows,bins,max_psi,
/// psi_thresholds,features:[{index,name,reference_mean,
/// reference_std,eval_mean,eval_std,mean_shift,
/// mean_shift_std_units,psi,level}]}|null,"notes":[…]}`.
/// `"drift"` is null unless `"reference_csv"` was passed; its
/// features are sorted by PSI descending and
/// `mean_shift_std_units` is null when the reference column is
/// constant but the eval mean moved. Undefined metrics (AUC without
/// both sides, R² on constant actuals, empty calibration bins)
/// are `null`, never NaN; `ece_reliable` is false below
/// `ECE_RELIABLE_MIN_ROWS` classification rows and null for
/// regression. The metrics describe exactly the CSV passed in —
/// whether that data is held out or the training data itself is
/// the caller's to label honestly. Errors are
/// `{"ok":false,"error":"..."}`. Caller frees with
/// [`mmte_free_string`]. Null-safe and panic-safe.
#[no_mangle]
pub extern "C" fn mmte_evaluate_json(input_json: *const c_char) -> *mut c_char {
    json_ffi_entry(input_json, "mmte_evaluate_json", evaluate_inner)
}

fn train_ensemble_inner(input_json: &str) -> Result<String, String> {
    let value =
        parse_json_document(input_json).map_err(|e| format!("ensemble request json: {e}"))?;
    let entries = match &value {
        Json::Obj(entries) => entries,
        _ => return Err("ensemble request: expected a JSON object".into()),
    };
    let members = train_int_field(entries, "members", 5, 1, crate::ensemble::MAX_MEMBERS)?;
    let req = tabular_request(input_json, "ensemble")?;
    // Twice: a held-out ensemble for an honest val_metric, then the
    // shipped ensemble retrained on all rows (the tune pattern).
    let work = req.raw.len() as f64 * req.epochs as f64 * members as f64 * 2.0;
    if work > MAX_TUNE_WORK {
        return Err(format!(
            "ensemble request: {} rows x {members} members x {} epochs is over the \
             on-device work budget; paste fewer rows, lower epochs/members, or use \
             the CLI (mm-ai-train train --ensemble)",
            req.raw.len(),
            req.epochs
        ));
    }
    let config = crate::ensemble::EnsembleConfig {
        members,
        hidden: req.hidden,
        lr: req.lr,
        epochs: req.epochs,
        batch_size: 32,
        seed: req.seed,
        bootstrap: true,
        activation: crate::nn::Activation::Relu,
    };
    let template = crate::ensemble::EnsembleTemplate {
        feature_names: req.feature_names.clone(),
        label_name: req.label.clone(),
        class_names: req.class_names.clone(),
        output_names: req.output_names.clone(),
        mean: req.mean.clone(),
        std: req.std.clone(),
        target_mean: req.target_mean.clone(),
        target_std: req.target_std.clone(),
    };
    // Held-out split (seeded shuffle, 20%) for val_metric.
    let n = req.standardized.len();
    let val_metric = if n >= 10 {
        let mut order: Vec<usize> = (0..n).collect();
        let mut rng = Rng::new(req.seed ^ 0x5eed);
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        let val_n = ((n as f32 * 0.2) as usize).max(1);
        let (val_idx, train_idx) = order.split_at(val_n);
        let pick = |idx: &[usize]| -> Result<crate::data::Dataset, String> {
            let inputs: Vec<Vec<f32>> = idx
                .iter()
                .map(|&i| req.standardized.inputs()[i].clone())
                .collect();
            if req.regression {
                let targets: Vec<Vec<f32>> = idx
                    .iter()
                    .map(|&i| req.standardized.targets()[i].clone())
                    .collect();
                crate::data::Dataset::regression(inputs, targets).map_err(|e| e.to_string())
            } else {
                let labels: Vec<usize> =
                    idx.iter().map(|&i| req.standardized.labels()[i]).collect();
                crate::data::Dataset::classification(inputs, labels).map_err(|e| e.to_string())
            }
        };
        let holdout = crate::ensemble::train_ensemble(&pick(train_idx)?, &config, &template)
            .map_err(|e| e.to_string())?;
        // Score on raw held-out rows (members standardize themselves).
        if req.regression {
            let rows: Vec<Vec<f32>> = val_idx
                .iter()
                .map(|&i| req.raw.inputs()[i].clone())
                .collect();
            let preds = holdout.predict_batch(&rows).map_err(|e| e.to_string())?;
            let mut mse = 0f64;
            let mut count = 0usize;
            for (row_preds, &i) in preds.iter().zip(val_idx) {
                for (p, t) in row_preds.iter().zip(&req.raw.targets()[i]) {
                    mse += ((*p - *t) as f64).powi(2);
                    count += 1;
                }
            }
            (mse / count.max(1) as f64).sqrt()
        } else {
            let mut correct = 0usize;
            for &i in val_idx {
                if holdout
                    .predict_class(&req.raw.inputs()[i])
                    .map_err(|e| e.to_string())?
                    == req.raw.labels()[i]
                {
                    correct += 1;
                }
            }
            correct as f64 / val_idx.len() as f64
        }
    } else {
        // Too few rows to hold out: report train metric honestly via
        // the shipped ensemble below (filled in after training).
        f64::NAN
    };
    let ensemble = crate::ensemble::train_ensemble(&req.standardized, &config, &template)
        .map_err(|e| e.to_string())?;
    let val_metric = if val_metric.is_nan() {
        if req.regression {
            let preds = ensemble
                .predict_batch(req.raw.inputs())
                .map_err(|e| e.to_string())?;
            let mut mse = 0f64;
            let mut count = 0usize;
            for (row_preds, target) in preds.iter().zip(req.raw.targets()) {
                for (p, t) in row_preds.iter().zip(target) {
                    mse += ((*p - *t) as f64).powi(2);
                    count += 1;
                }
            }
            (mse / count.max(1) as f64).sqrt()
        } else {
            let mut correct = 0usize;
            for (row, &label_id) in req.raw.inputs().iter().zip(req.raw.labels()) {
                if ensemble.predict_class(row).map_err(|e| e.to_string())? == label_id {
                    correct += 1;
                }
            }
            correct as f64 / req.raw.len() as f64
        }
    } else {
        val_metric
    };
    if !val_metric.is_finite() {
        return Err(
            "ensemble request: training diverged (non-finite metric); lower the learning rate"
                .into(),
        );
    }
    let gguf = crate::ensemble::ensemble_gguf_bytes(&ensemble).map_err(|e| e.to_string())?;
    // Round-trip verify before it crosses the boundary.
    crate::ensemble::load_ensemble_gguf_bytes(&gguf).map_err(|e| e.to_string())?;
    // No model_json: a single-model JSON cannot represent the averaged
    // ensemble, and sending one member would make Bot predictions
    // silently differ from the GGUF bundle. The app Bot predicts the
    // bundle itself via mmte_predict_ensemble_base64_json (passing
    // model_gguf_base64 straight through) or
    // mmte_predict_ensemble_json on the saved bytes.
    Ok(format!(
        "{{\"ok\":true,\"kind\":\"ensemble\",\"architecture\":\"mmte-ensemble\",\
         \"members\":{},\"metric\":\"{}\",\"val_metric\":{:?},\
         \"model_gguf_base64\":\"{}\"}}",
        members,
        if req.regression { "rmse" } else { "accuracy" },
        val_metric,
        base64_encode(&gguf)
    ))
}

/// Train an ensemble on pasted CSV (app Train page ensemble mode; FFI
/// twin of CLI `train --ensemble`). Input: `{"csv":"...","label":"label",
/// "members":5,"seed":42,"task":"classification","hidden":[16],
/// "epochs":60,"lr":0.01}`. Members are bootstrap-bagged MLPs whose
/// predictions average. Returns `{"ok":true,"members":n,
/// "metric":"accuracy"|"rmse","val_metric":f,
/// "model_gguf_base64":"..."}` — one mmte-ensemble GGUF bundle;
/// `val_metric` is a held-out (20%) ensemble score when there are at
/// least 10 rows, else the train score. No `model_json` (see code).
/// Caller frees with [`mmte_free_string`]. Null-safe and panic-safe.
#[no_mangle]
pub extern "C" fn mmte_train_ensemble_json(input_json: *const c_char) -> *mut c_char {
    json_ffi_entry(input_json, "mmte_train_ensemble_json", train_ensemble_inner)
}

// ------------------------------------------------------- ensemble predict

/// Largest whole input JSON accepted by
/// [`mmte_predict_ensemble_base64_json`]: the base64 bundle dominates
/// (same ceiling as the audio/forecast predict requests).
const MAX_ENSEMBLE_PREDICT_INPUT_BYTES: usize = 48 * 1024 * 1024;
/// Largest decoded ensemble bundle accepted by the base64 entry
/// point (what fits under the input ceiling above). Bigger bundles
/// predict through [`mmte_predict_ensemble_json`] on raw bytes, the
/// CLI, or `serve` — never silently truncated.
const MAX_ENSEMBLE_MODEL_BYTES: usize = 36 * 1024 * 1024;
/// Most feature values accepted by the ensemble predict entry
/// points (the bundle's own input width is the real check; this
/// only bounds parsing work).
const MAX_ENSEMBLE_FEATURES: usize = 100_000;
/// Largest `features_json` string accepted by
/// [`mmte_predict_ensemble_json`].
const MAX_ENSEMBLE_FEATURES_JSON_BYTES: usize = 4 * 1024 * 1024;

fn predict_ensemble_inner(bytes: &[u8], features: &[f32]) -> Result<String, String> {
    if features.len() > MAX_ENSEMBLE_FEATURES {
        return Err(format!(
            "ensemble predict: {} features, over the {MAX_ENSEMBLE_FEATURES}-feature limit",
            features.len()
        ));
    }
    if !crate::ensemble::is_ensemble_gguf(bytes) {
        // Name what was actually passed, so the app can route a
        // single MLP to mmte_predict_json instead of guessing.
        if crate::gguf::is_gguf(bytes) {
            if let Ok(file) = parse_gguf_bytes(bytes) {
                if let Some(arch) = architecture(&file) {
                    return Err(format!(
                        "ensemble predict: expected an mmte-ensemble GGUF bundle, \
                         got architecture {arch:?}; single MLP models predict with \
                         mmte_predict_json, text models chat with mmte_chat_json"
                    ));
                }
            }
        }
        return Err(
            "ensemble predict: model is not an mmte-ensemble GGUF bundle \
             (train --ensemble / mmte_train_ensemble_json output)"
                .into(),
        );
    }
    let ensemble = crate::ensemble::load_ensemble_gguf_bytes(bytes).map_err(|e| e.to_string())?;
    let prepared = ensemble.prepare().map_err(|e| e.to_string())?;
    // Averaged prediction: mean class probabilities (classification)
    // / mean un-standardized outputs (regression), each member
    // applying its own standardization. Width/finiteness errors
    // name the expected features.
    let outputs = prepared.predict(features).map_err(|e| e.to_string())?;
    if outputs.iter().any(|v| !v.is_finite()) {
        return Err("prediction produced a non-finite value".into());
    }
    let members = prepared.len();
    if prepared.classification() {
        let mut best = 0usize;
        for (i, &prob) in outputs.iter().enumerate().skip(1) {
            if prob > outputs[best] {
                best = i;
            }
        }
        let classes: Vec<String> = prepared
            .class_names()
            .iter()
            .map(|c| json_escape(c))
            .collect();
        let probs: Vec<String> = outputs.iter().map(|p| format!("{p:?}")).collect();
        // No "logits": averaged probabilities have no single logit
        // vector, and inventing one would misrepresent the ensemble.
        Ok(format!(
            "{{\"ok\":true,\"kind\":\"ensemble\",\"architecture\":\"mmte-ensemble\",\
             \"members\":{members},\"task\":\"classification\",\"classes\":[{}],\
             \"probabilities\":[{}],\"predicted\":{},\"predicted_index\":{best}}}",
            classes.join(","),
            probs.join(","),
            json_escape(&prepared.class_names()[best]),
        ))
    } else {
        let names: Vec<String> = prepared
            .output_names()
            .iter()
            .map(|n| json_escape(n))
            .collect();
        let values: Vec<String> = outputs.iter().map(|v| format!("{v:?}")).collect();
        Ok(format!(
            "{{\"ok\":true,\"kind\":\"ensemble\",\"architecture\":\"mmte-ensemble\",\
             \"members\":{members},\"task\":\"regression\",\"output_names\":[{}],\
             \"outputs\":[{}]}}",
            names.join(","),
            values.join(","),
        ))
    }
}

fn predict_ensemble_base64_inner(input_json: &str) -> Result<String, String> {
    if input_json.len() > MAX_ENSEMBLE_PREDICT_INPUT_BYTES {
        return Err(format!(
            "ensemble predict request is {} bytes, over the \
             {MAX_ENSEMBLE_PREDICT_INPUT_BYTES}-byte limit; predict bigger bundles \
             with mmte_predict_ensemble_json on raw bytes, or use the CLI / serve",
            input_json.len()
        ));
    }
    let value = parse_json_document(input_json)
        .map_err(|e| format!("ensemble predict request json: {e}"))?;
    let entries = match &value {
        Json::Obj(entries) => entries,
        _ => return Err("ensemble predict request: expected a JSON object".into()),
    };
    // Primary name matches mmte_train_ensemble_json's reply field, so
    // the app can pass it straight through; gguf_base64 / gguf_b64
    // match the audio/forecast predict convention.
    let mut model_b64: Option<&str> = None;
    for field in ["model_gguf_base64", "gguf_base64", "gguf_b64"] {
        match object_field(entries, field) {
            Some(Json::Str(text)) => {
                model_b64 = Some(text);
                break;
            }
            Some(_) => {
                return Err(format!(
                    "ensemble predict request: \"{field}\" must be a base64 string"
                ))
            }
            None => {}
        }
    }
    let model_b64 = model_b64.ok_or(
        "ensemble predict request: \"model_gguf_base64\" is required \
         (the mmte-ensemble GGUF bundle, base64)",
    )?;
    let features = match object_field(entries, "features") {
        Some(Json::Arr(items)) => {
            if items.len() > MAX_ENSEMBLE_FEATURES {
                return Err(format!(
                    "ensemble predict request: {} features, over the \
                     {MAX_ENSEMBLE_FEATURES}-feature limit",
                    items.len()
                ));
            }
            let mut features = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Json::Num(n) if n.is_finite() => features.push(*n as f32),
                    _ => {
                        return Err("ensemble predict request: \"features\" must be an array \
                             of finite numbers"
                            .into())
                    }
                }
            }
            features
        }
        Some(_) => {
            return Err("ensemble predict request: \"features\" must be an array of numbers".into())
        }
        None => return Err("ensemble predict request: \"features\" is required".into()),
    };
    let bytes = base64_decode(model_b64, "model", MAX_ENSEMBLE_MODEL_BYTES)?;
    predict_ensemble_inner(&bytes, &features)
}

/// Predict one feature row with an ensemble GGUF bundle held in
/// memory — the app Bot page's ensemble prediction (the bundle
/// [`mmte_train_ensemble_json`] returns / `train --ensemble` writes).
///
/// - `model_bytes` / `model_len`: the whole `mmte-ensemble` `.gguf`
///   file's bytes, borrowed for the call duration (same convention
///   as [`mmte_chat_json`] / [`mmte_model_info_json`], which also
///   describes the bundle: kind/features/classes/members).
/// - `features_json`: `[1.0, 2.0]` or `{"features": [1.0, 2.0]}` —
///   raw feature values in bundle feature order.
///
/// Returns a caller-owned JSON string (free with
/// [`mmte_free_string`]): classification `{"ok":true,
/// "kind":"ensemble","architecture":"mmte-ensemble","members":n,
/// "task":"classification","classes":[...],"probabilities":[...],
/// "predicted":"...","predicted_index":i}` (mean member
/// probabilities; no `logits` — an average has none), regression
/// `{...,"task":"regression","output_names":[...],"outputs":[...]}`
/// (mean member outputs), or `{"error":"..."}` on any bad input:
/// null/empty/oversized buffers, non-ensemble or invalid bundle,
/// wrong feature count, non-finite features. The bundle is
/// re-parsed on every call (stateless FFI, app owns the bytes).
/// Never returns null for bad input; null only if allocating the
/// result string itself fails.
#[no_mangle]
pub extern "C" fn mmte_predict_ensemble_json(
    model_bytes: *const u8,
    model_len: usize,
    features_json: *const c_char,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if features_json.is_null() {
            return error_json("mmte_predict_ensemble_json: features_json is null");
        }
        // SAFETY: as in mmte_predict_json, non-null pointers must be
        // valid for the call duration (documented contract).
        let bytes = match unsafe {
            borrow_model_bytes(model_bytes, model_len, "mmte_predict_ensemble_json")
        } {
            Ok(bytes) => bytes,
            Err(message) => return error_json(&message),
        };
        let features_text = match unsafe { CStr::from_ptr(features_json) }.to_str() {
            Ok(text) => text,
            Err(_) => {
                return error_json("mmte_predict_ensemble_json: features_json is not valid UTF-8")
            }
        };
        if features_text.len() > MAX_ENSEMBLE_FEATURES_JSON_BYTES {
            return error_json(&format!(
                "mmte_predict_ensemble_json: features_json is {} bytes, over the \
                 {MAX_ENSEMBLE_FEATURES_JSON_BYTES}-byte limit",
                features_text.len()
            ));
        }
        let features = match parse_features(features_text) {
            Ok(features) => features,
            Err(message) => return error_json(&message),
        };
        match predict_ensemble_inner(bytes, &features) {
            Ok(json) => {
                clear_last_error();
                json
            }
            Err(message) => error_json(&message),
        }
    }));
    let json = match result {
        Ok(json) => json,
        Err(_) => error_json("mmte_predict_ensemble_json: internal panic caught"),
    };
    into_c_string(json)
}

/// Predict one feature row with an ensemble bundle passed
/// base64-encoded inside a single JSON argument — the twin of
/// [`mmte_predict_ensemble_json`] for callers holding the
/// `model_gguf_base64` string [`mmte_train_ensemble_json`] returns
/// (pass it straight through, no decode/re-encode in the app).
///
/// Input: `{"model_gguf_base64":"...","features":[1.0,2.0]}`
/// (`gguf_base64` / `gguf_b64` accepted as aliases). Success reply
/// is identical to [`mmte_predict_ensemble_json`]; errors are
/// `{"ok":false,"error":"..."}` (the single-JSON-argument
/// convention). Input over 48 MiB / decoded bundle over 36 MiB is a
/// clear error pointing at the raw-bytes entry point. Caller frees
/// with [`mmte_free_string`]. Null-safe and panic-safe.
#[no_mangle]
pub extern "C" fn mmte_predict_ensemble_base64_json(input_json: *const c_char) -> *mut c_char {
    json_ffi_entry(
        input_json,
        "mmte_predict_ensemble_base64_json",
        predict_ensemble_base64_inner,
    )
}

/// Shared null/panic-safe entry for single-JSON-argument functions.
fn json_ffi_entry(
    input_json: *const c_char,
    caller: &str,
    inner: fn(&str) -> Result<String, String>,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if input_json.is_null() {
            return train_error_json(&format!("{caller}: input_json is null"));
        }
        // SAFETY: non-null pointer must be valid UTF-8 C string for
        // the call duration (documented contract).
        let text = match unsafe { CStr::from_ptr(input_json) }.to_str() {
            Ok(text) => text,
            Err(_) => return train_error_json(&format!("{caller}: input_json is not valid UTF-8")),
        };
        match inner(text) {
            Ok(json) => {
                clear_last_error();
                json
            }
            Err(message) => train_error_json(&message),
        }
    }));
    let json = match result {
        Ok(json) => json,
        Err(_) => train_error_json(&format!("{caller}: internal panic caught")),
    };
    into_c_string(json)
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

    /// A tiny text model really trained on Q&A documents and exported
    /// as GGUF bytes (the file `train-text --out qa.gguf` writes),
    /// trained once per test process and shared by the chat tests.
    fn tiny_text_gguf() -> &'static [u8] {
        use std::sync::OnceLock;
        static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
        BYTES.get_or_init(|| {
            use crate::checkpoint::TextModelFile;
            use crate::formats::format_qa;
            use crate::gpt::{Gpt, GptConfig};
            use crate::rng::Rng;
            use crate::tokenizer::{Tokenizer, EOS_ID};

            let docs = vec![
                format_qa("What is the capital of Myanmar?", "Naypyidaw."),
                format_qa("What is the biggest city?", "Yangon."),
                format_qa("မင်္ဂလာပါ", "မင်္ဂလာပါ။ နေကောင်းပါသလား?"),
                format_qa("Hello", "Hello! How are you?"),
            ];
            let corpus = docs.join("\n").repeat(3);
            let tok = Tokenizer::train(&corpus, 384).unwrap();
            let sequences: Vec<Vec<usize>> = docs
                .iter()
                .cycle()
                .take(8)
                .map(|doc| {
                    let mut seq = tok.encode(doc);
                    seq.push(EOS_ID);
                    seq
                })
                .collect();
            let config = GptConfig {
                vocab_size: tok.vocab_size(),
                context: 40,
                d_model: 32,
                n_layer: 2,
                n_head: 4,
            };
            let mut model = Gpt::new(config, &mut Rng::new(42)).unwrap();
            let final_loss = model
                .train_on_sequences(&sequences, 60, 0.005, 42, |_, _| {})
                .unwrap();
            let file = TextModelFile {
                config,
                merges: tok.merges().to_vec(),
                final_loss,
                train_tokens: sequences.iter().map(|s| s.len()).sum(),
                params: model.params().to_vec(),
            };
            let path = std::env::temp_dir().join(format!(
                "mm-ai-train-engine-ffi-test-{}-qa.gguf",
                std::process::id()
            ));
            crate::gguf::save_text_gguf(&path, &file).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            assert_eq!(&bytes[0..4], b"GGUF");
            bytes
        })
    }

    fn call_chat(bytes: &[u8], question: &str) -> String {
        let question_c = CString::new(question).unwrap();
        let ptr = mmte_chat_json(bytes.as_ptr(), bytes.len(), question_c.as_ptr());
        assert!(!ptr.is_null());
        // SAFETY: ptr is a fresh mmte_chat_json result.
        let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
        mmte_free_string(ptr);
        text
    }

    fn call_info(bytes: &[u8]) -> String {
        let ptr = mmte_model_info_json(bytes.as_ptr(), bytes.len());
        assert!(!ptr.is_null());
        // SAFETY: ptr is a fresh mmte_model_info_json result.
        let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
        mmte_free_string(ptr);
        text
    }

    fn json_str_field(json: &str, field: &str) -> Option<String> {
        let value = parse_json_document(json).unwrap();
        match &value {
            Json::Obj(entries) => match object_field(entries, field) {
                Some(Json::Str(s)) => Some(s.clone()),
                _ => None,
            },
            _ => None,
        }
    }

    #[test]
    fn chat_answers_from_trained_text_gguf() {
        let bytes = tiny_text_gguf();
        let json = call_chat(bytes, "What is the capital of Myanmar?");
        let answer = json_str_field(&json, "answer")
            .unwrap_or_else(|| panic!("expected answer field: {json}"));
        assert!(answer.contains("Naypyidaw"), "answer: {answer:?}");
        assert_eq!(last_error(), "", "success clears the last error");
        // Deterministic: same model + question, same answer.
        assert_eq!(call_chat(bytes, "What is the capital of Myanmar?"), json);
        // Myanmar question round-trips through the C string + JSON.
        let json = call_chat(bytes, "မင်္ဂလာပါ");
        assert!(json_str_field(&json, "answer").is_some(), "{json}");
    }

    #[test]
    fn model_info_reports_kind_name_and_is_text() {
        let json = call_info(tiny_text_gguf());
        assert_eq!(
            json_str_field(&json, "kind").as_deref(),
            Some("text"),
            "{json}"
        );
        assert_eq!(
            json_str_field(&json, "architecture").as_deref(),
            Some("mmte-gpt"),
            "{json}"
        );
        assert!(json_str_field(&json, "name").is_some(), "{json}");
        assert!(json.contains("\"is_text\":true"), "{json}");
        assert_eq!(last_error(), "", "success clears the last error");

        // An MLP GGUF (exported through this same FFI) reports mlp.
        let mlp_bytes = export_gguf(MODEL);
        let json = call_info(&mlp_bytes);
        assert_eq!(
            json_str_field(&json, "kind").as_deref(),
            Some("mlp"),
            "{json}"
        );
        assert_eq!(
            json_str_field(&json, "architecture").as_deref(),
            Some("mmte-mlp"),
            "{json}"
        );
        assert!(json.contains("\"is_text\":false"), "{json}");
    }

    #[test]
    fn chat_and_info_bad_input_returns_error_json_not_crash() {
        let text_bytes = tiny_text_gguf();
        let mlp_bytes = export_gguf(MODEL);
        // Chat with a non-text model: clear kind error, no answer.
        let json = call_chat(&mlp_bytes, "Hello?");
        let error = json_str_field(&json, "error").unwrap_or_else(|| panic!("{json}"));
        assert!(error.contains("mlp") && error.contains("text"), "{error}");
        assert!(!last_error().is_empty());
        // Empty / whitespace question.
        for question in ["", "   "] {
            let json = call_chat(text_bytes, question);
            assert!(json.contains("\"error\""), "{json}");
        }
        // Garbage and truncated GGUF, for both entry points.
        for bytes in [&b"not a gguf file"[..], &text_bytes[..64]] {
            assert!(call_chat(bytes, "Hello?").contains("\"error\""));
            assert!(call_info(bytes).contains("\"error\""));
            assert!(!last_error().is_empty());
        }
        // A foreign-architecture GGUF is rejected, not misloaded.
        let foreign = write_gguf_bytes(
            &[(
                "general.architecture".into(),
                MetaValue::Str("llama".into()),
            )],
            &[],
        )
        .unwrap();
        let json = call_info(&foreign);
        let error = json_str_field(&json, "error").unwrap_or_else(|| panic!("{json}"));
        assert!(error.contains("llama"), "{error}");
        assert!(call_chat(&foreign, "Hello?").contains("\"error\""));

        // Null / empty buffers and null question are safe.
        let question_c = CString::new("Hello?").unwrap();
        for ptr in [
            mmte_chat_json(std::ptr::null(), 0, question_c.as_ptr()),
            mmte_chat_json(text_bytes.as_ptr(), 0, question_c.as_ptr()),
            mmte_chat_json(text_bytes.as_ptr(), text_bytes.len(), std::ptr::null()),
            mmte_model_info_json(std::ptr::null(), 0),
            mmte_model_info_json(text_bytes.as_ptr(), 0),
        ] {
            assert!(!ptr.is_null());
            // SAFETY: ptr is a fresh FFI result.
            let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
            assert!(text.contains("\"error\""), "{text}");
            mmte_free_string(ptr);
        }
        // Invalid UTF-8 question.
        let bad_utf8: [c_char; 2] = [-1, 0];
        let ptr = mmte_chat_json(text_bytes.as_ptr(), text_bytes.len(), bad_utf8.as_ptr());
        assert!(!ptr.is_null());
        let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
        assert!(text.contains("UTF-8"), "{text}");
        mmte_free_string(ptr);
    }
}
