//! WebAssembly browser-demo exports (`wasm32-unknown-unknown` only).
//!
//! Hand-written JS glue, no wasm-bindgen, no external crates — the same
//! std-only rule as the rest of the engine. Everything here is a thin
//! shell over the real modules: CSV training goes through
//! [`crate::formats`] + [`crate::nn::Mlp`] + [`crate::train`], and the
//! text demo trains the real [`crate::gpt::Gpt`] decoder Transformer on
//! a byte-level BPE [`crate::tokenizer::Tokenizer`] trained on the
//! pasted text, and the forecast demo trains the real
//! [`crate::forecast::ForecastModel`] on pasted values. Nothing is
//! faked or re-implemented for the browser.
//!
//! # Memory protocol (the whole contract with JS)
//!
//! 1. JS calls [`mmte_wasm_alloc`]`(len)` to get a writable buffer,
//!    copies the UTF-8 input bytes into wasm memory, then calls one of
//!    the `mmte_wasm_*` operations with `(ptr, len, …params)`.
//! 2. Every operation writes a UTF-8 JSON document into a single
//!    static output buffer and returns `0` on success, `1` on error.
//!    Either way the JSON is in the output buffer: success documents
//!    have `"ok": true`, error documents are
//!    `{"ok": false, "error": "…"}` with a human-readable message.
//! 3. JS reads the result via [`mmte_wasm_output_ptr`] /
//!    [`mmte_wasm_output_len`] and must copy the bytes out **before**
//!    the next operation call (the buffer is reused). JS then releases
//!    its input buffer with [`mmte_wasm_free`]`(ptr, len)` using the
//!    same `len` it allocated.
//!
//! The trained GPT + tokenizer are kept in module state between
//! [`mmte_wasm_train_gpt`] and [`mmte_wasm_generate`] calls, so the
//! page can train once and generate many times. Training again
//! replaces the previous model. There is no persistence: reloading
//! the page discards the model (the demo says so).
//!
//! # Browser-safety caps
//!
//! Inputs are size-capped and hyper-parameters clamped, with a clear
//! error (never silent truncation) when a cap is exceeded, so a paste
//! cannot wedge the tab for minutes. Training is synchronous on the
//! calling thread — the page warns that the tab will pause while a
//! run finishes. Panics trap the wasm instance (no unwinding on
//! `wasm32-unknown-unknown`), so this module validates everything and
//! relies on the engine's `Result`-returning APIs instead of
//! `catch_unwind`.

use std::cell::RefCell;

use crate::data::{DataLoader, Dataset};
use crate::formats::{classification_from_csv_str_labeled, csv_columns, regression_from_csv_str};
use crate::gpt::{Gpt, GptConfig};
use crate::nn::{Activation, Mlp};
use crate::optim::AdamW;
use crate::rng::Rng;
use crate::tokenizer::{Tokenizer, EOS_ID};
use crate::train::{train_epoch_classification, train_epoch_regression};

/// Largest accepted CSV input (bytes of UTF-8).
const MAX_CSV_BYTES: usize = 256 * 1024;
/// Largest accepted training-text input (bytes of UTF-8).
const MAX_TEXT_BYTES: usize = 64 * 1024;
/// Largest accepted generation prompt (bytes of UTF-8).
const MAX_PROMPT_BYTES: usize = 4 * 1024;
/// CSV row cap (header excluded).
const MAX_CSV_ROWS: usize = 5_000;
/// CSV feature-column cap (last column is the label/target).
const MAX_FEATURES: usize = 32;
/// Classification class cap.
const MAX_CLASSES: usize = 64;
/// CSV work budget: rows × epochs. Keeps a run to seconds, not minutes.
const MAX_CSV_SAMPLE_EPOCHS: u64 = 600_000;
/// GPT work budget: training tokens × epochs.
const MAX_GPT_TOKEN_EPOCHS: u64 = 25_000;
/// Predictions returned per CSV run (first rows of the paste).
const MAX_PREDICTIONS: usize = 50;
/// Loss-history points returned (evenly sampled, final epoch included).
const MAX_LOSS_POINTS: usize = 100;

/// Tiny-GPT shape for the browser. Deliberately smaller than the
/// FFI text trainer's phone defaults (d_model 64, context 64): the
/// tape autodiff is allocation-bound and wasm runs it several times
/// slower than native, so d_model 32 / context 32 keeps a demo run
/// in the seconds range instead of minutes (measured, see
/// web/README.md). Still the real decoder Transformer, just tiny.
const GPT_D_MODEL: usize = 32;
const GPT_N_LAYER: usize = 2;
const GPT_N_HEAD: usize = 4;
const GPT_CONTEXT: usize = 32;
/// BPE merges learned from the pasted text (vocab = 257 + merges).
const GPT_MERGES: usize = 64;

thread_local! {
    /// The single reused JSON output buffer (see protocol above).
    static OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    /// The GPT trained by `mmte_wasm_train_gpt`, kept for generation.
    static GPT_STATE: RefCell<Option<GptState>> = const { RefCell::new(None) };
}

struct GptState {
    tokenizer: Tokenizer,
    model: Gpt,
    train_tokens: usize,
    final_loss: f64,
}

// ---------------------------------------------------------------------
// Buffer management + output accessors
// ---------------------------------------------------------------------

/// Allocate `len` writable bytes in wasm memory for an input.
/// Returns null only if `len` is 0. Pair with [`mmte_wasm_free`].
///
/// # Safety
/// The returned pointer is owned by the caller until freed exactly
/// once with the same `len`.
#[no_mangle]
pub extern "C" fn mmte_wasm_alloc(len: u32) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    let mut buf = Vec::<u8>::with_capacity(len as usize);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// Release a buffer from [`mmte_wasm_alloc`]. Null is a no-op.
///
/// # Safety
/// `ptr`/`len` must be exactly a live allocation from
/// [`mmte_wasm_alloc`] that has not been freed yet.
#[no_mangle]
pub unsafe extern "C" fn mmte_wasm_free(ptr: *mut u8, len: u32) {
    if ptr.is_null() || len == 0 {
        return;
    }
    // SAFETY: per the contract above this reconstructs the exact Vec
    // that mmte_wasm_alloc leaked (capacity == len, length 0).
    drop(unsafe { Vec::from_raw_parts(ptr, 0, len as usize) });
}

/// Pointer to the current JSON output buffer. Valid until the next
/// operation call; copy the bytes out before calling again.
#[no_mangle]
pub extern "C" fn mmte_wasm_output_ptr() -> *const u8 {
    OUTPUT.with(|out| out.borrow().as_ptr())
}

/// Length in bytes of the current JSON output.
#[no_mangle]
pub extern "C" fn mmte_wasm_output_len() -> u32 {
    OUTPUT.with(|out| out.borrow().len() as u32)
}

fn set_output(json: String) -> i32 {
    let ok = !json.starts_with("{\"ok\":false");
    OUTPUT.with(|out| *out.borrow_mut() = json.into_bytes());
    if ok {
        0
    } else {
        1
    }
}

fn error_output(message: impl std::fmt::Display) -> i32 {
    set_output(format!(
        "{{\"ok\":false,\"error\":{}}}",
        json_str(&message.to_string())
    ))
}

/// Read a caller input buffer as UTF-8 text with a byte cap.
///
/// # Safety
/// `ptr` must be readable for `len` bytes (or null when `len` is 0).
unsafe fn read_input(ptr: *const u8, len: u32, cap: usize, what: &str) -> Result<String, String> {
    let len = len as usize;
    if len > cap {
        return Err(format!(
            "{what} is {len} bytes, over the browser-demo limit of {cap} bytes; \
             paste a smaller input (nothing was truncated or trained)"
        ));
    }
    if len == 0 {
        return Err(format!("{what} is empty"));
    }
    if ptr.is_null() {
        return Err(format!("{what}: null input pointer"));
    }
    // SAFETY: caller contract guarantees ptr is readable for len bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    String::from_utf8(bytes.to_vec()).map_err(|_| format!("{what} is not valid UTF-8 text"))
}

// ---------------------------------------------------------------------
// JSON helpers (own writer, same spirit as the rest of the crate)
// ---------------------------------------------------------------------

/// JSON string literal (with quotes) for arbitrary text.
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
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

/// JSON number, or `null` for non-finite values (JSON has no NaN/Inf).
fn json_num(v: f64) -> String {
    if !v.is_finite() {
        return "null".to_string();
    }
    let mut s = format!("{v:.6}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" {
        s = "0".to_string();
    }
    s
}

/// `[[epoch, loss], …]` sampled to at most [`MAX_LOSS_POINTS`] points.
fn loss_history_json(history: &[(usize, f64)]) -> String {
    let stride = history.len().div_ceil(MAX_LOSS_POINTS).max(1);
    let mut parts: Vec<String> = history
        .iter()
        .step_by(stride)
        .map(|(epoch, loss)| format!("[{epoch},{}]", json_num(*loss)))
        .collect();
    if let Some((epoch, loss)) = history.last() {
        let last = format!("[{epoch},{}]", json_num(*loss));
        if parts.last() != Some(&last) {
            parts.push(last);
        }
    }
    format!("[{}]", parts.join(","))
}

fn clamp_f32(v: f32, lo: f32, hi: f32, default: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v.clamp(lo, hi)
    } else {
        default
    }
}

// ---------------------------------------------------------------------
// Engine info
// ---------------------------------------------------------------------

/// Engine version + the caps this build enforces, as JSON.
/// Lets the page display real limits instead of hard-coding copies.
#[no_mangle]
pub extern "C" fn mmte_wasm_version() -> i32 {
    set_output(format!(
        "{{\"ok\":true,\"engine\":\"Mm AI Train Engine\",\"version\":{},\
         \"caps\":{{\"csv_bytes\":{MAX_CSV_BYTES},\"csv_rows\":{MAX_CSV_ROWS},\
         \"features\":{MAX_FEATURES},\"classes\":{MAX_CLASSES},\
         \"text_bytes\":{MAX_TEXT_BYTES},\"prompt_bytes\":{MAX_PROMPT_BYTES},\
         \"forecast_bytes\":262144}},\
         \"gpt\":{{\"d_model\":{GPT_D_MODEL},\"n_layer\":{GPT_N_LAYER},\
         \"n_head\":{GPT_N_HEAD},\"context\":{GPT_CONTEXT},\"merges\":{GPT_MERGES}}}}}",
        json_str(env!("CARGO_PKG_VERSION"))
    ))
}

// ---------------------------------------------------------------------
// (a) Tiny MLP training on pasted CSV
// ---------------------------------------------------------------------

/// Train a one-hidden-layer MLP on pasted CSV text.
///
/// The CSV needs a header row; every column except the last is a
/// numeric feature, the last column is the label/target.
/// `mode`: 0 = auto, 1 = classification (string or integer labels),
/// 2 = regression (numeric target). Auto picks classification when
/// the target is non-numeric, or integer-valued with few distinct
/// values; otherwise regression. Features are z-score standardized
/// (and the regression target too; predictions and RMSE are reported
/// back in original units, the loss history is the standardized MSE).
///
/// `epochs` is clamped to 1..=2000, `lr` to 0.0001..=0.5 (default
/// 0.03 when non-positive), `hidden` to 4..=128. Success JSON:
/// `{ok, task, rows, features, feature_names, target_name, classes?,
/// epochs, lr, hidden, params, loss_history, final_loss, accuracy? |
/// rmse?, predictions:[{row, actual, predicted, probabilities?}]}`.
/// `accuracy`/`rmse` are measured on the training rows themselves —
/// this is a demo, there is no held-out split, and the page says so.
///
/// # Safety
/// `ptr` must be readable for `len` bytes (or null when `len` is 0).
#[no_mangle]
pub unsafe extern "C" fn mmte_wasm_train_csv(
    ptr: *const u8,
    len: u32,
    epochs: u32,
    lr: f32,
    mode: u32,
    hidden: u32,
) -> i32 {
    // SAFETY: forwarded caller contract.
    let text = match unsafe { read_input(ptr, len, MAX_CSV_BYTES, "CSV input") } {
        Ok(t) => t,
        Err(e) => return error_output(e),
    };
    match train_csv(&text, epochs, lr, mode, hidden) {
        Ok(json) => set_output(json),
        Err(e) => error_output(e),
    }
}

fn train_csv(text: &str, epochs: u32, lr: f32, mode: u32, hidden: u32) -> Result<String, String> {
    let epochs = epochs.clamp(1, 2000) as usize;
    let lr = clamp_f32(lr, 0.0001, 0.5, 0.03);
    let hidden = hidden.clamp(4, 128) as usize;

    let columns = csv_columns(text).map_err(|e| e.to_string())?;
    if columns.len() < 2 {
        return Err(
            "CSV needs a header row with at least one feature column and one \
             label/target column (the last column)"
                .to_string(),
        );
    }
    let (feature_names, target_name) = columns.split_at(columns.len() - 1);
    let target_name = &target_name[0];
    if feature_names.len() > MAX_FEATURES {
        return Err(format!(
            "CSV has {} feature columns, over the browser-demo limit of {MAX_FEATURES}",
            feature_names.len()
        ));
    }
    let feature_refs: Vec<&str> = feature_names.iter().map(String::as_str).collect();

    // Decide the task. Forced modes go straight to their parser; auto
    // tries regression first and falls back to labeled classification
    // when the target is not numeric, or looks like class ids.
    enum Task {
        Classification(Dataset, Vec<String>),
        Regression(Dataset),
    }
    let task = match mode {
        1 => {
            let (ds, classes) =
                classification_from_csv_str_labeled(text, &feature_refs, target_name)
                    .map_err(|e| e.to_string())?;
            Task::Classification(ds, classes)
        }
        2 => Task::Regression(
            regression_from_csv_str(text, &feature_refs, &[target_name])
                .map_err(|e| e.to_string())?,
        ),
        _ => match regression_from_csv_str(text, &feature_refs, &[target_name]) {
            Ok(ds) if !looks_like_class_ids(&ds) => Task::Regression(ds),
            _ => {
                let (ds, classes) =
                    classification_from_csv_str_labeled(text, &feature_refs, target_name)
                        .map_err(|e| e.to_string())?;
                Task::Classification(ds, classes)
            }
        },
    };

    let (dataset, classes) = match &task {
        Task::Classification(ds, classes) => (ds, Some(classes)),
        Task::Regression(ds) => (ds, None),
    };
    let rows = dataset.len();
    if rows < 4 {
        return Err(format!(
            "CSV has {rows} data rows; paste at least 4 rows to train on"
        ));
    }
    if rows > MAX_CSV_ROWS {
        return Err(format!(
            "CSV has {rows} data rows, over the browser-demo limit of {MAX_CSV_ROWS}; \
             paste fewer rows (nothing was truncated or trained)"
        ));
    }
    if let Some(classes) = classes {
        if classes.len() > MAX_CLASSES {
            return Err(format!(
                "label column has {} distinct classes, over the browser-demo \
                 limit of {MAX_CLASSES}",
                classes.len()
            ));
        }
    }
    if rows as u64 * epochs as u64 > MAX_CSV_SAMPLE_EPOCHS {
        return Err(format!(
            "{rows} rows × {epochs} epochs is over the browser-demo work budget; \
             reduce epochs to at most {} for this many rows",
            MAX_CSV_SAMPLE_EPOCHS / rows as u64
        ));
    }

    // Z-score standardize features so raw column scales (age vs.
    // income) do not wreck training. Constant columns get std 1.
    let input_dim = dataset.input_dim();
    let (means, stds) = column_stats(dataset.inputs(), input_dim);
    let std_inputs: Vec<Vec<f32>> = dataset
        .inputs()
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(j, v)| (v - means[j]) / stds[j])
                .collect()
        })
        .collect();

    // Regression targets are standardized too; remember the scale to
    // report predictions/RMSE in original units.
    let (target_mean, target_std) = match &task {
        Task::Regression(ds) => {
            let (m, s) = column_stats(ds.targets(), 1);
            (m[0], s[0])
        }
        Task::Classification(..) => (0.0, 1.0),
    };

    let train_set = match &task {
        Task::Classification(ds, _) => Dataset::classification(std_inputs, ds.labels().to_vec()),
        Task::Regression(ds) => Dataset::regression(
            std_inputs,
            ds.targets()
                .iter()
                .map(|t| vec![(t[0] - target_mean) / target_std])
                .collect(),
        ),
    }
    .map_err(|e| e.to_string())?;

    let output_dim = match classes {
        Some(classes) => classes.len(),
        None => 1,
    };
    let mut model = Mlp::new(
        &[input_dim, hidden, output_dim],
        Activation::Tanh,
        &mut Rng::new(42),
    )
    .map_err(|e| e.to_string())?;
    let batch = if rows <= 512 { rows } else { 64 };
    let mut loader = DataLoader::new(train_set, batch, true, 42).map_err(|e| e.to_string())?;
    let mut optimizer = AdamW::new(lr);

    let mut history: Vec<(usize, f64)> = Vec::with_capacity(epochs);
    for epoch in 1..=epochs {
        let loss = match &task {
            Task::Classification(..) => {
                train_epoch_classification(&mut model, &mut loader, &mut optimizer)
            }
            Task::Regression(..) => train_epoch_regression(&mut model, &mut loader, &mut optimizer),
        }
        .map_err(|e| e.to_string())?;
        if !loss.is_finite() {
            return Err(format!(
                "training produced a non-finite loss at epoch {epoch}; \
                 try a smaller learning rate"
            ));
        }
        history.push((epoch, loss));
    }
    let final_loss = history.last().map(|(_, l)| *l).unwrap_or(f64::NAN);

    // Predict the training rows (standardized inputs, same as trained).
    let flat: Vec<f32> = loader
        .dataset()
        .inputs()
        .iter()
        .flat_map(|row| row.iter().copied())
        .collect();
    let logits = model.predict(&flat, rows).map_err(|e| e.to_string())?;

    let mut predictions = String::new();
    let shown = rows.min(MAX_PREDICTIONS);
    let (metric_name, metric_value) = match &task {
        Task::Classification(ds, classes) => {
            let mut correct = 0usize;
            for i in 0..rows {
                let row_logits = &logits[i * output_dim..(i + 1) * output_dim];
                let predicted = argmax(row_logits);
                if predicted == ds.labels()[i] {
                    correct += 1;
                }
                if i < shown {
                    let probs = softmax(row_logits);
                    let prob_json: Vec<String> =
                        probs.iter().map(|p| json_num(*p as f64)).collect();
                    if i > 0 {
                        predictions.push(',');
                    }
                    predictions.push_str(&format!(
                        "{{\"row\":{},\"actual\":{},\"predicted\":{},\"probabilities\":[{}]}}",
                        i + 1,
                        json_str(&classes[ds.labels()[i]]),
                        json_str(&classes[predicted]),
                        prob_json.join(",")
                    ));
                }
            }
            ("accuracy", correct as f64 / rows as f64)
        }
        Task::Regression(ds) => {
            let mut sq_err = 0.0f64;
            for i in 0..rows {
                let predicted = logits[i] * target_std + target_mean;
                let actual = ds.targets()[i][0];
                sq_err += (predicted as f64 - actual as f64).powi(2);
                if i < shown {
                    if i > 0 {
                        predictions.push(',');
                    }
                    predictions.push_str(&format!(
                        "{{\"row\":{},\"actual\":{},\"predicted\":{}}}",
                        i + 1,
                        json_num(actual as f64),
                        json_num(predicted as f64)
                    ));
                }
            }
            ("rmse", (sq_err / rows as f64).sqrt())
        }
    };

    let feature_names_json: Vec<String> = feature_names.iter().map(|n| json_str(n)).collect();
    let classes_json = match classes {
        Some(classes) => {
            let names: Vec<String> = classes.iter().map(|n| json_str(n)).collect();
            format!(",\"classes\":[{}]", names.join(","))
        }
        None => String::new(),
    };
    Ok(format!(
        "{{\"ok\":true,\"task\":{},\"rows\":{rows},\"features\":{input_dim},\
         \"feature_names\":[{}],\"target_name\":{}{classes_json},\
         \"epochs\":{epochs},\"lr\":{},\"hidden\":{hidden},\"params\":{},\
         \"loss_history\":{},\"final_loss\":{},\"{metric_name}\":{},\
         \"predictions\":[{predictions}]}}",
        json_str(if classes.is_some() {
            "classification"
        } else {
            "regression"
        }),
        feature_names_json.join(","),
        json_str(target_name),
        json_num(lr as f64),
        model.param_count(),
        loss_history_json(&history),
        json_num(final_loss),
        json_num(metric_value),
    ))
}

/// Auto-mode heuristic: integer-valued target with few distinct values
/// (and at least ~2 rows per value) reads as class ids, not a quantity.
fn looks_like_class_ids(ds: &Dataset) -> bool {
    let mut distinct: Vec<u32> = Vec::new();
    for target in ds.targets() {
        let v = target[0];
        if !v.is_finite() || v.fract() != 0.0 || v < 0.0 {
            return false;
        }
        let bits = v.to_bits();
        if !distinct.contains(&bits) {
            distinct.push(bits);
            if distinct.len() > 20 {
                return false;
            }
        }
    }
    distinct.len() >= 2 && ds.len() >= distinct.len() * 2
}

fn column_stats(rows: &[Vec<f32>], dim: usize) -> (Vec<f32>, Vec<f32>) {
    let n = rows.len() as f32;
    let mut means = vec![0.0f32; dim];
    for row in rows {
        for (j, v) in row.iter().enumerate() {
            means[j] += v;
        }
    }
    for m in &mut means {
        *m /= n;
    }
    let mut stds = vec![0.0f32; dim];
    for row in rows {
        for (j, v) in row.iter().enumerate() {
            stds[j] += (v - means[j]).powi(2);
        }
    }
    for s in &mut stds {
        *s = (*s / n).sqrt();
        if !s.is_finite() || *s < 1e-6 {
            *s = 1.0;
        }
    }
    (means, stds)
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        exps.iter().map(|v| v / sum).collect()
    } else {
        vec![1.0 / logits.len() as f32; logits.len()]
    }
}

// ---------------------------------------------------------------------
// (b) Tiny GPT training on pasted text + generation
// ---------------------------------------------------------------------

/// Train the tiny GPT on pasted plain text and keep it in module
/// state for [`mmte_wasm_generate`].
///
/// A byte-level BPE tokenizer ([`GPT_MERGES`] merges) is trained on
/// the text first, then the real decoder Transformer
/// (d_model [`GPT_D_MODEL`], [`GPT_N_LAYER`] layers, [`GPT_N_HEAD`]
/// heads, context [`GPT_CONTEXT`]) trains on blank-line-separated
/// paragraphs, each terminated with `<eos>`. `epochs` is clamped to
/// 1..=80, `lr` to 0.0001..=0.05 (default 0.005). Success JSON:
/// `{ok, chars, tokens, vocab_size, merges, params, config, epochs,
/// lr, loss_history, final_loss}`. Honest scale: this is a
/// ~5×10⁴-parameter model learning from at most 64 KB of text — it
/// memorizes style and phrases, it does not become a chatbot.
///
/// # Safety
/// `ptr` must be readable for `len` bytes (or null when `len` is 0).
#[no_mangle]
pub unsafe extern "C" fn mmte_wasm_train_gpt(
    ptr: *const u8,
    len: u32,
    epochs: u32,
    lr: f32,
) -> i32 {
    // SAFETY: forwarded caller contract.
    let text = match unsafe { read_input(ptr, len, MAX_TEXT_BYTES, "training text") } {
        Ok(t) => t,
        Err(e) => return error_output(e),
    };
    match train_gpt(&text, epochs, lr) {
        Ok(json) => set_output(json),
        Err(e) => error_output(e),
    }
}

fn train_gpt(text: &str, epochs: u32, lr: f32) -> Result<String, String> {
    let epochs = epochs.clamp(1, 80) as usize;
    let lr = clamp_f32(lr, 0.0001, 0.05, 0.005);
    if text.trim().chars().count() < 64 {
        return Err(
            "training text is very short; paste at least a few sentences \
             (64+ characters) so the tiny GPT has something to learn"
                .to_string(),
        );
    }

    let tokenizer = Tokenizer::train(text, crate::tokenizer::BASE_VOCAB + GPT_MERGES)
        .map_err(|e| e.to_string())?;
    let vocab_size = tokenizer.vocab_size();

    // One sequence per blank-line-separated paragraph, <eos>-ended,
    // mirroring how the CLI/FFI text trainers build documents.
    let mut sequences: Vec<Vec<usize>> = Vec::new();
    let mut train_tokens = 0usize;
    for paragraph in text.split("\n\n") {
        let paragraph = paragraph.trim();
        if paragraph.is_empty() {
            continue;
        }
        let mut tokens = tokenizer.encode(paragraph);
        tokens.push(EOS_ID);
        train_tokens += tokens.len();
        sequences.push(tokens);
    }
    if sequences.is_empty() || train_tokens < 16 {
        return Err("training text produced too few tokens to train on".to_string());
    }
    if train_tokens as u64 * epochs as u64 > MAX_GPT_TOKEN_EPOCHS {
        return Err(format!(
            "{train_tokens} tokens × {epochs} epochs is over the browser-demo \
             work budget; reduce epochs to at most {} for this much text",
            (MAX_GPT_TOKEN_EPOCHS / train_tokens as u64).max(1)
        ));
    }

    let config = GptConfig {
        vocab_size,
        context: GPT_CONTEXT,
        d_model: GPT_D_MODEL,
        n_layer: GPT_N_LAYER,
        n_head: GPT_N_HEAD,
    };
    let mut model = Gpt::new(config, &mut Rng::new(42)).map_err(|e| e.to_string())?;
    let params = model.param_count();
    let mut history: Vec<(usize, f64)> = Vec::with_capacity(epochs);
    let final_loss = model
        .train_on_sequences(&sequences, epochs, lr, 42, |epoch, loss| {
            history.push((epoch, loss));
        })
        .map_err(|e| e.to_string())?;
    if !final_loss.is_finite() {
        return Err("training produced a non-finite loss; try a smaller learning rate".to_string());
    }

    let merges = tokenizer.merges().len();
    GPT_STATE.with(|state| {
        *state.borrow_mut() = Some(GptState {
            tokenizer,
            model,
            train_tokens,
            final_loss,
        });
    });

    Ok(format!(
        "{{\"ok\":true,\"chars\":{},\"tokens\":{train_tokens},\
         \"vocab_size\":{vocab_size},\"merges\":{merges},\"params\":{params},\
         \"config\":{{\"d_model\":{GPT_D_MODEL},\"n_layer\":{GPT_N_LAYER},\
         \"n_head\":{GPT_N_HEAD},\"context\":{GPT_CONTEXT}}},\
         \"epochs\":{epochs},\"lr\":{},\"loss_history\":{},\"final_loss\":{}}}",
        text.chars().count(),
        json_num(lr as f64),
        loss_history_json(&history),
        json_num(final_loss),
    ))
}

/// Whether a GPT has been trained in this page session, as JSON:
/// `{ok, trained, tokens?, final_loss?}`.
#[no_mangle]
pub extern "C" fn mmte_wasm_gpt_status() -> i32 {
    GPT_STATE.with(|state| {
        let state = state.borrow();
        match &*state {
            Some(s) => set_output(format!(
                "{{\"ok\":true,\"trained\":true,\"tokens\":{},\"final_loss\":{}}}",
                s.train_tokens,
                json_num(s.final_loss)
            )),
            None => set_output("{\"ok\":true,\"trained\":false}".to_string()),
        }
    })
}

/// Generate a continuation of `prompt` from the trained GPT.
/// `max_tokens` is clamped to 1..=256, `temperature` to 0..=2
/// (0 = greedy). Success JSON: `{ok, prompt, completion, text}` where
/// `text` is prompt + completion. Errors (as JSON) if no GPT has been
/// trained yet in this page session.
///
/// # Safety
/// `ptr` must be readable for `len` bytes (or null when `len` is 0).
#[no_mangle]
pub unsafe extern "C" fn mmte_wasm_generate(
    ptr: *const u8,
    len: u32,
    max_tokens: u32,
    temperature: f32,
) -> i32 {
    // SAFETY: forwarded caller contract.
    let prompt = match unsafe { read_input(ptr, len, MAX_PROMPT_BYTES, "prompt") } {
        Ok(t) => t,
        Err(e) => return error_output(e),
    };
    match generate(&prompt, max_tokens, temperature) {
        Ok(json) => set_output(json),
        Err(e) => error_output(e),
    }
}

fn generate(prompt: &str, max_tokens: u32, temperature: f32) -> Result<String, String> {
    if prompt.trim().is_empty() {
        return Err("type a prompt first (a few words the model can continue)".to_string());
    }
    let max_tokens = max_tokens.clamp(1, 256) as usize;
    let temperature = if temperature.is_finite() {
        temperature.clamp(0.0, 2.0)
    } else {
        0.8
    };
    GPT_STATE.with(|state| {
        let state = state.borrow();
        let Some(state) = &*state else {
            return Err("no GPT trained yet in this page session; paste text and \
                 train first, then generate"
                .to_string());
        };
        let prompt_tokens = state.tokenizer.encode(prompt);
        let generated = state
            .model
            .generate(
                &prompt_tokens,
                max_tokens,
                temperature,
                40,
                &mut Rng::new(7),
            )
            .map_err(|e| e.to_string())?;
        // Byte-level BPE can split a UTF-8 character across the
        // generation boundary; decode lossily rather than erroring.
        let completion_bytes = state
            .tokenizer
            .decode_bytes(&generated)
            .map_err(|e| e.to_string())?;
        let completion = String::from_utf8_lossy(&completion_bytes).into_owned();
        Ok(format!(
            "{{\"ok\":true,\"prompt\":{},\"completion\":{},\"text\":{},\
             \"generated_tokens\":{}}}",
            json_str(prompt),
            json_str(&completion),
            json_str(&format!("{prompt}{completion}")),
            generated.len()
        ))
    })
}

// ---------------------------------------------------------------------
// (c) Forecast training on pasted values
// ---------------------------------------------------------------------

/// Largest accepted forecast input (bytes of UTF-8).
const MAX_FORECAST_BYTES: usize = 256 * 1024;
/// Forecast work budget: points × epochs, scaled by window width
/// relative to the page default (24). Keeps a run to seconds.
const MAX_FORECAST_WORK: u64 = 1_200_000;

/// Parse one numeric column: numbers separated by commas, spaces,
/// semicolons or new lines, with an optional single-name header
/// line. A multi-name header (a real multi-column CSV) is a clear
/// error pointing at the CLI multivariate mode, never a flattened
/// guess.
fn parse_series_text(text: &str) -> Result<Vec<f32>, String> {
    let mut values: Vec<f32> = Vec::new();
    let mut header_seen = false;
    for (line_index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = line
            .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .collect();
        let parsed: Vec<Option<f32>> = tokens
            .iter()
            .map(|t| t.parse::<f32>().ok().filter(|v| v.is_finite()))
            .collect();
        if parsed.iter().any(|v| v.is_none()) {
            if values.is_empty() && !header_seen && parsed.iter().all(|v| v.is_none()) {
                if tokens.len() > 1 {
                    return Err(format!(
                        "header line names {} columns; this demo forecasts one \
                         numeric column — for several columns use the CLI \
                         (mm-ai-train train-forecast --columns a,b,c --target a)",
                        tokens.len()
                    ));
                }
                header_seen = true;
                continue;
            }
            let bad = tokens[parsed.iter().position(|v| v.is_none()).unwrap_or(0)];
            return Err(format!(
                "line {}: {bad:?} is not a number — paste one numeric column \
                 (numbers separated by commas, spaces or new lines)",
                line_index + 1
            ));
        }
        if header_seen && tokens.len() > 1 {
            return Err(format!(
                "line {} has {} values; with a header line each row must hold \
                 the one column's value",
                line_index + 1,
                tokens.len()
            ));
        }
        values.extend(parsed.into_iter().map(|v| v.expect("checked numeric")));
    }
    if values.is_empty() {
        return Err("no numbers found — paste one numeric column of values".to_string());
    }
    Ok(values)
}

/// Train a window-MLP forecast model on pasted values.
///
/// Input text is one numeric column (see `parse_series_text`).
/// `window` is clamped to 1..=512, `horizon` to 1..=128, `epochs`
/// to 1..=1000; the input is capped at 256 KB and the run at a work
/// budget (points × epochs, window-scaled), both as clear errors.
/// Success JSON: `{ok, points, window, horizon, epochs, val_mae,
/// naive_val_mae, forecast:[...]}` — validation MAE on the held-out
/// most-recent segment next to the naive repeat-last baseline, and
/// the next `horizon` values after the pasted series. Univariate
/// only; no prediction intervals.
///
/// # Safety
/// `ptr` must be readable for `len` bytes (or null when `len` is 0).
#[no_mangle]
pub unsafe extern "C" fn mmte_wasm_forecast(
    ptr: *const u8,
    len: u32,
    window: u32,
    horizon: u32,
    epochs: u32,
) -> i32 {
    // SAFETY: forwarded caller contract.
    let text = match unsafe { read_input(ptr, len, MAX_FORECAST_BYTES, "forecast input") } {
        Ok(t) => t,
        Err(e) => return error_output(e),
    };
    match forecast(&text, window, horizon, epochs) {
        Ok(json) => set_output(json),
        Err(e) => error_output(e),
    }
}

fn forecast(text: &str, window: u32, horizon: u32, epochs: u32) -> Result<String, String> {
    let window = window.clamp(1, 512) as usize;
    let horizon = horizon.clamp(1, 128) as usize;
    let epochs = epochs.clamp(1, 1000) as usize;
    let series = parse_series_text(text)?;
    let work = (series.len() as u64)
        .saturating_mul(epochs as u64)
        .saturating_mul((window as u64).max(24) / 24);
    if work > MAX_FORECAST_WORK {
        return Err(format!(
            "{} points × {epochs} epochs (window {window}) is over the \
             browser-demo work budget; reduce epochs or paste fewer points",
            series.len()
        ));
    }
    let (model, report) = crate::forecast::ForecastModel::train(
        &series,
        window,
        horizon,
        &[64, 32],
        epochs,
        0.01,
        42,
    )
    .map_err(|e| e.to_string())?;
    let forecast = model.predict(&series).map_err(|e| e.to_string())?;
    if forecast.iter().any(|v| !v.is_finite()) {
        return Err("forecast produced non-finite values; try fewer epochs".to_string());
    }
    let forecast_json: Vec<String> = forecast.iter().map(|v| json_num(*v as f64)).collect();
    Ok(format!(
        "{{\"ok\":true,\"points\":{},\"window\":{window},\"horizon\":{horizon},\
         \"epochs\":{epochs},\"val_mae\":{},\"naive_val_mae\":{},\
         \"forecast\":[{}]}}",
        series.len(),
        json_num(report.val_mae as f64),
        json_num(report.naive_val_mae as f64),
        forecast_json.join(",")
    ))
}
