//! A tiny built-in web server for a trained model: chat page + JSON API.
//!
//! Pure std HTTP/1.1 on [`std::net::TcpListener`] — no web framework, no
//! external crates, consistent with the rest of the engine. One thread per
//! connection, `Connection: close`, read/write timeouts, and hard header /
//! body size limits so a stray client cannot exhaust memory.
//!
//! Routes:
//! - `GET /` — self-contained chat page (inline HTML/CSS/JS, Myanmar +
//!   English, phone-friendly, follows `prefers-color-scheme`).
//! - `GET /api/info` — model kind/name plus classes/features/outputs
//!   (MLP), vocab/config (text) or classes/input size (image).
//! - `POST /api/chat` `{"message": "..."}` — text models only;
//!   replies `{"reply": "..."}` using the same Q&A prompt + generation
//!   defaults as the CLI `chat` command. Optional `max_tokens`,
//!   `temperature` and `top_k` fields override the defaults
//!   (clamped); optional `top_p` (in `(0, 1]`, default 1.0 = off)
//!   and `repetition_penalty` (`> 0`, default 1.0 = off) are
//!   validated instead — an out-of-range value is a `400`, never
//!   silently clamped into a different sampling behaviour.
//! - `POST /api/predict` `{"features": [..]}` — MLP and ensemble
//!   models; classification replies with `prediction`, `class_index`,
//!   `probabilities` (name -> probability) and `probability_list`;
//!   regression replies with `outputs` (name -> value), `values`, and
//!   `prediction` when there is a single output. Same standardization,
//!   softmax and un-standardization as the CLI `predict`/`bot` commands.
//!   An ensemble bundle (`mmte-ensemble`, via [`serve_ensemble`] /
//!   [`spawn_ensemble_server`]) averages its members — mean class
//!   probabilities / mean regression outputs — and its info/predict
//!   replies additionally carry `kind: "ensemble"` and the member
//!   count, so a client can tell averaged answers from single-model
//!   ones. `AnyModelFile` has no ensemble variant, so callers dispatch
//!   on [`crate::ensemble::is_ensemble_gguf`] before `load_any_model`.
//!
//! Image (CNN) models serve `/` and `/api/info`; chat/predict return a
//! clear `400` pointing at `predict-image`. Wrong-kind requests and
//! malformed JSON are JSON `{"error": "..."}` bodies with a proper
//! status code (400 / 404 / 405 / 413 / 431 / 500).
//!
//! The model is built once (MLP / GPT+tokenizer) and shared immutably
//! behind an [`Arc`]: inference and generation only need `&self` (the
//! RNG is per-request), so no mutex serializes requests.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use crate::checkpoint::{
    AnyModelFile, AudioModelFile, ForecastModelFile, ImageModelFile, LlamaModelFile, ModelFile,
    TextModelFile,
};
use crate::ensemble::{EnsembleModel, PreparedEnsemble};
use crate::error::Result;
use crate::formats::{self, Json};
use crate::gpt::{Gpt, SamplingConfig};
use crate::llama::Llama;
use crate::nn::Mlp;
use crate::rng::Rng;
use crate::tokenizer::Tokenizer;

/// Largest request header block accepted (bytes).
pub const MAX_HEADER_BYTES: usize = 16 * 1024;
/// Largest request body accepted (bytes).
pub const MAX_BODY_BYTES: usize = 64 * 1024;
/// Per-connection read/write timeout.
const IO_TIMEOUT: Duration = Duration::from_secs(10);

/// Chat generation defaults, identical to the CLI `chat` command.
pub(crate) const CHAT_MAX_TOKENS: usize = 80;
pub(crate) const CHAT_TEMPERATURE: f32 = 0.7;
pub(crate) const CHAT_TOP_K: usize = 40;
/// Top-p / repetition penalty chat defaults: both off, so the
/// historical chat behaviour is unchanged unless a client opts in.
pub(crate) const CHAT_TOP_P: f32 = 1.0;
pub(crate) const CHAT_REPETITION_PENALTY: f32 = 1.0;

/// Where to listen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
}

impl ServeConfig {
    pub fn new(host: impl Into<String>, port: u16) -> Self {
        ServeConfig {
            host: host.into(),
            port,
        }
    }
}

impl Default for ServeConfig {
    fn default() -> Self {
        ServeConfig::new("127.0.0.1", 8080)
    }
}

/// Serve `model` on `config.host:config.port`, blocking until the
/// listener fails (stop with Ctrl-C). Prints the URL once listening.
pub fn serve(model: AnyModelFile, config: ServeConfig) -> Result<()> {
    serve_runtime(Arc::new(ModelRuntime::new(model)?), config)
}

/// Serve an ensemble GGUF bundle (loaded with
/// [`crate::ensemble::load_ensemble_gguf`]), blocking like [`serve`].
/// `/api/predict` answers with the members' averaged prediction;
/// `/api/info` reports `kind: "ensemble"` with the member count.
pub fn serve_ensemble(model: EnsembleModel, config: ServeConfig) -> Result<()> {
    serve_runtime(Arc::new(ModelRuntime::new_ensemble(model)?), config)
}

fn serve_runtime(runtime: Arc<ModelRuntime>, config: ServeConfig) -> Result<()> {
    let listener = TcpListener::bind((config.host.as_str(), config.port))?;
    let addr = listener.local_addr()?;
    println!("Mm AI Train Engine web chat");
    println!("မင်္ဂလာပါ! Browser မှာ ဖွင့်ပါ / open in your browser: http://{addr}/");
    println!("model kind: {} (Ctrl-C to stop)", runtime.kind());
    accept_loop(listener, runtime, None)
}

/// A running background server (see [`spawn_server`]).
pub struct ServerHandle {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<Result<()>>>,
}

impl ServerHandle {
    /// The address actually bound (useful with port 0).
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Stop accepting, wake the accept loop and join the server thread.
    /// In-flight connections finish on their own threads.
    pub fn shutdown(mut self) -> Result<()> {
        self.shutdown.store(true, Ordering::SeqCst);
        // Wake the blocking accept() so it can observe the flag.
        let _ = TcpStream::connect(self.addr);
        match self.join.take() {
            Some(join) => join.join().unwrap_or_else(|_| {
                Err(crate::error::Error::Checkpoint(
                    "server thread panicked".into(),
                ))
            }),
            None => Ok(()),
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        // Best effort: do not leave a listener behind if the handle is
        // dropped without shutdown() (the thread then exits by itself).
        if self.join.is_some() {
            self.shutdown.store(true, Ordering::SeqCst);
            let _ = TcpStream::connect(self.addr);
        }
    }
}

/// Bind and serve in a background thread. Port 0 picks an ephemeral
/// port; read it back with [`ServerHandle::addr`].
pub fn spawn_server(model: AnyModelFile, host: &str, port: u16) -> Result<ServerHandle> {
    spawn_runtime(Arc::new(ModelRuntime::new(model)?), host, port)
}

/// Bind and serve an ensemble bundle in a background thread, like
/// [`spawn_server`] (port 0 = ephemeral; see [`serve_ensemble`]).
pub fn spawn_ensemble_server(model: EnsembleModel, host: &str, port: u16) -> Result<ServerHandle> {
    spawn_runtime(Arc::new(ModelRuntime::new_ensemble(model)?), host, port)
}

fn spawn_runtime(runtime: Arc<ModelRuntime>, host: &str, port: u16) -> Result<ServerHandle> {
    let listener = TcpListener::bind((host, port))?;
    let addr = listener.local_addr()?;
    let shutdown = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&shutdown);
    let join = std::thread::spawn(move || accept_loop(listener, runtime, Some(flag)));
    Ok(ServerHandle {
        addr,
        shutdown,
        join: Some(join),
    })
}

fn accept_loop(
    listener: TcpListener,
    runtime: Arc<ModelRuntime>,
    shutdown: Option<Arc<AtomicBool>>,
) -> Result<()> {
    let counter = Arc::new(AtomicU64::new(0));
    loop {
        if shutdown
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::SeqCst))
        {
            return Ok(());
        }
        match listener.accept() {
            Ok((stream, _peer)) => {
                if shutdown
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::SeqCst))
                {
                    return Ok(());
                }
                let runtime = Arc::clone(&runtime);
                let counter = Arc::clone(&counter);
                std::thread::spawn(move || {
                    let seed = counter.fetch_add(1, Ordering::Relaxed);
                    // A panic while answering one request must not take
                    // the server down with it.
                    let fallback = stream.try_clone().ok();
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        handle_connection(stream, &runtime, seed)
                    }));
                    if result.is_err() {
                        if let Some(mut stream) = fallback {
                            let _ = write_response(
                                &mut stream,
                                500,
                                "application/json; charset=utf-8",
                                br#"{"error":"internal server error"}"#,
                            );
                        }
                    }
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                if shutdown
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::SeqCst))
                {
                    return Ok(());
                }
                return Err(e.into());
            }
        }
    }
}

// ------------------------------------------------------------ model runtime

/// A model file with its runnable network built once. Shared by the web
/// server and the Telegram bot so both answer exactly like the CLI.
pub(crate) enum ModelRuntime {
    Mlp {
        file: ModelFile,
        mlp: Mlp,
    },
    Ensemble {
        prepared: PreparedEnsemble,
    },
    Text {
        engine: TextEngine,
        tokenizer: Tokenizer,
    },
    Image {
        file: ImageModelFile,
    },
    Audio {
        file: AudioModelFile,
    },
    Forecast {
        file: ForecastModelFile,
    },
}

/// The two text architectures behind [`ModelRuntime::Text`]: the
/// default mmte tiny GPT and the llama-architecture model. Both
/// generate with the same signature, so chat/telegram/FFI share one
/// path and only `info_json` names the architecture.
pub(crate) enum TextEngine {
    Gpt { file: TextModelFile, gpt: Gpt },
    Llama { file: LlamaModelFile, llama: Llama },
}

impl TextEngine {
    fn generate_with_sampling(
        &self,
        prompt: &[usize],
        max_tokens: usize,
        sampling: &SamplingConfig,
        rng: &mut Rng,
    ) -> Result<Vec<usize>> {
        match self {
            TextEngine::Gpt { gpt, .. } => {
                gpt.generate_with_sampling(prompt, max_tokens, sampling, rng)
            }
            TextEngine::Llama { llama, .. } => {
                llama.generate_with_sampling(prompt, max_tokens, sampling, rng)
            }
        }
    }
}

/// One MLP prediction, already in display units.
pub(crate) enum Prediction {
    Classification {
        class_index: usize,
        class_name: String,
        /// (class name, probability) in class order; sums to ~1.
        probabilities: Vec<(String, f32)>,
    },
    Regression {
        /// (output name, value) in output order.
        outputs: Vec<(String, f32)>,
    },
}

/// (HTTP status, message) — telegram only uses the message.
pub(crate) type ReplyError = (u16, String);

impl ModelRuntime {
    pub(crate) fn new(model: AnyModelFile) -> Result<Self> {
        Ok(match model {
            AnyModelFile::Mlp(file) => {
                let mlp = file.to_mlp()?;
                ModelRuntime::Mlp { file, mlp }
            }
            AnyModelFile::Text(file) => {
                let tokenizer = file.tokenizer()?;
                let gpt = file.to_gpt()?;
                ModelRuntime::Text {
                    engine: TextEngine::Gpt { file, gpt },
                    tokenizer,
                }
            }
            AnyModelFile::Llama(file) => {
                let tokenizer = file.tokenizer()?;
                let llama = file.to_llama()?;
                ModelRuntime::Text {
                    engine: TextEngine::Llama { file, llama },
                    tokenizer,
                }
            }
            AnyModelFile::Image(file) => ModelRuntime::Image { file },
            AnyModelFile::Audio(file) => ModelRuntime::Audio { file },
            AnyModelFile::Forecast(file) => ModelRuntime::Forecast { file },
        })
    }

    /// Runtime for an ensemble bundle: validate + build every member
    /// MLP once (see [`PreparedEnsemble`]).
    pub(crate) fn new_ensemble(model: EnsembleModel) -> Result<Self> {
        Ok(ModelRuntime::Ensemble {
            prepared: model.prepare()?,
        })
    }

    /// Member count for an ensemble runtime, `None` otherwise.
    pub(crate) fn ensemble_members(&self) -> Option<usize> {
        match self {
            ModelRuntime::Ensemble { prepared } => Some(prepared.len()),
            _ => None,
        }
    }

    pub(crate) fn kind(&self) -> &'static str {
        match self {
            ModelRuntime::Mlp { .. } => "mlp",
            ModelRuntime::Ensemble { .. } => "ensemble",
            ModelRuntime::Text { .. } => "text",
            ModelRuntime::Image { .. } => "image",
            ModelRuntime::Audio { .. } => "audio",
            ModelRuntime::Forecast { .. } => "forecast",
        }
    }

    pub(crate) fn feature_names(&self) -> Option<&[String]> {
        match self {
            ModelRuntime::Mlp { file, .. } => Some(&file.feature_names),
            ModelRuntime::Ensemble { prepared } => Some(prepared.feature_names()),
            _ => None,
        }
    }

    pub(crate) fn class_names(&self) -> Option<&[String]> {
        match self {
            ModelRuntime::Mlp { file, .. } if file.classification => Some(&file.class_names),
            ModelRuntime::Ensemble { prepared } if prepared.classification() => {
                Some(prepared.class_names())
            }
            ModelRuntime::Image { file } => Some(&file.class_names),
            ModelRuntime::Audio { file } => Some(file.classifier.classes()),
            _ => None,
        }
    }

    pub(crate) fn output_names(&self) -> Option<&[String]> {
        match self {
            ModelRuntime::Mlp { file, .. } if !file.classification => Some(&file.output_names),
            ModelRuntime::Ensemble { prepared } if !prepared.classification() => {
                Some(prepared.output_names())
            }
            _ => None,
        }
    }

    /// `GET /api/info` body.
    pub(crate) fn info_json(&self) -> String {
        match self {
            ModelRuntime::Mlp { file, .. } => {
                let task = if file.classification {
                    "classification"
                } else {
                    "regression"
                };
                let name = if file.label_name.is_empty() {
                    "mlp model".to_string()
                } else {
                    file.label_name.clone()
                };
                format!(
                    "{{\"kind\":\"mlp\",\"name\":{},\"task\":\"{task}\",\
                     \"features\":{},\"classes\":{},\"outputs\":{},\"label\":{},\
                     \"sizes\":[{}],\"activation\":{},\"params\":{},\
                     \"final_loss\":{},\"final_accuracy\":{}}}",
                    json_string(&name),
                    json_string_list(&file.feature_names),
                    json_string_list(&file.class_names),
                    json_string_list(&file.output_names),
                    json_string(&file.label_name),
                    file.sizes
                        .iter()
                        .map(|s| s.to_string())
                        .collect::<Vec<_>>()
                        .join(","),
                    json_string(file.activation.name()),
                    file.param_count(),
                    json_f64(file.final_loss),
                    file.final_accuracy.map_or("null".into(), json_f64),
                )
            }
            ModelRuntime::Ensemble { prepared } => {
                let task = if prepared.classification() {
                    "classification"
                } else {
                    "regression"
                };
                let name = if prepared.label_name().is_empty() {
                    "ensemble model".to_string()
                } else {
                    prepared.label_name().to_string()
                };
                let members = &prepared.model().members;
                let member_sizes: Vec<String> = members
                    .iter()
                    .map(|m| {
                        format!(
                            "[{}]",
                            m.sizes
                                .iter()
                                .map(|s| s.to_string())
                                .collect::<Vec<_>>()
                                .join(",")
                        )
                    })
                    .collect();
                let member_activations: Vec<String> = members
                    .iter()
                    .map(|m| m.activation.name().to_string())
                    .collect();
                let member_losses: Vec<String> =
                    members.iter().map(|m| json_f64(m.final_loss)).collect();
                let member_accuracies: Vec<String> = members
                    .iter()
                    .map(|m| m.final_accuracy.map_or("null".into(), json_f64))
                    .collect();
                format!(
                    "{{\"kind\":\"ensemble\",\"name\":{},\"architecture\":\"mmte-ensemble\",\
                     \"task\":\"{task}\",\"features\":{},\"classes\":{},\"outputs\":{},\
                     \"label\":{},\"members\":{},\"ensemble_members\":{},\
                     \"input_dim\":{},\"output_dim\":{},\
                     \"member_sizes\":[{}],\"member_activations\":{},\
                     \"params\":{},\"member_final_losses\":[{}],\
                     \"member_final_accuracies\":[{}]}}",
                    json_string(&name),
                    json_string_list(prepared.feature_names()),
                    json_string_list(prepared.class_names()),
                    json_string_list(prepared.output_names()),
                    json_string(prepared.label_name()),
                    prepared.len(),
                    prepared.len(),
                    prepared.input_dim(),
                    prepared.output_dim(),
                    member_sizes.join(","),
                    json_string_list(&member_activations),
                    prepared.param_count(),
                    member_losses.join(","),
                    member_accuracies.join(","),
                )
            }
            ModelRuntime::Text { engine, .. } => match engine {
                TextEngine::Gpt { file, .. } => format!(
                    "{{\"kind\":\"text\",\"name\":\"tiny GPT text model\",\
                     \"architecture\":\"mmte-gpt\",\
                     \"task\":\"text-generation\",\"vocab_size\":{},\"context\":{},\
                     \"d_model\":{},\"n_layer\":{},\"n_head\":{},\"params\":{},\
                     \"final_loss\":{},\"train_tokens\":{}}}",
                    file.config.vocab_size,
                    file.config.context,
                    file.config.d_model,
                    file.config.n_layer,
                    file.config.n_head,
                    file.param_count(),
                    json_f64(file.final_loss),
                    file.train_tokens,
                ),
                TextEngine::Llama { file, .. } => format!(
                    "{{\"kind\":\"text\",\"name\":\"tiny llama text model\",\
                     \"architecture\":\"llama\",\
                     \"task\":\"text-generation\",\"vocab_size\":{},\"context\":{},\
                     \"d_model\":{},\"n_layer\":{},\"n_head\":{},\"n_kv_head\":{},\
                     \"ffn_dim\":{},\"params\":{},\
                     \"final_loss\":{},\"train_tokens\":{}}}",
                    file.config.vocab_size,
                    file.config.context,
                    file.config.d_model,
                    file.config.n_layer,
                    file.config.n_head,
                    file.config.n_kv_head,
                    file.config.ffn_dim,
                    file.param_count(),
                    file.final_loss.map_or("null".into(), json_f64),
                    file.train_tokens.map_or("null".into(), |n| n.to_string()),
                ),
            },
            ModelRuntime::Image { file } => format!(
                "{{\"kind\":\"image\",\"name\":\"CNN image model\",\
                 \"task\":\"image-classification\",\"classes\":{},\
                 \"input_size\":{},\"channels\":[{},{}],\"params\":{},\
                 \"final_loss\":{},\"final_accuracy\":{},\"train_images\":{}}}",
                json_string_list(&file.class_names),
                file.config.input_size,
                file.config.channels1,
                file.config.channels2,
                file.param_count(),
                json_f64(file.final_loss),
                file.final_accuracy.map_or("null".into(), json_f64),
                file.train_images,
            ),
            ModelRuntime::Audio { file } => format!(
                "{{\"kind\":\"audio\",\"name\":\"log-mel audio model\",\
                 \"task\":\"audio-classification\",\"classes\":{},\
                 \"feature_dim\":{},\"sample_rate\":{},\
                 \"final_loss\":{},\"final_accuracy\":{},\"train_files\":{}}}",
                json_string_list(file.classifier.classes()),
                file.classifier.input_dim(),
                file.classifier.sample_rate(),
                json_f64(file.final_loss),
                file.final_accuracy.map_or("null".into(), json_f64),
                file.train_files,
            ),
            ModelRuntime::Forecast { file } => {
                // Multivariate models also report their stored
                // columns/target (the app Bot page needs the row
                // layout); univariate replies stay byte-identical
                // to older builds (no columns/target keys).
                let columns = if file.model.is_multivariate() {
                    format!(
                        ",\"columns\":{},\"target\":{}",
                        json_string_list(file.model.column_names()),
                        json_string(file.model.target_name().unwrap_or(""))
                    )
                } else {
                    String::new()
                };
                format!(
                    "{{\"kind\":\"forecast\",\"name\":\"window-MLP forecast model\",\
                     \"task\":\"forecasting\",\"window\":{},\"horizon\":{},\
                     \"val_mae\":{},\"val_rmse\":{},\"naive_val_mae\":{},\
                     \"naive_val_rmse\":{},\"train_points\":{}{columns}}}",
                    file.model.window(),
                    file.model.horizon(),
                    json_f64(file.val_mae),
                    json_f64(file.val_rmse),
                    json_f64(file.naive_val_mae),
                    json_f64(file.naive_val_rmse),
                    file.train_points,
                )
            }
        }
    }

    /// Answer one question with a text model, exactly like CLI `chat`:
    /// `Question: ...\nAnswer:` prompt, generation, cut at a hallucinated
    /// next question, trimmed.
    pub(crate) fn chat(
        &self,
        message: &str,
        max_tokens: usize,
        temperature: f32,
        top_k: usize,
        seed: u64,
    ) -> std::result::Result<String, ReplyError> {
        self.chat_with_sampling(
            message,
            max_tokens,
            &SamplingConfig {
                temperature,
                top_k,
                top_p: CHAT_TOP_P,
                repetition_penalty: CHAT_REPETITION_PENALTY,
            },
            seed,
        )
    }

    /// [`ModelRuntime::chat`] with full sampling controls (top-p /
    /// repetition penalty included). The config is validated by the
    /// model's `generate_with_sampling`; callers that accept user
    /// input validate first so a bad value is a `400`, not a `500`.
    pub(crate) fn chat_with_sampling(
        &self,
        message: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        seed: u64,
    ) -> std::result::Result<String, ReplyError> {
        let (engine, tokenizer) = match self {
            ModelRuntime::Text { engine, tokenizer } => (engine, tokenizer),
            ModelRuntime::Mlp { .. } => {
                return Err((
                    400,
                    "this is a tabular MLP model; use POST /api/predict with \
                     {\"features\":[...]} instead of chat"
                        .into(),
                ))
            }
            ModelRuntime::Ensemble { prepared } => {
                return Err((
                    400,
                    format!(
                        "this is a tabular ensemble model ({} members, averaged); \
                         use POST /api/predict with {{\"features\":[...]}} instead of chat",
                        prepared.len()
                    ),
                ))
            }
            ModelRuntime::Image { .. } => {
                return Err((
                    400,
                    "this is an image (CNN) model; chat is not supported, \
                     use `mm-ai-train predict-image` with an image file"
                        .into(),
                ))
            }
            ModelRuntime::Audio { .. } => {
                return Err((
                    400,
                    "this is an audio model; chat is not supported, \
                     use `mm-ai-train predict-audio` with a WAV file"
                        .into(),
                ))
            }
            ModelRuntime::Forecast { .. } => {
                return Err((
                    400,
                    "this is a forecast model; chat is not supported, \
                     use `mm-ai-train predict-forecast`"
                        .into(),
                ))
            }
        };
        let question = message.trim();
        if question.is_empty() {
            return Err((400, "\"message\" must be a non-empty string".into()));
        }
        let prompt_tokens = tokenizer.encode(&formats::qa_prompt(question));
        let generated = engine
            .generate_with_sampling(&prompt_tokens, max_tokens, sampling, &mut Rng::new(seed))
            .map_err(|e| (500, format!("generation failed: {e}")))?;
        let answer = tokenizer
            .decode(&generated)
            .map_err(|e| (500, format!("decode failed: {e}")))?;
        Ok(answer
            .split("\nQuestion:")
            .next()
            .unwrap_or("")
            .trim()
            .to_string())
    }

    /// Predict one feature row with an MLP model, exactly like CLI
    /// `predict`/`bot`: standardize, forward, un-standardize regression
    /// outputs, softmax classification logits.
    pub(crate) fn predict(&self, features: &[f32]) -> std::result::Result<Prediction, ReplyError> {
        if let ModelRuntime::Ensemble { prepared } = self {
            if features.iter().any(|v| !v.is_finite()) {
                return Err((400, "\"features\" must contain only finite numbers".into()));
            }
            // Averaged member prediction: mean class probabilities
            // (classification) / mean un-standardized outputs
            // (regression). Width errors name the expected features.
            let outputs = prepared
                .predict(features)
                .map_err(|e| (400, e.to_string()))?;
            if outputs.iter().any(|v| !v.is_finite()) {
                return Err((500, "prediction produced a non-finite value".into()));
            }
            return Ok(if prepared.classification() {
                // Earliest class wins a tie, matching
                // EnsembleModel::predict_class.
                let mut class_index = 0usize;
                for (i, &prob) in outputs.iter().enumerate().skip(1) {
                    if prob > outputs[class_index] {
                        class_index = i;
                    }
                }
                let names = padded_names(prepared.class_names(), outputs.len(), "class");
                Prediction::Classification {
                    class_name: names[class_index].clone(),
                    class_index,
                    probabilities: names.into_iter().zip(outputs).collect(),
                }
            } else {
                let names = padded_names(prepared.output_names(), outputs.len(), "output");
                Prediction::Regression {
                    outputs: names.into_iter().zip(outputs).collect(),
                }
            });
        }
        let (file, mlp) = match self {
            ModelRuntime::Mlp { file, mlp } => (file, mlp),
            ModelRuntime::Text { .. } => {
                return Err((
                    400,
                    "this is a text (mmte-gpt/llama) model; use POST /api/chat with \
                     {\"message\":\"...\"} instead of predict"
                        .into(),
                ))
            }
            ModelRuntime::Image { .. } => {
                return Err((
                    400,
                    "this is an image (CNN) model; feature predict is not \
                     supported, use `mm-ai-train predict-image` with an image file"
                        .into(),
                ))
            }
            ModelRuntime::Audio { .. } => {
                return Err((
                    400,
                    "this is an audio model; feature predict is not \
                     supported, use `mm-ai-train predict-audio` with a WAV file"
                        .into(),
                ))
            }
            ModelRuntime::Forecast { .. } => {
                return Err((
                    400,
                    "this is a forecast model; feature predict is not \
                     supported, use `mm-ai-train predict-forecast`"
                        .into(),
                ))
            }
            // Handled by the early return above.
            ModelRuntime::Ensemble { .. } => {
                return Err((500, "internal: ensemble predict dispatch".into()))
            }
        };
        if features.iter().any(|v| !v.is_finite()) {
            return Err((400, "\"features\" must contain only finite numbers".into()));
        }
        let standardized = file
            .standardize(features)
            .map_err(|e| (400, e.to_string()))?;
        let raw = mlp
            .predict(&standardized, 1)
            .map_err(|e| (500, format!("prediction failed: {e}")))?;
        let outputs = file.display_outputs(&raw);
        if file.classification {
            let probs = softmax(&outputs);
            let class_index = argmax(&probs);
            let names = padded_names(&file.class_names, probs.len(), "class");
            Ok(Prediction::Classification {
                class_name: names[class_index].clone(),
                class_index,
                probabilities: names.into_iter().zip(probs).collect(),
            })
        } else {
            let names = padded_names(&file.output_names, outputs.len(), "output");
            Ok(Prediction::Regression {
                outputs: names.into_iter().zip(outputs).collect(),
            })
        }
    }
}

/// Class/output names padded (or truncated) to the network output width,
/// so a hand-edited model file can never cause an index panic here.
fn padded_names(names: &[String], width: usize, prefix: &str) -> Vec<String> {
    (0..width)
        .map(|i| {
            names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("{prefix}_{i}"))
        })
        .collect()
}

pub(crate) fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        exps.iter().map(|e| e / sum).collect()
    } else {
        vec![1.0 / logits.len().max(1) as f32; logits.len()]
    }
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

// ---------------------------------------------------------------- JSON out

/// Quote a string as JSON. Non-ASCII (Myanmar, emoji, ...) passes through
/// as UTF-8, which is valid JSON; only `"`, `\` and control chars escape.
pub(crate) fn json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(crate) fn json_string_list(values: &[String]) -> String {
    let inner: Vec<String> = values.iter().map(|v| json_string(v)).collect();
    format!("[{}]", inner.join(","))
}

fn json_f64(value: f64) -> String {
    if value.is_finite() {
        format!("{value:?}")
    } else {
        "null".into()
    }
}

fn json_f32(value: f32) -> String {
    if value.is_finite() {
        format!("{value:.6}")
    } else {
        "null".into()
    }
}

fn error_body(message: &str) -> String {
    format!("{{\"error\":{}}}", json_string(message))
}

// ---------------------------------------------------------------- HTTP core

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn handle_connection(mut stream: TcpStream, runtime: &ModelRuntime, seed: u64) {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_nodelay(true);
    let (status, content_type, body) = match read_request(&mut stream) {
        Ok(request) => route(runtime, &request, seed),
        Err((status, message)) => (
            status,
            "application/json; charset=utf-8",
            error_body(&message),
        ),
    };
    let _ = write_response(&mut stream, status, content_type, body.as_bytes());
    let _ = stream.shutdown(std::net::Shutdown::Both);
}

fn route(runtime: &ModelRuntime, request: &Request, seed: u64) -> (u16, &'static str, String) {
    const JSON: &str = "application/json; charset=utf-8";
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/") => (200, "text/html; charset=utf-8", CHAT_PAGE.to_string()),
        ("GET", "/api/info") => (200, JSON, runtime.info_json()),
        ("POST", "/api/chat") => match chat_route(runtime, &request.body, seed) {
            Ok(body) => (200, JSON, body),
            Err((status, message)) => (status, JSON, error_body(&message)),
        },
        ("POST", "/api/predict") => match predict_route(runtime, &request.body) {
            Ok(body) => (200, JSON, body),
            Err((status, message)) => (status, JSON, error_body(&message)),
        },
        (_, "/" | "/api/info" | "/api/chat" | "/api/predict") => (
            405,
            JSON,
            error_body(&format!(
                "method {} not allowed for {}",
                request.method, request.path
            )),
        ),
        _ => (
            404,
            JSON,
            error_body(&format!("not found: {} {}", request.method, request.path)),
        ),
    }
}

fn parse_json_body(body: &[u8]) -> std::result::Result<Vec<(String, Json)>, ReplyError> {
    let text = std::str::from_utf8(body)
        .map_err(|_| (400, "request body must be UTF-8 JSON".to_string()))?;
    if text.trim().is_empty() {
        return Err((400, "request body is empty; send a JSON object".into()));
    }
    let value =
        formats::parse_json_document(text).map_err(|e| (400, format!("malformed JSON: {e}")))?;
    match value {
        Json::Obj(entries) => Ok(entries),
        _ => Err((400, "request body must be a JSON object".into())),
    }
}

fn chat_route(
    runtime: &ModelRuntime,
    body: &[u8],
    seed: u64,
) -> std::result::Result<String, ReplyError> {
    let obj = parse_json_body(body)?;
    let message = match formats::object_field(&obj, "message") {
        Some(Json::Str(s)) => s.clone(),
        Some(_) => return Err((400, "\"message\" must be a string".into())),
        None => return Err((400, "missing \"message\" field".into())),
    };
    let max_tokens = optional_usize(&obj, "max_tokens")?
        .unwrap_or(CHAT_MAX_TOKENS)
        .clamp(1, 512);
    let temperature = optional_f32(&obj, "temperature")?
        .unwrap_or(CHAT_TEMPERATURE)
        .clamp(0.0, 2.0);
    let top_k = optional_usize(&obj, "top_k")?
        .unwrap_or(CHAT_TOP_K)
        .min(1000);
    // Top-p / repetition penalty are validated, not clamped (see
    // the module docs): clamping 0 or 2.0 into range would silently
    // sample differently from what the client asked for.
    let top_p = optional_f32(&obj, "top_p")?.unwrap_or(CHAT_TOP_P);
    if top_p <= 0.0 || top_p > 1.0 {
        return Err((
            400,
            format!("\"top_p\" must be in (0, 1] (1.0 = off), got {top_p}"),
        ));
    }
    let repetition_penalty =
        optional_f32(&obj, "repetition_penalty")?.unwrap_or(CHAT_REPETITION_PENALTY);
    if repetition_penalty <= 0.0 {
        return Err((
            400,
            format!("\"repetition_penalty\" must be > 0 (1.0 = off), got {repetition_penalty}"),
        ));
    }
    // Vary sampling per request like the CLI's advancing RNG, seeded
    // deterministically from the request counter + message.
    let seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(42)
        ^ message.bytes().fold(0u64, |acc, b| {
            acc.wrapping_mul(31).wrapping_add(u64::from(b))
        });
    let reply = runtime.chat_with_sampling(
        &message,
        max_tokens,
        &SamplingConfig {
            temperature,
            top_k,
            top_p,
            repetition_penalty,
        },
        seed,
    )?;
    let reply = if reply.is_empty() {
        "(အဖြေ မထွက်ပါ — နောက်တစ်ခါ မေးကြည့်ပါ / no reply generated, please ask again)".to_string()
    } else {
        reply
    };
    Ok(format!("{{\"reply\":{}}}", json_string(&reply)))
}

fn predict_route(runtime: &ModelRuntime, body: &[u8]) -> std::result::Result<String, ReplyError> {
    let obj = parse_json_body(body)?;
    let features = match formats::object_field(&obj, "features") {
        Some(Json::Arr(items)) => {
            let mut features = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Json::Num(n) if n.is_finite() => features.push(*n as f32),
                    _ => {
                        return Err((
                            400,
                            "\"features\" must be an array of finite numbers".into(),
                        ))
                    }
                }
            }
            features
        }
        Some(_) => return Err((400, "\"features\" must be an array of numbers".into())),
        None => return Err((400, "missing \"features\" field".into())),
    };
    // Ensemble replies say so (additive fields; single-model MLP
    // replies stay byte-identical to older builds).
    let ensemble_extra = match runtime.ensemble_members() {
        Some(members) => format!(",\"kind\":\"ensemble\",\"ensemble_members\":{members}"),
        None => String::new(),
    };
    match runtime.predict(&features)? {
        Prediction::Classification {
            class_index,
            class_name,
            probabilities,
        } => {
            let map: Vec<String> = probabilities
                .iter()
                .map(|(name, p)| format!("{}:{}", json_string(name), json_f32(*p)))
                .collect();
            let list: Vec<String> = probabilities.iter().map(|(_, p)| json_f32(*p)).collect();
            Ok(format!(
                "{{\"prediction\":{},\"class_index\":{class_index},\
                 \"probabilities\":{{{}}},\"probability_list\":[{}]{ensemble_extra}}}",
                json_string(&class_name),
                map.join(","),
                list.join(","),
            ))
        }
        Prediction::Regression { outputs } => {
            let map: Vec<String> = outputs
                .iter()
                .map(|(name, v)| format!("{}:{}", json_string(name), json_f32(*v)))
                .collect();
            let list: Vec<String> = outputs.iter().map(|(_, v)| json_f32(*v)).collect();
            let single = if outputs.len() == 1 {
                format!(",\"prediction\":{}", json_f32(outputs[0].1))
            } else {
                String::new()
            };
            Ok(format!(
                "{{\"outputs\":{{{}}},\"values\":[{}]{single}{ensemble_extra}}}",
                map.join(","),
                list.join(","),
            ))
        }
    }
}

fn optional_usize(
    obj: &[(String, Json)],
    name: &str,
) -> std::result::Result<Option<usize>, ReplyError> {
    match formats::object_field(obj, name) {
        None => Ok(None),
        Some(Json::Num(n)) if n.is_finite() && *n >= 0.0 => Ok(Some(*n as usize)),
        Some(_) => Err((400, format!("\"{name}\" must be a non-negative number"))),
    }
}

fn optional_f32(
    obj: &[(String, Json)],
    name: &str,
) -> std::result::Result<Option<f32>, ReplyError> {
    match formats::object_field(obj, name) {
        None => Ok(None),
        Some(Json::Num(n)) if n.is_finite() => Ok(Some(*n as f32)),
        Some(_) => Err((400, format!("\"{name}\" must be a number"))),
    }
}

/// Read one HTTP request: header block (<= [`MAX_HEADER_BYTES`]) then
/// exactly `Content-Length` body bytes (<= [`MAX_BODY_BYTES`]).
fn read_request(stream: &mut TcpStream) -> std::result::Result<Request, ReplyError> {
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(end) = find_header_end(&buf) {
            break end;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err((431, "request headers too large".into()));
        }
        match stream.read(&mut chunk) {
            Ok(0) => return Err((400, "connection closed before request completed".into())),
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                return Err((408, "request timed out".into()))
            }
            Err(e) => return Err((400, format!("could not read request: {e}"))),
        }
    };
    if header_end > MAX_HEADER_BYTES {
        return Err((431, "request headers too large".into()));
    }
    let header_text = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| (400, "request headers must be valid UTF-8".to_string()))?;
    let mut lines = header_text.lines();
    let request_line = lines.next().unwrap_or("").trim();
    let mut parts = request_line.split_whitespace();
    let (method, raw_path, version) = match (parts.next(), parts.next(), parts.next()) {
        (Some(m), Some(p), Some(v)) if v.starts_with("HTTP/") => {
            (m.to_ascii_uppercase(), p.to_string(), v.to_string())
        }
        _ => return Err((400, format!("malformed request line: {request_line:?}"))),
    };
    let _ = version;
    let path = raw_path.split(['?', '#']).next().unwrap_or("/").to_string();

    let mut content_length: Option<usize> = None;
    let mut expect_continue = false;
    for line in lines {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err((400, format!("malformed header line: {line:?}")));
        };
        let value = value.trim();
        match name.trim().to_ascii_lowercase().as_str() {
            "content-length" => {
                let parsed: usize = value
                    .parse()
                    .map_err(|_| (400, format!("invalid Content-Length: {value:?}")))?;
                if content_length.is_some_and(|prev| prev != parsed) {
                    return Err((400, "conflicting Content-Length headers".into()));
                }
                content_length = Some(parsed);
            }
            "transfer-encoding" if !value.eq_ignore_ascii_case("identity") => {
                return Err((
                    400,
                    "chunked transfer encoding is not supported; send Content-Length".into(),
                ));
            }
            "expect" if value.eq_ignore_ascii_case("100-continue") => {
                expect_continue = true;
            }
            _ => {}
        }
    }
    let content_length = content_length.unwrap_or(0);
    if content_length > MAX_BODY_BYTES {
        return Err((
            413,
            format!("request body too large: {content_length} bytes (limit {MAX_BODY_BYTES})"),
        ));
    }

    let mut body: Vec<u8> = buf[header_end..].to_vec();
    if expect_continue && body.len() < content_length {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }
    while body.len() < content_length {
        match stream.read(&mut chunk) {
            Ok(0) => {
                return Err((
                    400,
                    format!(
                        "connection closed with {} of {content_length} body bytes",
                        body.len()
                    ),
                ))
            }
            Ok(n) => body.extend_from_slice(&chunk[..n]),
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                return Err((408, "request timed out".into()))
            }
            Err(e) => return Err((400, format!("could not read request body: {e}"))),
        }
    }
    body.truncate(content_length);
    Ok(Request { method, path, body })
}

/// Offset just past the blank line ending the headers, if present.
fn find_header_end(buf: &[u8]) -> Option<usize> {
    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
        return Some(pos + 4);
    }
    buf.windows(2).position(|w| w == b"\n\n").map(|pos| pos + 2)
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        _ => "Status",
    }
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Connection: close\r\n\r\n",
        reason_phrase(status),
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

// --------------------------------------------------------------- chat page

const CHAT_PAGE: &str = r##"<!DOCTYPE html>
<html lang="my">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mm AI Train Engine — Chat</title>
<style>
:root{--bg:#f6f7f9;--card:#ffffff;--text:#17202a;--muted:#5b6b7a;--border:#d8dee5;
--accent:#0b6e4f;--on-accent:#ffffff;--user:#dcefe6;--bot:#eef1f4;--error:#b3261e}
@media (prefers-color-scheme: dark){
:root{--bg:#12161a;--card:#1b2127;--text:#e8edf1;--muted:#9fb0bd;--border:#303a43;
--accent:#2ea37c;--on-accent:#08130e;--user:#173d2e;--bot:#242d35;--error:#f2b8b5}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
font-family:system-ui,-apple-system,"Segoe UI",Roboto,"Noto Sans Myanmar",sans-serif}
main{max-width:760px;margin:0 auto;padding:16px 12px 32px}
header{background:var(--card);border:1px solid var(--border);border-radius:14px;
padding:16px;margin-bottom:12px}
h1{font-size:1.3rem;margin:0 0 6px}
#info{color:var(--muted);font-size:.92rem;line-height:1.55;word-break:break-word}
#log{display:flex;flex-direction:column;gap:8px;margin-bottom:12px;min-height:120px}
.bubble{max-width:88%;padding:10px 13px;border-radius:14px;line-height:1.6;
white-space:pre-wrap;word-break:break-word;border:1px solid var(--border)}
.bubble.user{align-self:flex-end;background:var(--user)}
.bubble.bot{align-self:flex-start;background:var(--bot)}
.bubble.error{align-self:flex-start;color:var(--error)}
#controls{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:14px}
.row{display:flex;gap:8px;align-items:flex-end}
textarea,input[type=number]{width:100%;padding:11px;border:1px solid var(--border);
border-radius:10px;background:var(--bg);color:var(--text);font:inherit}
textarea{min-height:52px;resize:vertical}
button{background:var(--accent);color:var(--on-accent);border:0;border-radius:10px;
padding:12px 18px;font:inherit;font-weight:600;cursor:pointer;white-space:nowrap}
button:disabled{opacity:.55;cursor:wait}
.field{margin-bottom:10px}
.field label{display:block;margin-bottom:4px;color:var(--muted);font-size:.9rem}
.hint{color:var(--muted);font-size:.88rem;margin-top:8px;line-height:1.55}
</style>
</head>
<body>
<main>
<header>
<h1>Mm AI Train Engine — Chat</h1>
<div id="info">မင်္ဂလာပါ! Model အချက်အလက် ဖတ်နေပါတယ်… / Loading model info…</div>
</header>
<div id="log" aria-live="polite"></div>
<section id="controls"></section>
</main>
<script>
"use strict";
const logEl=document.getElementById("log");
const infoEl=document.getElementById("info");
const controlsEl=document.getElementById("controls");
function bubble(text,cls){
  const div=document.createElement("div");
  div.className="bubble "+cls;
  div.textContent=text;
  logEl.appendChild(div);
  div.scrollIntoView({block:"end"});
  return div;
}
async function postJson(path,payload){
  const res=await fetch(path,{method:"POST",
    headers:{"Content-Type":"application/json"},
    body:JSON.stringify(payload)});
  const data=await res.json().catch(()=>({}));
  if(!res.ok) throw new Error(data.error||("HTTP "+res.status));
  return data;
}
function setupText(){
  const row=document.createElement("div");row.className="row";
  const input=document.createElement("textarea");
  input.placeholder="မေးခွန်းမေးပါ / Ask a question…";
  input.setAttribute("aria-label","message");
  const button=document.createElement("button");
  button.textContent="ပို့ရန် / Send";
  row.append(input,button);controlsEl.appendChild(row);
  const hint=document.createElement("div");hint.className="hint";
  hint.textContent="Enter = ပို့ရန် / send · Shift+Enter = စာကြောင်းအသစ် / new line";
  controlsEl.appendChild(hint);
  async function send(){
    const message=input.value.trim();
    if(!message)return;
    bubble(message,"user");input.value="";button.disabled=true;
    const waiting=bubble("စဉ်းစားနေပါတယ်… / Thinking…","bot");
    try{
      const data=await postJson("/api/chat",{message:message});
      waiting.textContent=data.reply;
    }catch(err){waiting.className="bubble error";waiting.textContent=String(err.message||err);}
    button.disabled=false;input.focus();
  }
  button.addEventListener("click",send);
  input.addEventListener("keydown",ev=>{
    if(ev.key==="Enter"&&!ev.shiftKey){ev.preventDefault();send();}
  });
  input.focus();
}
function setupMlp(info){
  const inputs=(info.features||[]).map(name=>{
    const wrap=document.createElement("div");wrap.className="field";
    const label=document.createElement("label");label.textContent=name;
    const input=document.createElement("input");
    input.type="number";input.step="any";input.inputMode="decimal";
    input.placeholder=name;
    wrap.append(label,input);controlsEl.appendChild(wrap);
    return input;
  });
  const button=document.createElement("button");
  button.textContent="ခန့်မှန်းရန် / Predict";
  controlsEl.appendChild(button);
  button.addEventListener("click",async()=>{
    const features=inputs.map(i=>Number(i.value));
    if(inputs.some(i=>i.value.trim()==="")||features.some(v=>!Number.isFinite(v))){
      bubble("ကိန်းဂဏန်း အားလုံး ဖြည့်ပါ / Please fill in every feature with a number.","error");
      return;
    }
    bubble(features.join(", "),"user");button.disabled=true;
    try{
      const data=await postJson("/api/predict",{features:features});
      let text;
      if(data.probabilities){
        const parts=Object.entries(data.probabilities)
          .map(([k,v])=>k+" = "+(v*100).toFixed(1)+"%").join("\n");
        text="အဖြေ / Prediction: "+data.prediction+"\n"+parts;
      }else{
        text="အဖြေ / Prediction:\n"+Object.entries(data.outputs||{})
          .map(([k,v])=>k+" = "+v).join("\n");
      }
      bubble(text,"bot");
    }catch(err){bubble(String(err.message||err),"error");}
    button.disabled=false;
  });
}
async function init(){
  try{
    const res=await fetch("/api/info");
    const info=await res.json();
    if(!res.ok)throw new Error(info.error||("HTTP "+res.status));
    let detail="အမျိုးအစား / Kind: "+info.kind+" · "+(info.name||"");
    if(info.kind==="mlp"||info.kind==="ensemble"){
      if(info.kind==="ensemble")detail+="\nEnsemble members: "+info.members+
        " (averaged prediction)";
      detail+="\nFeatures: "+(info.features||[]).join(", ");
      if(info.classes&&info.classes.length)detail+="\nClasses: "+info.classes.join(", ");
      if(info.outputs&&info.outputs.length)detail+="\nOutputs: "+info.outputs.join(", ");
    }else if(info.kind==="text"){
      detail+="\nVocab: "+info.vocab_size+" · Context: "+info.context+
        " · Layers: "+info.n_layer;
    }else if(info.kind==="image"){
      detail+="\nClasses: "+(info.classes||[]).join(", ")+
        "\nပုံ model ဖြစ်လို့ ဒီ page က chat/predict မရပါ — predict-image သုံးပါ။"+
        " / Image model: use predict-image instead of this page.";
    }
    infoEl.textContent=detail;
    infoEl.style.whiteSpace="pre-wrap";
    if(info.kind==="text")setupText();
    else if(info.kind==="mlp"||info.kind==="ensemble")setupMlp(info);
    else bubble("ဒီ model အတွက် web chat မရှိပါ / No web chat for this model kind.","bot");
  }catch(err){
    infoEl.textContent="အချက်အလက် မဖတ်နိုင်ပါ / Could not load model info.";
    bubble(String(err.message||err),"error");
  }
}
init();
</script>
</body>
</html>
"##;
