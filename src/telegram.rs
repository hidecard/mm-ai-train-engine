//! Telegram bot front-end for a trained model.
//!
//! The Bot API is reached through the system `curl` binary (the engine
//! itself stays pure std, zero crates — TLS is curl's job). The bot
//! token is passed to curl in a config file on **stdin**
//! (`curl -K -`), never in argv, so it does not show up in `ps` output,
//! and it is redacted from every error string this module returns.
//! A custom `--api-base` (e.g. a local Bot API server) is supported.
//!
//! Behaviour, by model kind (same inference paths as the CLI
//! `chat`/`bot` commands and the web server in [`crate::serve`]):
//! - `/start`, `/help` — welcome + how to use this bot.
//! - text (tiny GPT / tiny llama) model — any message is a question,
//!   answered with the Q&A prompt the model was trained on.
//! - MLP model — comma/space separated feature values in feature order
//!   get a prediction reply; anything else gets guidance naming the
//!   expected features.
//! - ensemble bundle (`mmte-ensemble`, via [`TelegramBot::new_ensemble`]
//!   / [`run_bot_ensemble`]) — same feature-values flow, but the reply
//!   is the members' averaged prediction and says so (member count).
//!   `AnyModelFile` has no ensemble variant, so callers dispatch on
//!   [`crate::ensemble::is_ensemble_gguf`] before `load_any_model`.
//! - image (CNN) model — guidance only (photos are not classified here;
//!   use `predict-image`).
//!
//! The transport is a trait so tests can drive [`poll_once`] with a fake
//! and no network / no curl.

use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Duration;

use crate::checkpoint::AnyModelFile;
use crate::ensemble::EnsembleModel;
use crate::error::{Error, Result};
use crate::formats::{self, Json};
use crate::serve::{
    json_string, ModelRuntime, Prediction, CHAT_MAX_TOKENS, CHAT_TEMPERATURE, CHAT_TOP_K,
};

/// Default Bot API base; override for a local Bot API server.
pub const DEFAULT_API_BASE: &str = "https://api.telegram.org";
/// Long-poll timeout (seconds) used by [`run_bot`] / [`poll_once`].
pub const POLL_TIMEOUT_SECS: u64 = 30;
/// Telegram's per-message text limit.
const MAX_MESSAGE_CHARS: usize = 4096;

fn tg_err(message: impl Into<String>) -> Error {
    Error::Io(std::io::Error::new(
        std::io::ErrorKind::Other,
        message.into(),
    ))
}

// ---------------------------------------------------------------- transport

/// How the bot talks to Telegram. Implementations return the raw Bot
/// API JSON body for `getUpdates` and must surface API errors
/// (`"ok": false`) as `Err`.
pub trait TelegramTransport {
    /// `getUpdates` long poll: updates with id >= `offset`, waiting up
    /// to `timeout_secs` server-side. Returns the raw JSON response.
    fn get_updates(&self, offset: i64, timeout_secs: u64) -> Result<String>;
    /// `sendMessage` plain text to one chat.
    fn send_message(&self, chat_id: i64, text: &str) -> Result<()>;
}

/// Bot API transport over the system `curl` binary.
pub struct CurlTransport {
    token: String,
    api_base: String,
}

impl std::fmt::Debug for CurlTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print the token.
        f.debug_struct("CurlTransport")
            .field("token", &"***")
            .field("api_base", &self.api_base)
            .finish()
    }
}

impl CurlTransport {
    /// `api_base` may be empty for [`DEFAULT_API_BASE`]; a trailing
    /// slash is trimmed. The token is validated (BotFather tokens are
    /// `<digits>:<letters/digits/-/_>`) so it is safe inside the curl
    /// config and URL.
    pub fn new(token: &str, api_base: &str) -> Result<Self> {
        let token = token.trim();
        if token.is_empty()
            || !token
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, ':' | '-' | '_'))
        {
            return Err(tg_err(
                "telegram: bot token is empty or contains unexpected characters \
                 (expected the token from @BotFather, like 123456:ABC-DEF...)",
            ));
        }
        let api_base = api_base.trim().trim_end_matches('/');
        let api_base = if api_base.is_empty() {
            DEFAULT_API_BASE
        } else {
            api_base
        };
        if !(api_base.starts_with("https://") || api_base.starts_with("http://"))
            || api_base
                .chars()
                .any(|c| c.is_whitespace() || c == '"' || c == '\\' || (c as u32) < 0x20)
        {
            return Err(tg_err(format!(
                "telegram: --api-base {api_base:?} must be an http(s) URL without spaces"
            )));
        }
        Ok(CurlTransport {
            token: token.to_string(),
            api_base: api_base.to_string(),
        })
    }

    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Fail early with a clear message if `curl` is not installed.
    pub fn check_curl(&self) -> Result<()> {
        match Command::new("curl")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
        {
            Ok(status) if status.success() => Ok(()),
            Ok(status) => Err(tg_err(format!(
                "telegram: `curl --version` failed ({status}); a working curl is required"
            ))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(tg_err(
                "telegram: `curl` not found on PATH — install curl (it provides the \
                 HTTPS connection to Telegram; the engine itself has no TLS stack)",
            )),
            Err(e) => Err(tg_err(format!("telegram: could not run curl: {e}"))),
        }
    }

    /// Remove the token from any text that might be shown or logged.
    fn redact(&self, text: &str) -> String {
        if self.token.is_empty() {
            text.to_string()
        } else {
            text.replace(&self.token, "***")
        }
    }

    /// One Bot API call. The URL (which contains the token) and any
    /// request body go to curl via a `-K -` config on stdin, so the
    /// token never appears in the process argument list.
    fn call(
        &self,
        method: &str,
        query: &str,
        json_body: Option<&str>,
        max_time: u64,
    ) -> Result<String> {
        let url = format!("{}/bot{}/{method}{query}", self.api_base, self.token);
        let mut config = String::new();
        config.push_str(&format!("url = {}\n", curl_config_string(&url)));
        config.push_str("silent\nshow-error\n");
        config.push_str(&format!("max-time = {max_time}\n"));
        config.push_str("connect-timeout = 15\n");
        if let Some(body) = json_body {
            config.push_str("request = \"POST\"\n");
            config.push_str(&format!(
                "header = {}\n",
                curl_config_string("Content-Type: application/json")
            ));
            config.push_str(&format!("data = {}\n", curl_config_string(body)));
        }

        let mut child = Command::new("curl")
            .args(["-K", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    tg_err(
                        "telegram: `curl` not found on PATH — install curl (it provides \
                         the HTTPS connection to Telegram)",
                    )
                } else {
                    tg_err(format!("telegram: could not run curl: {e}"))
                }
            })?;
        if let Some(mut stdin) = child.stdin.take() {
            // If curl died early the write fails; the exit status and
            // stderr below carry the real reason.
            let _ = stdin.write_all(config.as_bytes());
        }
        let output = child
            .wait_with_output()
            .map_err(|e| tg_err(format!("telegram: curl did not finish: {e}")))?;
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        if !output.status.success() {
            let stderr = self.redact(String::from_utf8_lossy(&output.stderr).trim());
            let detail = if stderr.is_empty() {
                format!("curl exited with {}", output.status)
            } else {
                stderr
            };
            return Err(tg_err(format!(
                "telegram: {method} request failed: {detail}"
            )));
        }
        check_api_ok(&stdout).map_err(|e| tg_err(self.redact(&e.to_string())))?;
        Ok(stdout)
    }
}

impl TelegramTransport for CurlTransport {
    fn get_updates(&self, offset: i64, timeout_secs: u64) -> Result<String> {
        let query = format!("?offset={offset}&timeout={timeout_secs}");
        // curl must outlive the server-side long poll.
        self.call("getUpdates", &query, None, timeout_secs + 30)
    }

    fn send_message(&self, chat_id: i64, text: &str) -> Result<()> {
        let body = format!("{{\"chat_id\":{chat_id},\"text\":{}}}", json_string(text));
        self.call("sendMessage", "", Some(&body), 30)?;
        Ok(())
    }
}

/// Quote a value for a curl `-K` config file (double-quoted string with
/// backslash escapes).
fn curl_config_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Turn a Bot API body with `"ok": false` into an error carrying the
/// API's `description`. Unparseable bodies are errors too.
fn check_api_ok(body: &str) -> Result<()> {
    let value = formats::parse_json_document(body)
        .map_err(|e| tg_err(format!("telegram: unreadable API response: {e}")))?;
    let Json::Obj(entries) = &value else {
        return Err(tg_err("telegram: API response is not a JSON object"));
    };
    match formats::object_field(entries, "ok") {
        Some(Json::Bool(true)) => Ok(()),
        _ => {
            let description = match formats::object_field(entries, "description") {
                Some(Json::Str(s)) => s.clone(),
                _ => "unknown API error".to_string(),
            };
            let code = match formats::object_field(entries, "error_code") {
                Some(Json::Num(n)) => format!(" (error {})", *n as i64),
                _ => String::new(),
            };
            Err(tg_err(format!("telegram API error{code}: {description}")))
        }
    }
}

// ---------------------------------------------------------------- bot logic

/// A bot bound to one model, with the runnable network built once.
/// Prefer this over the free functions in a loop (they rebuild it).
pub struct TelegramBot {
    runtime: ModelRuntime,
}

impl TelegramBot {
    pub fn new(model: AnyModelFile) -> Result<Self> {
        Ok(TelegramBot {
            runtime: ModelRuntime::new(model)?,
        })
    }

    /// A bot bound to an ensemble bundle: feature values get the
    /// members' averaged prediction (validated/built once here).
    pub fn new_ensemble(model: EnsembleModel) -> Result<Self> {
        Ok(TelegramBot {
            runtime: ModelRuntime::new_ensemble(model)?,
        })
    }

    /// Reply for one Bot API update JSON object, or `None` when there
    /// is nothing to answer (no chat id, non-text message, ...).
    pub fn handle_update_json(&self, update_json: &str) -> Option<(i64, String)> {
        let value = formats::parse_json_document(update_json).ok()?;
        self.handle_update(&value)
    }

    fn handle_update(&self, update: &Json) -> Option<(i64, String)> {
        let Json::Obj(entries) = update else {
            return None;
        };
        let message = ["message", "edited_message"]
            .iter()
            .find_map(|name| formats::object_field(entries, name))?;
        let Json::Obj(message) = message else {
            return None;
        };
        let chat_id = match formats::object_field(message, "chat") {
            Some(Json::Obj(chat)) => match formats::object_field(chat, "id") {
                Some(Json::Num(n)) if n.is_finite() => *n as i64,
                _ => return None,
            },
            _ => return None,
        };
        let text = match formats::object_field(message, "text") {
            Some(Json::Str(s)) => s.trim().to_string(),
            _ => return None, // photo/sticker/etc: stay silent
        };
        Some((chat_id, self.reply(chat_id, &text)))
    }

    fn reply(&self, chat_id: i64, text: &str) -> String {
        if let Some(command) = text.strip_prefix('/') {
            // "/start@MyBot extra" -> "start"
            let name = command
                .split_whitespace()
                .next()
                .unwrap_or("")
                .split('@')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            return match name.as_str() {
                "start" | "help" => self.welcome(),
                _ => format!("နားမလည်ပါ / Unknown command /{name}.\n\n{}", self.welcome()),
            };
        }
        if text.is_empty() {
            return self.welcome();
        }
        match self.runtime.kind() {
            "text" => {
                // Deterministic per chat+question, varied across chats.
                let seed = text.bytes().fold(
                    42u64 ^ (chat_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    |acc, b| acc.wrapping_mul(31).wrapping_add(u64::from(b)),
                );
                match self
                    .runtime
                    .chat(text, CHAT_MAX_TOKENS, CHAT_TEMPERATURE, CHAT_TOP_K, seed)
                {
                    Ok(answer) if !answer.is_empty() => answer,
                    Ok(_) => "(အဖြေ မထွက်ပါ — နောက်တစ်ခါ မေးကြည့်ပါ / \
                               no reply generated, please ask again)"
                        .to_string(),
                    Err((_, message)) => format!("အမှား / Error: {message}"),
                }
            }
            "mlp" | "ensemble" => self.mlp_reply(text),
            _ => "ဒါက ပုံ (image CNN) model ဖြစ်လို့ Telegram ကနေ ပုံ မခွဲခြားနိုင်ပါ။ \
                  `mm-ai-train predict-image` နဲ့ စမ်းပါ။\n\
                  This is an image (CNN) model; photos cannot be classified here. \
                  Use `mm-ai-train predict-image` instead."
                .to_string(),
        }
    }

    fn welcome(&self) -> String {
        match self.runtime.kind() {
            "text" => "မင်္ဂလာပါ! Mm AI Train Engine bot ပါ။\n\
                       မေးခွန်းမေးပါ၊ train ထားတဲ့ model က ဖြေပေးပါမယ်။\n\
                       Hello! Ask a question and the trained model will answer."
                .to_string(),
            "mlp" | "ensemble" => {
                let features = self.runtime.feature_names().unwrap_or(&[]);
                let ensemble_note = match self.runtime.ensemble_members() {
                    Some(members) => format!(
                        "\nEnsemble model ({members} members): အဖြေက member အားလုံးရဲ့ \
                         ပျမ်းမျှပါ / predictions average all {members} members."
                    ),
                    None => String::new(),
                };
                let outputs = self
                    .runtime
                    .class_names()
                    .or_else(|| self.runtime.output_names())
                    .unwrap_or(&[]);
                format!(
                    "မင်္ဂလာပါ! Mm AI Train Engine bot ပါ။\n\
                     Feature {} ခု ({}) ကို ကော်မာ/နေရာခြားပြီး ပို့ပါ။\n\
                     ဥပမာ / Example: {}\n\
                     Hello! Send the {} feature values ({}) separated by commas \
                     or spaces to get a prediction ({}).",
                    features.len(),
                    features.join(", "),
                    vec!["0"; features.len()].join(", "),
                    features.len(),
                    features.join(", "),
                    outputs.join(", "),
                ) + &ensemble_note
            }
            _ => "မင်္ဂလာပါ! Mm AI Train Engine bot ပါ။\n\
                  ဒါက ပုံ (image CNN) model ဖြစ်လို့ Telegram ကနေ မခွဲခြားနိုင်ပါ။ \
                  `mm-ai-train predict-image` နဲ့ စမ်းပါ။\n\
                  Hello! This is an image (CNN) model; use \
                  `mm-ai-train predict-image` instead."
                .to_string(),
        }
    }

    fn mlp_reply(&self, text: &str) -> String {
        let features = self.runtime.feature_names().unwrap_or(&[]);
        let values: Option<Vec<f32>> = text
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|part| !part.is_empty())
            .map(|part| part.parse::<f32>().ok().filter(|v| v.is_finite()))
            .collect();
        let values = match values {
            Some(values) if values.len() == features.len() => values,
            Some(values) => {
                return format!(
                    "Feature {} ခု လိုပါတယ် ({})၊ {} ခု ရပါတယ်။\n\
                     Expected {} values ({}) but got {}. \
                     ဥပမာ / Example: {}",
                    features.len(),
                    features.join(", "),
                    values.len(),
                    features.len(),
                    features.join(", "),
                    values.len(),
                    vec!["0"; features.len()].join(", "),
                )
            }
            None => {
                return format!(
                    "ကိန်းဂဏန်းတွေ ပို့ပါ / Please send numbers only.\n\
                     Feature {} ခု ({}) ကို ကော်မာ/နေရာခြားပြီး ပို့ပါ။\n\
                     Send the {} feature values ({}) separated by commas or spaces. \
                     ဥပမာ / Example: {}",
                    features.len(),
                    features.join(", "),
                    features.len(),
                    features.join(", "),
                    vec!["0"; features.len()].join(", "),
                )
            }
        };
        let ensemble_note = match self.runtime.ensemble_members() {
            Some(members) => format!(" (ensemble of {members} members, averaged)"),
            None => String::new(),
        };
        match self.runtime.predict(&values) {
            Ok(Prediction::Classification {
                class_name,
                probabilities,
                ..
            }) => {
                let prob_str = probabilities
                    .iter()
                    .map(|(name, p)| format!("{name}={p:.4}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "အဖြေ / prediction: {class_name} (probabilities: {prob_str}){ensemble_note}"
                )
            }
            Ok(Prediction::Regression { outputs }) => {
                let pred_str = outputs
                    .iter()
                    .map(|(name, v)| format!("{name}={v:.4}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("အဖြေ / prediction: {pred_str}{ensemble_note}")
            }
            Err((_, message)) => format!("အမှား / Error: {message}"),
        }
    }

    /// One long-poll cycle: fetch updates at `offset`, answer each,
    /// advance `offset` past every handled update. Returns how many
    /// replies were sent. On a send failure the offset stays on the
    /// failed update so a retry does not lose it (earlier updates in
    /// the batch stay consumed).
    pub fn poll_once<T: TelegramTransport>(
        &self,
        transport: &T,
        offset: &mut i64,
    ) -> Result<usize> {
        self.poll_once_with_timeout(transport, offset, POLL_TIMEOUT_SECS)
    }

    pub fn poll_once_with_timeout<T: TelegramTransport>(
        &self,
        transport: &T,
        offset: &mut i64,
        timeout_secs: u64,
    ) -> Result<usize> {
        let body = transport.get_updates(*offset, timeout_secs)?;
        check_api_ok(&body)?;
        let value = formats::parse_json_document(&body)
            .map_err(|e| tg_err(format!("telegram: unreadable getUpdates response: {e}")))?;
        let Json::Obj(entries) = &value else {
            return Err(tg_err("telegram: getUpdates response is not a JSON object"));
        };
        let updates = match formats::object_field(entries, "result") {
            Some(Json::Arr(items)) => items,
            _ => return Err(tg_err("telegram: getUpdates response has no result array")),
        };
        let mut sent = 0;
        for update in updates {
            let update_id = match update {
                Json::Obj(entries) => match formats::object_field(entries, "update_id") {
                    Some(Json::Num(n)) if n.is_finite() => Some(*n as i64),
                    _ => None,
                },
                _ => None,
            };
            if let Some((chat_id, reply)) = self.handle_update(update) {
                for chunk in split_message(&reply) {
                    transport.send_message(chat_id, &chunk)?;
                }
                sent += 1;
            }
            if let Some(id) = update_id {
                *offset = (*offset).max(id + 1);
            }
        }
        Ok(sent)
    }

    /// Long-poll forever (Ctrl-C to stop), backing off 1s -> 30s on
    /// transport errors. An unauthorized token is fatal, not retried.
    pub fn run<T: TelegramTransport>(&self, transport: &T) -> Result<()> {
        let mut offset: i64 = 0;
        let mut backoff = Duration::from_secs(1);
        loop {
            match self.poll_once(transport, &mut offset) {
                Ok(_) => backoff = Duration::from_secs(1),
                Err(e) => {
                    let message = e.to_string();
                    if message.to_ascii_lowercase().contains("unauthorized") {
                        return Err(e);
                    }
                    eprintln!("telegram: {message}; retrying in {}s", backoff.as_secs());
                    std::thread::sleep(backoff);
                    backoff = (backoff * 2).min(Duration::from_secs(30));
                }
            }
        }
    }
}

/// Split a reply into Telegram-sized chunks on char boundaries.
fn split_message(text: &str) -> Vec<String> {
    if text.chars().count() <= MAX_MESSAGE_CHARS {
        return vec![text.to_string()];
    }
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut count = 0;
    for ch in text.chars() {
        if count == MAX_MESSAGE_CHARS {
            chunks.push(std::mem::take(&mut current));
            count = 0;
        }
        current.push(ch);
        count += 1;
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Reply for one update JSON object against `model` (builds the
/// runnable network each call; use [`TelegramBot`] in a loop).
pub fn handle_update_json(model: &AnyModelFile, update_json: &str) -> Option<(i64, String)> {
    // Parse first so a broken model still yields a chat id to answer.
    let value = formats::parse_json_document(update_json).ok()?;
    match TelegramBot::new(model.clone()) {
        Ok(bot) => bot.handle_update(&value),
        Err(e) => {
            // Reuse the parsing path with an empty-ish bot is overkill;
            // extract the chat id directly for the error reply.
            let chat_id = extract_chat_id(&value)?;
            Some((
                chat_id,
                format!("အမှား / Error: model could not be loaded: {e}"),
            ))
        }
    }
}

/// [`handle_update_json`] for an ensemble bundle (builds the member
/// MLPs each call; use [`TelegramBot::new_ensemble`] in a loop).
pub fn handle_update_json_ensemble(
    model: &EnsembleModel,
    update_json: &str,
) -> Option<(i64, String)> {
    let value = formats::parse_json_document(update_json).ok()?;
    match TelegramBot::new_ensemble(model.clone()) {
        Ok(bot) => bot.handle_update(&value),
        Err(e) => {
            let chat_id = extract_chat_id(&value)?;
            Some((
                chat_id,
                format!("အမှား / Error: ensemble model could not be loaded: {e}"),
            ))
        }
    }
}

fn extract_chat_id(update: &Json) -> Option<i64> {
    let Json::Obj(entries) = update else {
        return None;
    };
    let message = ["message", "edited_message"]
        .iter()
        .find_map(|name| formats::object_field(entries, name))?;
    let Json::Obj(message) = message else {
        return None;
    };
    match formats::object_field(message, "chat") {
        Some(Json::Obj(chat)) => match formats::object_field(chat, "id") {
            Some(Json::Num(n)) if n.is_finite() => Some(*n as i64),
            _ => None,
        },
        _ => None,
    }
}

/// One poll cycle against `model` with any transport (builds the
/// runnable network each call; use [`TelegramBot`] in a loop).
pub fn poll_once<T: TelegramTransport>(
    model: &AnyModelFile,
    transport: &T,
    offset: &mut i64,
) -> Result<usize> {
    TelegramBot::new(model.clone())?.poll_once(transport, offset)
}

/// One poll cycle against an ensemble bundle with any transport
/// (builds the member MLPs each call; use
/// [`TelegramBot::new_ensemble`] in a loop).
pub fn poll_once_ensemble<T: TelegramTransport>(
    model: &EnsembleModel,
    transport: &T,
    offset: &mut i64,
) -> Result<usize> {
    TelegramBot::new_ensemble(model.clone())?.poll_once(transport, offset)
}

/// Run the Telegram bot for `model` until Ctrl-C. `api_base` may be
/// empty for [`DEFAULT_API_BASE`] or point at a local Bot API server.
/// Requires the system `curl` binary for HTTPS.
pub fn run_bot(model: AnyModelFile, token: &str, api_base: &str) -> Result<()> {
    run_bot_with(TelegramBot::new(model)?, token, api_base)
}

/// Run the Telegram bot for an ensemble bundle until Ctrl-C (same
/// token/`api_base`/curl rules as [`run_bot`]); feature values get
/// the members' averaged prediction.
pub fn run_bot_ensemble(model: EnsembleModel, token: &str, api_base: &str) -> Result<()> {
    run_bot_with(TelegramBot::new_ensemble(model)?, token, api_base)
}

fn run_bot_with(bot: TelegramBot, token: &str, api_base: &str) -> Result<()> {
    let transport = CurlTransport::new(token, api_base)?;
    transport.check_curl()?;
    println!("Mm AI Train Engine Telegram bot");
    println!(
        "မင်္ဂလာပါ! Bot စတင်ပါပြီ — Telegram မှာ /start ပို့ပါ။ (api base: {}, Ctrl-C to stop)",
        transport.api_base()
    );
    bot.run(&transport)
}
