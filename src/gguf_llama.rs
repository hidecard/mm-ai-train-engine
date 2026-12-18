//! llama-architecture GGUF export/import for a natively llama-shaped
//! model (RMSNorm, RoPE, SwiGLU, no biases — the model core lives
//! outside this module; this is only the GGUF layer).
//!
//! This is deliberately separate from [`crate::gguf`]'s `mmte-gpt`
//! export: relabelling a GPT model `llama` would compute garbage (see
//! `docs/en/09-llama-gguf.md`), while a model trained in the llama
//! shape exports by pure rename/copy through here.
//!
//! # Tensor convention (input and output of this module)
//!
//! Tensors are [`Param`]s (name, row-major shape, f32 data) using this
//! engine's convention, the same one `gpt.rs` uses:
//!
//! - matrices are `[in, out]` (`y = x @ W`),
//! - `token_embd.weight` is `[vocab, d_model]` (a lookup table),
//! - norm weights are `[d_model]`,
//! - `output.weight` is `[d_model, vocab]`, and may be **omitted**
//!   for tied embeddings (llama.cpp then reuses `token_embd.weight`).
//!
//! On disk, ggml stores dims as `ne` with `ne[0]` fastest-varying.
//! For a matrix ggml expects `ne = [in, out]` with the `in` index
//! contiguous, i.e. the transpose of our row-major `[in, out]` bytes.
//! This module transposes matrix data on write and transposes it back
//! on read, so the file's `ne` values are exactly llama.cpp's
//! (`attn_q` `ne=[d, q_dim]`, `attn_k` `ne=[d, kv_dim]`,
//! `ffn_down` `ne=[ffn_dim, d]`, `token_embd`/`output`
//! `ne=[d, vocab]`, norms `ne=[d]`) and round-trips through this
//! module are bit-identical. [`llama_tensor_specs`] lists the exact
//! expected names/shapes in engine convention.
//!
//! # Metadata written
//!
//! `general.architecture="llama"`, `general.name`,
//! `general.file_type` (0 = F32, 2 = mostly Q4_0, 7 = mostly Q8_0;
//! computed from what was actually quantized),
//! `general.quantization_version=2` when quantized,
//! `llama.context_length`, `llama.embedding_length`,
//! `llama.block_count`, `llama.feed_forward_length`,
//! `llama.attention.head_count`, `llama.attention.head_count_kv`,
//! `llama.attention.layer_norm_rms_epsilon` (f32),
//! `llama.rope.freq_base` (f32), `llama.rope.dimension_count`
//! (= head_dim), `llama.vocab_size`, plus the tokenizer keys below.
//! `general.alignment=32` is added by the container writer, and
//! `mmte.quantization` when tensors were quantized (unknown keys are
//! ignored by llama.cpp).
//!
//! Quantization reuses the ggml Q8_0/Q4_0 block codecs from
//! [`crate::gguf`], but only 2-D tensors whose contiguous ggml
//! dimension (`ne[0]`, the matrix input width / `d_model` for the
//! embedding) is a multiple of 32 are quantized. 1-D norm weights
//! always stay F32, matching llama.cpp's own quantizer; a quantized
//! norm weight is not something its RMSNorm graph is built for.
//!
//! # Tokenizer mapping (byte-level BPE -> ggml `gpt2` BPE)
//!
//! Our tokenizer (ids 0..=255 raw bytes, 256 `<eos>`, 257+ BPE
//! merges, no BOS) is written as:
//!
//! - `tokenizer.ggml.model = "gpt2"` — ggml's byte-level BPE vocab
//!   type. (`"llama"` would mean SentencePiece unigram scores; merge
//!   ranks are not unigram scores, so that would be wrong.)
//! - `tokenizer.ggml.pre = "gpt-2"` — the GPT-2 pre-tokenizer regex,
//!   the closest of llama.cpp's fixed built-in list for byte BPE.
//! - `tokenizer.ggml.tokens`: one string per id. Byte tokens and
//!   merged tokens are encoded with the GPT-2 byte-to-unicode
//!   alphabet ([`gpt2_byte_to_unicode`]): printable bytes map to
//!   themselves, the rest to codepoints 256+ in order, so every token
//!   string is valid UTF-8 even when the token is half of a Myanmar
//!   character. Id 256 is the literal `"<eos>"`.
//! - `tokenizer.ggml.merges`: `"A B"` strings (same alphabet) in rank
//!   order; merge `i` creates token `257 + i`.
//! - `tokenizer.ggml.token_type`: **i32** array, 1 (NORMAL) for byte
//!   and merged tokens, 3 (CONTROL) for `<eos>`.
//! - `tokenizer.ggml.eos_token_id = 256`,
//!   `tokenizer.ggml.unknown_token_id = 256` (byte BPE has no unknown
//!   token; this only satisfies loaders that want a valid id),
//!   `tokenizer.ggml.bos_token_id = 256` with
//!   `tokenizer.ggml.add_bos_token = false` and
//!   `tokenizer.ggml.add_eos_token = false` (we have no BOS token;
//!   pointing BOS at `<eos>` and disabling insertion matches how this
//!   engine encodes prompts).
//!
//! ## Tokenizer risks (read before claiming llama.cpp parity)
//!
//! 1. **Pre-tokenizer mismatch.** Our training-time chunking (leading
//!    whitespace + non-whitespace run, 32-byte cap) is not the GPT-2
//!    regex: `hello,world` is one chunk for us, three pieces under
//!    GPT-2; `don't` and digit runs also split differently. Where
//!    chunking differs, llama.cpp encodes the same text to different
//!    ids than training used — weights right, inputs different. Some
//!    merged tokens may also be unreachable under the finer GPT-2
//!    splits (harmless for decoding). Full parity requires training
//!    with a GPT-2-regex pre-tokenizer, which is a tokenizer/model
//!    decision, not something this export layer can fix.
//! 2. **BOS.** A runner that force-prepends BOS despite
//!    `add_bos_token=false` will prepend id 256 (`<eos>`). That is a
//!    token the model has seen as a separator, but it still changes
//!    the prompt.
//! 3. **Not yet verified against a llama.cpp binary** (none was
//!    available in the development environment). The layout follows
//!    the documented GGUF/llama.cpp conventions and round-trips
//!    through this engine; the claim "llama.cpp runs it and greedy
//!    output matches token-for-token" still needs a real binary.
//!    RoPE pairing is part of that check: this export assumes the
//!    model was trained with ggml's adjacent-pair RoPE convention
//!    (no Q/K row permutation, unlike HF Llama converters).
//!
//! # Import
//!
//! [`llama_from_gguf`] parses a `llama`-architecture file (ours or a
//! foreign one) back into config + tensors (engine convention) + raw
//! tokenizer data, validating the full expected tensor set against
//! the metadata: missing, extra, duplicated or wrongly-shaped tensors
//! are one clear error listing every problem, never silently dropped
//! weights. Q4_0/Q8_0 tensors are dequantized by the container
//! reader. Foreign defaults follow llama.cpp: absent
//! `head_count_kv` means `head_count`, absent `rope.freq_base` means
//! 10000, absent `rope.dimension_count` means head_dim; a
//! `dimension_count`/`key_length`/`value_length` different from
//! head_dim (partial RoPE / wider heads) and RoPE scaling are
//! rejected as unsupported rather than approximated.
//! [`LlamaTokenizerData::to_tokenizer`] converts the raw tokenizer
//! back to this engine's [`Tokenizer`] when — and only when — it is
//! exactly our byte-BPE layout; a SentencePiece or foreign BPE vocab
//! is a clear error there, while its tensors/config still parse.

use std::collections::HashMap;
use std::path::Path;

use crate::checkpoint::create_parent_dirs;
use crate::error::{Error, Result};
use crate::gguf::{
    architecture, llama_compat_report, parse_gguf_bytes, read_gguf, text_from_gguf,
    write_gguf_bytes_quantized_where, GgufFile, LlamaBlocker, LlamaCompatReport, MetaValue,
    Quantization,
};
use crate::nn::Param;
use crate::tokenizer::{Tokenizer, BASE_VOCAB, EOS_ID};

/// ggml token-type values written to `tokenizer.ggml.token_type`.
const TOKEN_TYPE_NORMAL: i32 = 1;
const TOKEN_TYPE_CONTROL: i32 = 3;

/// Configuration of a llama-shaped model, as GGUF metadata needs it.
///
/// `head_dim` is derived (`d_model / n_head`) and must be even (RoPE
/// rotates dimension pairs); `n_head` must be a multiple of
/// `n_kv_head` (GQA; equal values are plain MHA).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LlamaGgufConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub context_length: usize,
    pub ffn_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
}

impl LlamaGgufConfig {
    pub fn head_dim(&self) -> usize {
        self.d_model.checked_div(self.n_head).unwrap_or(0)
    }
    /// Query projection output width (`n_head * head_dim` = `d_model`).
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim()
    }
    /// Key/value projection output width (`n_kv_head * head_dim`).
    pub fn kv_dim(&self) -> usize {
        self.n_kv_head * self.head_dim()
    }

    pub fn validate(&self) -> Result<()> {
        let err = |msg: String| Err(Error::Checkpoint(format!("gguf-llama: {msg}")));
        for (name, value) in [
            ("vocab_size", self.vocab_size),
            ("d_model", self.d_model),
            ("n_layer", self.n_layer),
            ("n_head", self.n_head),
            ("n_kv_head", self.n_kv_head),
            ("context_length", self.context_length),
            ("ffn_dim", self.ffn_dim),
        ] {
            if value == 0 {
                return err(format!("{name} must be at least 1"));
            }
            if value > u32::MAX as usize {
                return err(format!("{name} {value} does not fit GGUF u32 metadata"));
            }
        }
        if self.vocab_size < BASE_VOCAB {
            return err(format!(
                "vocab_size must be at least {BASE_VOCAB} (256 bytes + <eos>), got {}",
                self.vocab_size
            ));
        }
        if self.d_model % self.n_head != 0 {
            return err(format!(
                "d_model {} is not divisible by n_head {}",
                self.d_model, self.n_head
            ));
        }
        if self.head_dim() < 2 || self.head_dim() % 2 != 0 {
            return err(format!(
                "head_dim {} (d_model {} / n_head {}) must be even and at least 2 for RoPE",
                self.head_dim(),
                self.d_model,
                self.n_head
            ));
        }
        if self.n_kv_head > self.n_head || self.n_head % self.n_kv_head != 0 {
            return err(format!(
                "n_kv_head {} must divide n_head {} (GQA)",
                self.n_kv_head, self.n_head
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return err(format!(
                "rope_theta must be finite and positive, got {}",
                self.rope_theta
            ));
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return err(format!(
                "rms_eps must be finite and positive, got {}",
                self.rms_eps
            ));
        }
        Ok(())
    }
}

/// Options for [`llama_gguf_bytes`] / [`save_llama_gguf`].
#[derive(Debug, Clone)]
pub struct LlamaExportOptions {
    /// `general.name` display name.
    pub name: String,
    /// Tensor storage: F32 (default, lossless), Q8_0 or Q4_0.
    pub quantization: Quantization,
    /// Optional `mmte.final_loss` extra key (same pattern as the
    /// mmte-gpt GGUF): training metadata for `inspect`. Unknown keys
    /// are ignored by llama.cpp, and a requantize elsewhere may drop
    /// them, so readers must not require them.
    pub final_loss: Option<f64>,
    /// Optional `mmte.train_tokens` extra key; see `final_loss`.
    pub train_tokens: Option<usize>,
}

impl Default for LlamaExportOptions {
    fn default() -> Self {
        Self {
            name: "mm-ai-train-engine llama model".into(),
            quantization: Quantization::F32,
            final_loss: None,
            train_tokens: None,
        }
    }
}

/// Raw tokenizer metadata of a parsed llama GGUF file.
#[derive(Debug, Clone, PartialEq)]
pub struct LlamaTokenizerData {
    /// `tokenizer.ggml.model` (`"gpt2"`, `"llama"`, ...).
    pub model: String,
    /// `tokenizer.ggml.pre`, if present.
    pub pre: Option<String>,
    /// `tokenizer.ggml.tokens`, one string per token id.
    pub tokens: Vec<String>,
    /// `tokenizer.ggml.token_type` (empty if the file omitted it).
    pub token_types: Vec<i32>,
    /// BPE merges resolved to token-id pairs, in rank order.
    pub merges: Vec<(usize, usize)>,
    pub bos_token_id: Option<usize>,
    pub eos_token_id: Option<usize>,
    pub add_bos_token: Option<bool>,
    pub add_eos_token: Option<bool>,
}

impl LlamaTokenizerData {
    /// Convert to this engine's byte-BPE [`Tokenizer`]. Succeeds only
    /// for exactly our layout (`gpt2` model, ids 0..=255 the raw
    /// bytes in GPT-2 alphabet form, 256 `<eos>`, merges creating
    /// 257+ in order); anything else is a clear error, because
    /// silently reinterpreting a foreign vocab would tokenize text
    /// differently from what the weights were trained with.
    pub fn to_tokenizer(&self) -> Result<Tokenizer> {
        let err = |msg: String| Err(Error::Checkpoint(format!("gguf-llama tokenizer: {msg}")));
        if self.model != "gpt2" {
            return err(format!(
                "tokenizer.ggml.model is {:?}, not \"gpt2\" byte-level BPE; \
                 it cannot be represented as an mmte tokenizer",
                self.model
            ));
        }
        if self.tokens.len() < BASE_VOCAB {
            return err(format!(
                "vocab has {} tokens, fewer than the {BASE_VOCAB} byte+<eos> base",
                self.tokens.len()
            ));
        }
        for (byte, token) in self.tokens.iter().take(256).enumerate() {
            let expected = gpt2_byte_to_unicode(byte as u8).to_string();
            if *token != expected {
                return err(format!(
                    "token {byte} is {token:?}, expected the raw-byte token {expected:?}; \
                     this is not the mmte byte-BPE layout"
                ));
            }
        }
        if self.tokens[EOS_ID] != "<eos>" {
            return err(format!(
                "token {EOS_ID} is {:?}, expected \"<eos>\"",
                self.tokens[EOS_ID]
            ));
        }
        if let Some(eos) = self.eos_token_id {
            if eos != EOS_ID {
                return err(format!(
                    "eos_token_id is {eos}, expected {EOS_ID} in the mmte layout"
                ));
            }
        }
        if self.merges.len() != self.tokens.len() - BASE_VOCAB {
            return err(format!(
                "vocab has {} tokens but {} merges; the mmte layout needs exactly \
                 vocab - {BASE_VOCAB} merges (no reserved/padding tokens)",
                self.tokens.len(),
                self.merges.len()
            ));
        }
        // Each merge must actually create the token string at its id,
        // otherwise the merge list and the token list disagree.
        let token_bytes: Vec<Option<Vec<u8>>> = self
            .tokens
            .iter()
            .map(|t| gpt2_unicode_to_bytes(t))
            .collect();
        for (i, &(a, b)) in self.merges.iter().enumerate() {
            let new_id = BASE_VOCAB + i;
            if a >= new_id || b >= new_id {
                return err(format!(
                    "merge {i} references token ({a}, {b}) not defined before id {new_id}"
                ));
            }
            let (Some(left), Some(right), Some(joined)) = (
                token_bytes.get(a).and_then(|v| v.as_ref()),
                token_bytes.get(b).and_then(|v| v.as_ref()),
                token_bytes.get(new_id).and_then(|v| v.as_ref()),
            ) else {
                return err(format!(
                    "merge {i} involves a token outside the GPT-2 byte alphabet"
                ));
            };
            let mut expected = left.clone();
            expected.extend_from_slice(right);
            if &expected != joined {
                return err(format!(
                    "merge {i} ({a}, {b}) does not produce token {new_id} {:?}",
                    self.tokens[new_id]
                ));
            }
        }
        Tokenizer::from_merges(self.merges.clone())
    }
}

/// A parsed llama-architecture GGUF model: config, tensors in engine
/// convention (see module docs), and raw tokenizer data.
#[derive(Debug, Clone)]
pub struct LlamaGgufModel {
    pub config: LlamaGgufConfig,
    pub tensors: Vec<Param>,
    pub tokenizer: LlamaTokenizerData,
    /// True when `output.weight` was absent (tied embeddings).
    pub tied_output: bool,
    /// `mmte.final_loss` extra key, when present (absent on files
    /// written or requantized by other tools).
    pub final_loss: Option<f64>,
    /// `mmte.train_tokens` extra key, when present.
    pub train_tokens: Option<usize>,
}

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(fail(msg))
}

fn fail(msg: impl Into<String>) -> Error {
    Error::Checkpoint(format!("gguf-llama: {}", msg.into()))
}

/// Expected tensors for `config` in canonical file order, engine
/// convention shapes. `output.weight` is included only when
/// `tied_output` is false.
pub fn llama_tensor_specs(
    config: &LlamaGgufConfig,
    tied_output: bool,
) -> Vec<(String, Vec<usize>)> {
    let d = config.d_model;
    let mut specs = vec![("token_embd.weight".to_string(), vec![config.vocab_size, d])];
    for layer in 0..config.n_layer {
        let p = format!("blk.{layer}");
        specs.push((format!("{p}.attn_norm.weight"), vec![d]));
        specs.push((format!("{p}.attn_q.weight"), vec![d, config.q_dim()]));
        specs.push((format!("{p}.attn_k.weight"), vec![d, config.kv_dim()]));
        specs.push((format!("{p}.attn_v.weight"), vec![d, config.kv_dim()]));
        specs.push((format!("{p}.attn_output.weight"), vec![config.q_dim(), d]));
        specs.push((format!("{p}.ffn_norm.weight"), vec![d]));
        specs.push((format!("{p}.ffn_gate.weight"), vec![d, config.ffn_dim]));
        specs.push((format!("{p}.ffn_up.weight"), vec![d, config.ffn_dim]));
        specs.push((format!("{p}.ffn_down.weight"), vec![config.ffn_dim, d]));
    }
    specs.push(("output_norm.weight".to_string(), vec![d]));
    if !tied_output {
        specs.push(("output.weight".to_string(), vec![d, config.vocab_size]));
    }
    specs
}

/// GPT-2 byte-to-unicode alphabet: printable bytes map to themselves,
/// the remaining 68 bytes map to codepoints 256, 257, ... in byte
/// order. This is what makes arbitrary byte-string tokens valid
/// UTF-8 GGUF strings.
pub fn gpt2_byte_to_unicode(byte: u8) -> char {
    let b = byte as u32;
    let printable = (0x21..=0x7e).contains(&b) // ! .. ~
        || (0xa1..=0xac).contains(&b) // ¡ .. ¬
        || (0xae..=0xff).contains(&b); // ® .. ÿ
    if printable {
        char::from_u32(b).expect("printable byte is a valid char")
    } else {
        // Count non-printable bytes below this one.
        let rank = (0..b)
            .filter(|&x| {
                !((0x21..=0x7e).contains(&x)
                    || (0xa1..=0xac).contains(&x)
                    || (0xae..=0xff).contains(&x))
            })
            .count() as u32;
        char::from_u32(256 + rank).expect("mapped codepoint is valid")
    }
}

/// Inverse of [`gpt2_byte_to_unicode`] for a whole token string.
/// `None` if any char is outside the alphabet (e.g. a SentencePiece
/// piece with raw non-ASCII text). Printable ASCII such as `<eos>`
/// is in the alphabet; special tokens are distinguished by
/// `token_type` and exact string, not by this function.
pub fn gpt2_unicode_to_bytes(text: &str) -> Option<Vec<u8>> {
    // Build the inverse table once per call; vocab sizes here are
    // small and this keeps the mapping definition in one place.
    let mut inverse: HashMap<char, u8> = HashMap::with_capacity(256);
    for byte in 0..=255u8 {
        inverse.insert(gpt2_byte_to_unicode(byte), byte);
    }
    text.chars().map(|c| inverse.get(&c).copied()).collect()
}

fn bytes_to_gpt2_string(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| gpt2_byte_to_unicode(b)).collect()
}

/// Transpose a 2-D row-major tensor's data (`[r, c]` -> `[c, r]`).
fn transposed(param: &Param) -> Result<Param> {
    debug_assert_eq!(param.shape.len(), 2);
    let (rows, cols) = (param.shape[0], param.shape[1]);
    let mut data = vec![0.0f32; param.data.len()];
    for r in 0..rows {
        for c in 0..cols {
            data[c * rows + r] = param.data[r * cols + c];
        }
    }
    Param::new(param.name.clone(), vec![cols, rows], data)
}

/// Engine convention -> on-disk convention: matrices transpose so the
/// container writer's reversed dims become ggml `ne = [in, out]` with
/// `in` contiguous. The embedding table and 1-D norms pass through.
fn to_disk(param: &Param) -> Result<Param> {
    if param.shape.len() == 2 && param.name != "token_embd.weight" {
        transposed(param)
    } else {
        Ok(param.clone())
    }
}

/// On-disk convention (as [`parse_gguf_bytes`] returns it: shape =
/// reversed `ne`) -> engine convention. Same transform as
/// [`to_disk`]; transposing twice is the identity.
fn from_disk(param: &Param) -> Result<Param> {
    to_disk(param)
}

/// Serialize a llama-shaped model as GGUF v3 bytes with
/// `general.architecture = "llama"`.
///
/// `tensors` must be exactly the set from [`llama_tensor_specs`]
/// (`output.weight` optional = tied), in any order, engine
/// convention shapes; `tokenizer.vocab_size()` must equal
/// `config.vocab_size`. Missing/extra/duplicate/wrongly-shaped or
/// non-finite tensors are errors listing every problem.
pub fn llama_gguf_bytes(
    config: &LlamaGgufConfig,
    tensors: &[Param],
    tokenizer: &Tokenizer,
    options: &LlamaExportOptions,
) -> Result<Vec<u8>> {
    config.validate()?;
    if tokenizer.vocab_size() != config.vocab_size {
        return err(format!(
            "tokenizer vocab {} != config vocab_size {}",
            tokenizer.vocab_size(),
            config.vocab_size
        ));
    }

    // Validate the tensor set against the spec (output optional).
    let specs = llama_tensor_specs(config, false);
    let mut by_name: HashMap<&str, &Param> = HashMap::with_capacity(tensors.len());
    let mut problems: Vec<String> = Vec::new();
    for tensor in tensors {
        if by_name.insert(tensor.name.as_str(), tensor).is_some() {
            problems.push(format!("duplicate tensor {:?}", tensor.name));
        }
        if tensor.data.iter().any(|v| !v.is_finite()) {
            problems.push(format!(
                "tensor {:?} contains non-finite values",
                tensor.name
            ));
        }
    }
    for (name, shape) in &specs {
        match by_name.get(name.as_str()) {
            None if name != "output.weight" => {
                problems.push(format!("missing tensor {name:?} shape {shape:?}"))
            }
            Some(tensor) if &tensor.shape != shape => problems.push(format!(
                "tensor {name:?} has shape {:?}, expected {shape:?} (engine [in, out] convention)",
                tensor.shape
            )),
            _ => {}
        }
    }
    for tensor in tensors {
        if !specs.iter().any(|(name, _)| name == &tensor.name) {
            problems.push(format!(
                "unexpected tensor {:?} (not part of the llama architecture; biases and position embeddings have no slot)",
                tensor.name
            ));
        }
    }
    if !problems.is_empty() {
        return err(problems.join("; "));
    }

    // Canonical order, converted to on-disk layout.
    let mut disk_tensors: Vec<Param> = Vec::with_capacity(specs.len());
    for (name, _) in &specs {
        if let Some(tensor) = by_name.get(name.as_str()) {
            disk_tensors.push(to_disk(tensor)?);
        }
    }

    // Tokenizer strings (GPT-2 byte alphabet; see module docs).
    let mut tokens: Vec<String> = Vec::with_capacity(config.vocab_size);
    let mut token_types: Vec<i32> = Vec::with_capacity(config.vocab_size);
    let mut seen: HashMap<String, usize> = HashMap::with_capacity(config.vocab_size);
    for id in 0..config.vocab_size {
        let token = if id == EOS_ID {
            "<eos>".to_string()
        } else {
            bytes_to_gpt2_string(&tokenizer.decode_bytes(&[id])?)
        };
        if let Some(&first) = seen.get(&token) {
            return err(format!(
                "token ids {first} and {id} have the same byte string {token:?}; \
                 ggml BPE vocab lookup by string would be ambiguous"
            ));
        }
        seen.insert(token.clone(), id);
        tokens.push(token);
        token_types.push(if id == EOS_ID {
            TOKEN_TYPE_CONTROL
        } else {
            TOKEN_TYPE_NORMAL
        });
    }
    let merges: Vec<String> = tokenizer
        .merges()
        .iter()
        .map(|&(a, b)| {
            Ok(format!(
                "{} {}",
                bytes_to_gpt2_string(&tokenizer.decode_bytes(&[a])?),
                bytes_to_gpt2_string(&tokenizer.decode_bytes(&[b])?)
            ))
        })
        .collect::<Result<Vec<_>>>()?;

    // general.file_type from what will actually be quantized.
    let quantizable = |t: &Param| t.shape.len() == 2 && t.shape[1] % 32 == 0 && t.data.len() >= 32;
    let any_quantized =
        options.quantization != Quantization::F32 && disk_tensors.iter().any(quantizable);
    let file_type: u32 = if !any_quantized {
        0
    } else {
        match options.quantization {
            Quantization::Q4_0 => 2,
            Quantization::Q8_0 => 7,
            Quantization::F32 => 0,
        }
    };

    let u32_meta = |key: &str, value: usize| (key.to_string(), MetaValue::U32(value as u32));
    let str_meta = |key: &str, value: &str| (key.to_string(), MetaValue::Str(value.to_string()));
    let mut metadata: Vec<(String, MetaValue)> = vec![
        str_meta("general.architecture", "llama"),
        str_meta("general.name", &options.name),
        ("general.file_type".into(), MetaValue::U32(file_type)),
    ];
    if any_quantized {
        metadata.push(("general.quantization_version".into(), MetaValue::U32(2)));
    }
    metadata.extend([
        u32_meta("llama.context_length", config.context_length),
        u32_meta("llama.embedding_length", config.d_model),
        u32_meta("llama.block_count", config.n_layer),
        u32_meta("llama.feed_forward_length", config.ffn_dim),
        u32_meta("llama.attention.head_count", config.n_head),
        u32_meta("llama.attention.head_count_kv", config.n_kv_head),
        (
            "llama.attention.layer_norm_rms_epsilon".into(),
            MetaValue::F32(config.rms_eps),
        ),
        (
            "llama.rope.freq_base".into(),
            MetaValue::F32(config.rope_theta),
        ),
        u32_meta("llama.rope.dimension_count", config.head_dim()),
        u32_meta("llama.vocab_size", config.vocab_size),
        str_meta("tokenizer.ggml.model", "gpt2"),
        str_meta("tokenizer.ggml.pre", "gpt-2"),
        ("tokenizer.ggml.tokens".into(), MetaValue::ArrayStr(tokens)),
        (
            "tokenizer.ggml.token_type".into(),
            MetaValue::ArrayI32(token_types),
        ),
        ("tokenizer.ggml.merges".into(), MetaValue::ArrayStr(merges)),
        u32_meta("tokenizer.ggml.bos_token_id", EOS_ID),
        u32_meta("tokenizer.ggml.eos_token_id", EOS_ID),
        u32_meta("tokenizer.ggml.unknown_token_id", EOS_ID),
        (
            "tokenizer.ggml.add_bos_token".into(),
            MetaValue::Bool(false),
        ),
        (
            "tokenizer.ggml.add_eos_token".into(),
            MetaValue::Bool(false),
        ),
    ]);
    if let Some(final_loss) = options.final_loss {
        if !final_loss.is_finite() {
            return err(format!("final_loss must be finite, got {final_loss}"));
        }
        metadata.push(("mmte.final_loss".into(), MetaValue::F64(final_loss)));
    }
    if let Some(train_tokens) = options.train_tokens {
        if train_tokens > u32::MAX as usize {
            return err(format!(
                "train_tokens {train_tokens} does not fit GGUF u32 metadata"
            ));
        }
        metadata.push(u32_meta("mmte.train_tokens", train_tokens));
    }

    write_gguf_bytes_quantized_where(&metadata, &disk_tensors, options.quantization, quantizable)
}

/// Write a llama-architecture GGUF file (parent dirs created).
pub fn save_llama_gguf(
    path: impl AsRef<Path>,
    config: &LlamaGgufConfig,
    tensors: &[Param],
    tokenizer: &Tokenizer,
    options: &LlamaExportOptions,
) -> Result<()> {
    let bytes = llama_gguf_bytes(config, tensors, tokenizer, options)?;
    create_parent_dirs(path.as_ref())?;
    std::fs::write(path, bytes)?;
    Ok(())
}

fn meta_u32(file: &GgufFile, key: &str) -> Option<usize> {
    file.metadata
        .get(key)
        .and_then(|v| v.as_u32())
        .map(|v| v as usize)
}
fn meta_f32(file: &GgufFile, key: &str) -> Option<f32> {
    file.metadata
        .get(key)
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
}
fn require_meta_u32(file: &GgufFile, key: &str) -> Result<usize> {
    meta_u32(file, key).ok_or_else(|| {
        Error::Checkpoint(format!(
            "gguf-llama: missing or non-integer metadata {key:?}"
        ))
    })
}

/// Parse a `llama`-architecture GGUF file into config + tensors
/// (engine convention) + raw tokenizer data. See module docs for
/// validation and foreign-file defaults.
pub fn llama_from_gguf(file: &GgufFile) -> Result<LlamaGgufModel> {
    match architecture(file) {
        Some("llama") => {}
        Some(other) => return err(format!("general.architecture is {other:?}, not \"llama\"")),
        None => return err("missing general.architecture metadata"),
    }

    // Config (vocab comes from the embedding table, cross-checked
    // against llama.vocab_size / tokenizer tokens below).
    let d_model = require_meta_u32(file, "llama.embedding_length")?;
    let n_head = require_meta_u32(file, "llama.attention.head_count")?;
    let rms_eps = meta_f32(file, "llama.attention.layer_norm_rms_epsilon").ok_or_else(|| {
        Error::Checkpoint(
            "gguf-llama: missing metadata \"llama.attention.layer_norm_rms_epsilon\"".into(),
        )
    })?;
    let token_embd = file
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .ok_or_else(|| fail("missing tensor \"token_embd.weight\""))?;
    if token_embd.shape.len() != 2 || token_embd.shape[1] != d_model {
        return err(format!(
            "tensor \"token_embd.weight\" has shape {:?}, expected [vocab, {d_model}]",
            token_embd.shape
        ));
    }
    let vocab_size = token_embd.shape[0];
    if let Some(declared) = meta_u32(file, "llama.vocab_size") {
        if declared != vocab_size {
            return err(format!(
                "llama.vocab_size {declared} != token_embd.weight rows {vocab_size}"
            ));
        }
    }
    let config = LlamaGgufConfig {
        vocab_size,
        d_model,
        n_layer: require_meta_u32(file, "llama.block_count")?,
        n_head,
        n_kv_head: meta_u32(file, "llama.attention.head_count_kv").unwrap_or(n_head),
        context_length: require_meta_u32(file, "llama.context_length")?,
        ffn_dim: require_meta_u32(file, "llama.feed_forward_length")?,
        rope_theta: meta_f32(file, "llama.rope.freq_base").unwrap_or(10_000.0),
        rms_eps,
    };
    config.validate()?;

    // Unsupported llama variants: reject, don't approximate.
    if let Some(dim) = meta_u32(file, "llama.rope.dimension_count") {
        if dim != config.head_dim() {
            return err(format!(
                "llama.rope.dimension_count {dim} != head_dim {} (partial RoPE is unsupported)",
                config.head_dim()
            ));
        }
    }
    for key in ["llama.attention.key_length", "llama.attention.value_length"] {
        if let Some(len) = meta_u32(file, key) {
            if len != config.head_dim() {
                return err(format!(
                    "{key} {len} != head_dim {} (unsupported head width)",
                    config.head_dim()
                ));
            }
        }
    }
    if let Some(scaling) = file
        .metadata
        .get("llama.rope.scaling.type")
        .and_then(|v| v.as_str())
    {
        if scaling != "none" {
            return err(format!(
                "llama.rope.scaling.type {scaling:?} is unsupported (no RoPE scaling)"
            ));
        }
    }

    // Tensor set validation against the spec, in on-disk shapes
    // (parsed shape = reversed ggml ne = [out, in] for matrices).
    let specs = llama_tensor_specs(&config, false);
    let disk_shape = |name: &str, shape: &[usize]| -> Vec<usize> {
        if shape.len() == 2 && name != "token_embd.weight" {
            vec![shape[1], shape[0]]
        } else {
            shape.to_vec()
        }
    };
    let mut by_name: HashMap<&str, &Param> = HashMap::with_capacity(file.tensors.len());
    let mut problems: Vec<String> = Vec::new();
    for tensor in &file.tensors {
        if by_name.insert(tensor.name.as_str(), tensor).is_some() {
            problems.push(format!("duplicate tensor {:?}", tensor.name));
        }
    }
    for (name, shape) in &specs {
        match by_name.get(name.as_str()) {
            None if name != "output.weight" => problems.push(format!("missing tensor {name:?}")),
            Some(tensor) if tensor.shape != disk_shape(name, shape) => problems.push(format!(
                "tensor {name:?} has ggml dims {:?} (parsed shape {:?}), expected ne {:?}",
                disk_shape(name, &tensor.shape),
                tensor.shape,
                {
                    let mut ne = disk_shape(name, shape);
                    ne.reverse();
                    ne
                }
            )),
            _ => {}
        }
    }
    for tensor in &file.tensors {
        if !specs.iter().any(|(name, _)| name == &tensor.name) {
            problems.push(format!(
                "unexpected tensor {:?} (unsupported in this llama subset; \
                 refusing to silently drop weights)",
                tensor.name
            ));
        }
    }
    if !problems.is_empty() {
        return err(problems.join("; "));
    }
    let tied_output = !by_name.contains_key("output.weight");
    let mut tensors: Vec<Param> = Vec::with_capacity(specs.len());
    for (name, _) in &specs {
        if let Some(tensor) = by_name.get(name.as_str()) {
            tensors.push(from_disk(tensor)?);
        }
    }

    // Tokenizer metadata.
    let model = file
        .metadata
        .get("tokenizer.ggml.model")
        .and_then(|v| v.as_str())
        .ok_or_else(|| fail("missing tokenizer.ggml.model metadata"))?
        .to_string();
    let tokens = file
        .metadata
        .get("tokenizer.ggml.tokens")
        .and_then(|v| v.as_str_array())
        .ok_or_else(|| fail("missing tokenizer.ggml.tokens metadata"))?
        .to_vec();
    if tokens.len() != vocab_size {
        return err(format!(
            "tokenizer.ggml.tokens has {} entries, vocab_size is {vocab_size}",
            tokens.len()
        ));
    }
    let token_types = match file.metadata.get("tokenizer.ggml.token_type") {
        Some(value) => {
            let types = value
                .as_i32_array()
                .ok_or_else(|| fail("tokenizer.ggml.token_type must be an i32 array"))?;
            if types.len() != vocab_size {
                return err(format!(
                    "tokenizer.ggml.token_type has {} entries, vocab_size is {vocab_size}",
                    types.len()
                ));
            }
            types.to_vec()
        }
        None => Vec::new(),
    };
    let mut merges: Vec<(usize, usize)> = Vec::new();
    if let Some(value) = file.metadata.get("tokenizer.ggml.merges") {
        let merge_strings = value
            .as_str_array()
            .ok_or_else(|| fail("tokenizer.ggml.merges must be a string array"))?;
        let mut index: HashMap<&str, usize> = HashMap::with_capacity(tokens.len());
        for (id, token) in tokens.iter().enumerate() {
            if index.insert(token.as_str(), id).is_some() {
                return err(format!(
                    "duplicate token string {token:?} in tokenizer.ggml.tokens; \
                     merges cannot be resolved unambiguously"
                ));
            }
        }
        for entry in merge_strings {
            // GPT-2-alphabet token strings contain no literal space,
            // so a merge is exactly two space-separated parts.
            let mut parts = entry.split(' ');
            let (Some(a), Some(b), None) = (parts.next(), parts.next(), parts.next()) else {
                return err(format!("bad merge entry {entry:?}, expected \"A B\""));
            };
            let resolve = |part: &str| {
                index.get(part).copied().ok_or_else(|| {
                    fail(format!("merge {entry:?} references unknown token {part:?}"))
                })
            };
            merges.push((resolve(a)?, resolve(b)?));
        }
    }
    let tokenizer = LlamaTokenizerData {
        model,
        pre: file
            .metadata
            .get("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        tokens,
        token_types,
        merges,
        bos_token_id: meta_u32(file, "tokenizer.ggml.bos_token_id"),
        eos_token_id: meta_u32(file, "tokenizer.ggml.eos_token_id"),
        add_bos_token: file
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool()),
        add_eos_token: file
            .metadata
            .get("tokenizer.ggml.add_eos_token")
            .and_then(|v| v.as_bool()),
    };

    Ok(LlamaGgufModel {
        config,
        tensors,
        tokenizer,
        tied_output,
        // Optional mmte.* training metadata: absent is fine (a
        // llama.cpp requantize may drop unknown keys), present but
        // non-finite is treated as absent rather than poisoning
        // inspect output.
        final_loss: file
            .metadata
            .get("mmte.final_loss")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite()),
        train_tokens: meta_u32(file, "mmte.train_tokens"),
    })
}

/// Parse llama-architecture GGUF bytes (container + llama layer).
pub fn llama_from_gguf_bytes(bytes: &[u8]) -> Result<LlamaGgufModel> {
    llama_from_gguf(&parse_gguf_bytes(bytes)?)
}

/// Read and parse a llama-architecture GGUF file.
pub fn load_llama_gguf(path: impl AsRef<Path>) -> Result<LlamaGgufModel> {
    llama_from_gguf(&read_gguf(path)?)
}

/// llama.cpp-compatibility report for a parsed GGUF file of any
/// architecture — the `inspect --llama-compat` logic for files:
/// a structurally valid `llama` file passes (`convertible: true`,
/// with caveats as notes), an `mmte-gpt` file gets the measured
/// blocker report, anything else is named and refused.
pub fn llama_gguf_compat_report(file: &GgufFile) -> LlamaCompatReport {
    match architecture(file) {
        Some("llama") => match llama_from_gguf(file) {
            Ok(model) => {
                let cfg = model.config;
                let mut notes = vec![
                    "structural llama-architecture GGUF; not verified against a \
                     llama.cpp binary by this report (greedy-output parity still \
                     needs a real binary)"
                        .to_string(),
                    "tokenizer is ggml \"gpt2\" BPE with the \"gpt-2\" pre-tokenizer; \
                     if the model was trained with this engine's chunking, \
                     llama.cpp may tokenize some text to different ids"
                        .to_string(),
                ];
                if model.tokenizer.bos_token_id == model.tokenizer.eos_token_id
                    && model.tokenizer.add_bos_token == Some(false)
                {
                    notes.push(
                        "no BOS token: bos_token_id points at <eos> with \
                         add_bos_token=false; a runner that force-prepends BOS \
                         will prepend <eos>"
                            .to_string(),
                    );
                }
                if let Err(e) = model.tokenizer.to_tokenizer() {
                    notes.push(format!(
                        "tokenizer is not this engine's byte-BPE layout ({e}); \
                         tensors/config parse, but this engine cannot tokenize \
                         for it yet"
                    ));
                }
                LlamaCompatReport {
                    convertible: true,
                    exact_copies: vec![
                        format!(
                            "already llama architecture: {} layers, d_model {}, \
                             heads {}/{}, ffn {}, context {}, vocab {}, {} tensors{}",
                            cfg.n_layer,
                            cfg.d_model,
                            cfg.n_head,
                            cfg.n_kv_head,
                            cfg.ffn_dim,
                            cfg.context_length,
                            cfg.vocab_size,
                            model.tensors.len(),
                            if model.tied_output {
                                " (tied output)"
                            } else {
                                ""
                            }
                        ),
                        "all tensors and llama.* / tokenizer.ggml.* metadata \
                         validated against the config"
                            .to_string(),
                    ],
                    blockers: Vec::new(),
                    notes,
                }
            }
            Err(e) => LlamaCompatReport {
                convertible: false,
                exact_copies: Vec::new(),
                blockers: vec![LlamaBlocker {
                    component: "llama-arch file",
                    ours: e.to_string(),
                    llama: "a complete llama tensor set matching its llama.* metadata",
                    why: "the file claims llama architecture but does not validate; \
                          llama.cpp would fail to load it or compute with missing weights",
                }],
                notes: Vec::new(),
            },
        },
        Some("mmte-gpt") => match text_from_gguf(file) {
            Ok(model) => llama_compat_report(&model),
            Err(e) => LlamaCompatReport {
                convertible: false,
                exact_copies: Vec::new(),
                blockers: vec![LlamaBlocker {
                    component: "mmte-gpt file",
                    ours: format!("unreadable mmte-gpt GGUF: {e}"),
                    llama: "llama architecture (RoPE/RMSNorm/SwiGLU, no biases)",
                    why: "see docs/en/09-llama-gguf.md",
                }],
                notes: Vec::new(),
            },
        },
        other => LlamaCompatReport {
            convertible: false,
            exact_copies: Vec::new(),
            blockers: vec![LlamaBlocker {
                component: "architecture",
                ours: match other {
                    Some(arch) => format!("general.architecture = {arch:?}"),
                    None => "no general.architecture metadata".to_string(),
                },
                llama: "general.architecture = \"llama\"",
                why: "only a natively llama-shaped model exports losslessly; \
                      relabelling another architecture computes garbage",
            }],
            notes: Vec::new(),
        },
    }
}
