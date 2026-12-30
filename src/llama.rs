//! Tiny llama-shaped decoder-only Transformer, from scratch.
//!
//! This is the natively llama-shaped sibling of [`crate::gpt::Gpt`]
//! (Option A of `docs/en/09-llama-gguf.md`): instead of converting a
//! GPT model into llama names after training — which would silently
//! compute a different function — this model *is* the llama function
//! from the first training step, so GGUF export is a mechanical
//! rename plus the ggml data-layout conversion, with no change of
//! function. For a token sequence of length `T`:
//!
//! ```text
//! x = token_embd[tokens]                            [T, d_model] (no position added)
//! for each block:
//!     h = rms_norm(x)                               (no mean, no bias)
//!     q, k, v = h@Wq, h@Wk, h@Wv                   (no biases; GQA: fewer kv heads)
//!     q, k = rope(q), rope(k)                       (adjacent-pair RoPE, per head)
//!     x = x + attention(q, k, v) @ Wo               (causal, no bias)
//!     h = rms_norm(x)
//!     x = x + (silu(h@Wgate) * (h@Wup)) @ Wdown     (SwiGLU, no biases)
//! logits = rms_norm(x) @ output.weight              [T, vocab] (no bias)
//! ```
//!
//! With [`LlamaConfig::tied_embeddings`] there is no `output.weight`:
//! logits are `rms_norm(x) @ token_embd^T`, exactly the tied form
//! llama.cpp assumes when `output.weight` is absent from a GGUF.
//!
//! Parameter names *are* the GGUF llama tensor names
//! (`token_embd.weight`, `blk.N.attn_q.weight`, ...), and
//! [`Llama::gguf_tensors`] hands them to an exporter in GGUF order,
//! in this crate's engine shapes (`[in, out]` row-major for a
//! linear, `[vocab, d_model]` for the embedding). The exporter owns
//! the ggml layout conversion (linear data transposes, embedding
//! and norms copy verbatim) — see [`LlamaTensor`] for the exact
//! contract, and `gguf_llama` for the exporter that consumes
//! [`Llama::params`] directly.
//!
//! Training mirrors [`crate::gpt::Gpt`]: next-token cross-entropy,
//! AdamW, global-norm clipping, and per-token loss masking via the
//! shared [`MaskedSequence`] type (Q&A: condition on the question,
//! learn the answer). Generation ([`Llama::generate`]) decodes
//! incrementally with a per-layer KV cache ([`LlamaKvCache`], holding
//! post-RoPE keys); [`Llama::generate_uncached`] is the full-prefix
//! reference path and produces identical greedy output, including
//! when the context window slides.
//!
//! This is a *tiny* CPU model for learning and small personal
//! datasets — it is not an LLM and will not become one by training
//! longer on a laptop.

use crate::error::{shape_err, Error, Result};
use crate::gpt::{
    sample_token_with_sampling, GptTrainOptions, MaskedSequence, SamplingConfig, TextTrainState,
};
use crate::nn::{check_param_total, Param};
use crate::optim::{AdamW, Optimizer};
use crate::rng::Rng;
use crate::schedule::clip_grad_norm;
use crate::tape::{rope_row_inplace, Tape, TensorId};
use crate::tokenizer::EOS_ID;

/// Training options for the `train_*_with_options` helpers: the same
/// schedule/clipping/weight-decay options as the GPT model (see
/// [`GptTrainOptions`]; defaults are constant rate, clipping at global
/// norm 1.0, AdamW weight decay 0.01).
pub type LlamaTrainOptions = GptTrainOptions;

/// Stateful llama training run (optimizer/RNG/schedule/order), the
/// same type as the GPT model's — see
/// [`TextTrainState`](crate::gpt::TextTrainState) and
/// [`Llama::train_on_masked_sequences_with_state`].
pub type LlamaTrainState = TextTrainState;

/// Hyper-parameters of a [`Llama`] model.
///
/// Field names match [`crate::gpt::GptConfig`] where the concepts
/// coincide, plus the llama-specific `n_kv_head`, `ffn_dim`,
/// `rope_theta`, `rms_eps` and `tied_embeddings`. Build one with
/// [`LlamaConfig::new`] for llama defaults (MHA, SwiGLU width from
/// [`LlamaConfig::default_ffn_dim`], theta 10000, eps 1e-5, untied),
/// then override fields, or fill the struct literally.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LlamaConfig {
    pub vocab_size: usize,
    /// Maximum sequence length (RoPE positions `0..context`; there is
    /// no position table, so this bounds attention, not a tensor).
    pub context: usize,
    pub d_model: usize,
    pub n_layer: usize,
    /// Query heads. `d_model` must divide evenly into them and the
    /// head dim must be even (RoPE rotates dimension pairs).
    pub n_head: usize,
    /// Key/value heads (grouped-query attention): must divide
    /// `n_head`; `n_kv_head == n_head` is plain multi-head attention.
    pub n_kv_head: usize,
    /// SwiGLU hidden width (`llama.feed_forward_length` in GGUF).
    pub ffn_dim: usize,
    /// RoPE base frequency (`llama.rope.freq_base`): 10000 for
    /// Llama 1/2, 500000 for Llama 3.
    pub rope_theta: f32,
    /// RMSNorm epsilon (`llama.attention.layer_norm_rms_epsilon`).
    pub rms_eps: f32,
    /// Reuse `token_embd.weight` as the output head instead of a
    /// separate `output.weight`.
    pub tied_embeddings: bool,
}

impl LlamaConfig {
    /// Config with llama defaults for the llama-specific fields:
    /// `n_kv_head = n_head` (plain MHA),
    /// `ffn_dim = `[`LlamaConfig::default_ffn_dim`]`(d_model)`,
    /// `rope_theta = 10000.0`, `rms_eps = 1e-5`, untied embeddings.
    pub fn new(
        vocab_size: usize,
        context: usize,
        d_model: usize,
        n_layer: usize,
        n_head: usize,
    ) -> Self {
        Self {
            vocab_size,
            context,
            d_model,
            n_layer,
            n_head,
            n_kv_head: n_head,
            ffn_dim: Self::default_ffn_dim(d_model),
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
            tied_embeddings: false,
        }
    }

    /// Default SwiGLU hidden width for model width `d_model`: the
    /// llama `8d/3` rule (two `d -> f` matrices plus `f -> d` then
    /// cost about the same as a `4d` two-matrix MLP), rounded up to
    /// a multiple of 8 so tiny widths stay sane (`d = 32 -> 88`,
    /// `d = 64 -> 176`).
    pub fn default_ffn_dim(d_model: usize) -> usize {
        // Saturating: `new` runs before `validate`, so an absurd
        // d_model must not overflow here (validate rejects it later).
        let raw = d_model.saturating_mul(8).saturating_add(2) / 3;
        raw.saturating_add(7) / 8 * 8
    }

    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.context == 0 || self.d_model == 0 || self.ffn_dim == 0 {
            return shape_err(format!("llama config dims must be non-zero: {self:?}"));
        }
        if self.n_layer == 0 || self.n_head == 0 || self.n_kv_head == 0 {
            return shape_err(format!(
                "llama config needs at least 1 layer, 1 query head and 1 kv head: {self:?}"
            ));
        }
        if self.d_model % self.n_head != 0 {
            return shape_err(format!(
                "d_model {} must divide evenly into {} heads",
                self.d_model, self.n_head
            ));
        }
        if self.head_dim() % 2 != 0 {
            return shape_err(format!(
                "head_dim {} must be even for RoPE dimension pairs (d_model {}, {} heads)",
                self.head_dim(),
                self.d_model,
                self.n_head
            ));
        }
        if self.n_head % self.n_kv_head != 0 {
            return shape_err(format!(
                "n_head {} must be a multiple of n_kv_head {} (GQA groups)",
                self.n_head, self.n_kv_head
            ));
        }
        if self.n_layer > 4096 {
            return shape_err(format!(
                "llama n_layer {} is implausibly large (limit 4096)",
                self.n_layer
            ));
        }
        // No position table bounds context via the parameter total
        // (unlike GPT), so cap it directly: window arithmetic
        // (`context + 1`) and the KV cache must stay sane for a
        // config read from a file. 16M is far beyond tiny-model use
        // and beyond any real llama context_length.
        if self.context > 16 * 1024 * 1024 {
            return shape_err(format!(
                "llama context {} is implausibly large (limit {})",
                self.context,
                16 * 1024 * 1024
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return shape_err(format!(
                "llama rope_theta must be finite and > 0, got {}",
                self.rope_theta
            ));
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return shape_err(format!(
                "llama rms_eps must be finite and > 0, got {}",
                self.rms_eps
            ));
        }
        // Total parameters, checked: config dims come from model
        // files, and Llama::new allocates every parameter up front.
        let (v, d, f, layers) = (self.vocab_size, self.d_model, self.ffn_dim, self.n_layer);
        let kv = self.n_kv_head * self.head_dim();
        let total = (|| {
            // Per block: attn_norm (d), q (d*d), k/v (d*kv each),
            // output (d*d), ffn_norm (d), gate/up (d*f each),
            // down (f*d). No biases anywhere.
            let per_layer = 2usize
                .checked_mul(d.checked_mul(d)?)? // q + attn_output
                .checked_add(2usize.checked_mul(d.checked_mul(kv)?)?)? // k + v
                .checked_add(3usize.checked_mul(d.checked_mul(f)?)?)? // gate + up + down
                .checked_add(2usize.checked_mul(d)?)?; // attn_norm + ffn_norm
            let mut total = v
                .checked_mul(d)? // token_embd
                .checked_add(layers.checked_mul(per_layer)?)?
                .checked_add(d)?; // output_norm
            if !self.tied_embeddings {
                total = total.checked_add(d.checked_mul(v)?)?; // output.weight
            }
            Some(total)
        })();
        check_param_total(total, "llama config")
    }

    pub fn head_dim(&self) -> usize {
        if self.n_head == 0 {
            return 0;
        }
        self.d_model / self.n_head
    }

    /// Width of the K/V projections: `n_kv_head * head_dim`
    /// (`== d_model` for plain MHA).
    pub fn kv_dim(&self) -> usize {
        self.n_kv_head * self.head_dim()
    }
}

/// One weight tensor of a [`Llama`], as handed to a GGUF exporter by
/// [`Llama::gguf_tensors`].
///
/// `name` is the exact GGUF llama tensor name. `shape`/`data` are
/// this crate's engine convention, row-major — `[vocab, d_model]`
/// for `token_embd.weight`, `[in, out]` for every linear (e.g.
/// `blk.N.ffn_gate.weight` is `[d_model, ffn_dim]`,
/// `blk.N.ffn_down.weight` is `[ffn_dim, d_model]`,
/// `blk.N.attn_k.weight` is `[d_model, n_kv_head * head_dim]`,
/// `output.weight` is `[d_model, vocab]`), `[d_model]` for norms.
///
/// Exporter contract (ggml dims are fastest-first): the embedding
/// and the 1-D norms copy verbatim (`token_embd.weight` gets
/// `ne = [d_model, vocab]`), but a linear's GGUF tensor has
/// `ne = [in, out]` with `in` contiguous — i.e. its data layout is
/// `[out, in]` row-major — so linear `data` must be **transposed**
/// on export (and transposed back on import). The `gguf_llama`
/// exporter already does exactly this and takes [`Llama::params`]
/// as-is; this accessor is the same list in borrowed form.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LlamaTensor<'a> {
    pub name: &'a str,
    pub shape: &'a [usize],
    pub data: &'a [f32],
}

/// Per-layer key/value cache for incremental decoding.
///
/// Created by [`Llama::new_cache`], filled one token at a time by
/// [`Llama::decode_step`] / [`Llama::prefill`]. Keys are cached
/// **after** RoPE rotation at their position, values as projected;
/// each layer holds `len` rows of width `n_kv_head * head_dim`, so
/// memory is `2 * n_layer * len * kv_dim` floats.
///
/// A cache is tied to the model (config *and* weights) that filled
/// it: do not reuse it with a different model, and discard it if the
/// weights change (e.g. after a training step). Using it with a model
/// of a different config is an error.
#[derive(Debug, Clone)]
pub struct LlamaKvCache {
    config: LlamaConfig,
    /// `keys[layer]` is flat `[len, kv_dim]`, one post-RoPE row per token.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    len: usize,
}

impl LlamaKvCache {
    /// Tokens decoded into the cache so far.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum tokens the cache can hold (the model's context).
    pub fn capacity(&self) -> usize {
        self.config.context
    }

    /// Drop all cached K/V, keeping the allocations for reuse.
    pub fn clear(&mut self) {
        for rows in self.keys.iter_mut().chain(self.values.iter_mut()) {
            rows.clear();
        }
        self.len = 0;
    }
}

/// Parameter indices of one Transformer block inside [`Llama::params`].
#[derive(Debug, Clone, Copy)]
struct Block {
    attn_norm: usize,
    attn_q: usize,
    attn_k: usize,
    attn_v: usize,
    attn_output: usize,
    ffn_norm: usize,
    ffn_gate: usize,
    ffn_up: usize,
    ffn_down: usize,
}

#[derive(Debug, Clone)]
pub struct Llama {
    config: LlamaConfig,
    params: Vec<Param>,
    blocks: Vec<Block>,
    token_embd: usize,
    output_norm: usize,
    /// `None` when embeddings are tied (no `output.weight` param).
    output: Option<usize>,
}

impl Llama {
    /// Build a randomly initialized model (normal(0, 0.02) weights,
    /// residual projections — `attn_output`, `ffn_down` — scaled by
    /// `1/sqrt(2 * n_layer)`, RMSNorm gains 1). Parameter names are
    /// the GGUF llama names, in GGUF order: `token_embd.weight`,
    /// then per block `blk.N.attn_norm.weight`, `attn_q`, `attn_k`,
    /// `attn_v`, `attn_output`, `ffn_norm`, `ffn_gate`, `ffn_up`,
    /// `ffn_down` (all `.weight`), then `output_norm.weight` and,
    /// unless tied, `output.weight`.
    pub fn new(config: LlamaConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let d = config.d_model;
        let f = config.ffn_dim;
        let kv = config.kv_dim();
        let mut params: Vec<Param> = Vec::new();
        let add =
            |params: &mut Vec<Param>, name: String, shape: Vec<usize>, data: Vec<f32>| -> usize {
                let idx = params.len();
                params.push(
                    Param::new(name, shape, data)
                        .expect("param shape matches data by construction"),
                );
                idx
            };
        let normal = |rng: &mut Rng, n: usize, std: f32| -> Vec<f32> {
            (0..n).map(|_| rng.normal_with(0.0, std)).collect()
        };

        let token_embd = add(
            &mut params,
            "token_embd.weight".into(),
            vec![config.vocab_size, d],
            normal(rng, config.vocab_size * d, 0.02),
        );

        let residual_std = 0.02 / (2.0 * config.n_layer as f32).sqrt();
        let mut blocks = Vec::with_capacity(config.n_layer);
        for layer in 0..config.n_layer {
            let p = format!("blk.{layer}");
            let attn_norm = add(
                &mut params,
                format!("{p}.attn_norm.weight"),
                vec![d],
                vec![1.0; d],
            );
            let attn_q = add(
                &mut params,
                format!("{p}.attn_q.weight"),
                vec![d, d],
                normal(rng, d * d, 0.02),
            );
            let attn_k = add(
                &mut params,
                format!("{p}.attn_k.weight"),
                vec![d, kv],
                normal(rng, d * kv, 0.02),
            );
            let attn_v = add(
                &mut params,
                format!("{p}.attn_v.weight"),
                vec![d, kv],
                normal(rng, d * kv, 0.02),
            );
            let attn_output = add(
                &mut params,
                format!("{p}.attn_output.weight"),
                vec![d, d],
                normal(rng, d * d, residual_std),
            );
            let ffn_norm = add(
                &mut params,
                format!("{p}.ffn_norm.weight"),
                vec![d],
                vec![1.0; d],
            );
            let ffn_gate = add(
                &mut params,
                format!("{p}.ffn_gate.weight"),
                vec![d, f],
                normal(rng, d * f, 0.02),
            );
            let ffn_up = add(
                &mut params,
                format!("{p}.ffn_up.weight"),
                vec![d, f],
                normal(rng, d * f, 0.02),
            );
            let ffn_down = add(
                &mut params,
                format!("{p}.ffn_down.weight"),
                vec![f, d],
                normal(rng, f * d, residual_std),
            );
            blocks.push(Block {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let output_norm = add(
            &mut params,
            "output_norm.weight".into(),
            vec![d],
            vec![1.0; d],
        );
        let output = if config.tied_embeddings {
            None
        } else {
            Some(add(
                &mut params,
                "output.weight".into(),
                vec![d, config.vocab_size],
                normal(rng, d * config.vocab_size, 0.02),
            ))
        };

        Ok(Self {
            config,
            params,
            blocks,
            token_embd,
            output_norm,
            output,
        })
    }

    /// Rebuild a model from a config + saved parameters, validating
    /// every name and shape against a fresh model of that config
    /// (parameters must be in [`Llama::new`]'s GGUF order).
    pub fn from_params(config: LlamaConfig, params: Vec<Param>) -> Result<Self> {
        let mut model = Self::new(config, &mut Rng::new(0))?;
        if model.params.len() != params.len() {
            return shape_err(format!(
                "llama params: file has {}, config {config:?} needs {}",
                params.len(),
                model.params.len()
            ));
        }
        for (dst, src) in model.params.iter_mut().zip(&params) {
            if dst.name != src.name || dst.shape != src.shape {
                return shape_err(format!(
                    "llama param mismatch: file has {} {:?}, config expects {} {:?}",
                    src.name, src.shape, dst.name, dst.shape
                ));
            }
            dst.data.copy_from_slice(&src.data);
            dst.zero_grad();
        }
        Ok(model)
    }

    pub fn config(&self) -> LlamaConfig {
        self.config
    }

    pub fn params(&self) -> &[Param] {
        &self.params
    }

    pub fn params_mut(&mut self) -> &mut [Param] {
        &mut self.params
    }

    pub fn param_count(&self) -> usize {
        self.params.iter().map(|p| p.numel()).sum()
    }

    pub fn zero_grad(&mut self) {
        for p in &mut self.params {
            p.zero_grad();
        }
    }

    /// Every weight tensor in GGUF llama order, with GGUF names —
    /// the exporter's view of the model, in engine shapes (see
    /// [`LlamaTensor`] for the layout contract: linear data
    /// transposes on export, embedding/norms copy verbatim). A tied
    /// model has no `output.weight` entry, matching llama.cpp's
    /// tied convention. This is exactly `params()` re-labelled.
    pub fn gguf_tensors(&self) -> Vec<LlamaTensor<'_>> {
        self.params
            .iter()
            .map(|p| LlamaTensor {
                name: &p.name,
                shape: &p.shape,
                data: &p.data,
            })
            .collect()
    }
}

impl Llama {
    /// Forward pass on a tape. `tokens` length must be `1..=context`;
    /// token `i` is at RoPE position `i`. Returns
    /// `(logits_id [T, vocab], param_leaf_ids)` with leaf ids in
    /// `params()` order, like [`crate::gpt::Gpt::forward`].
    pub fn forward(&self, tape: &mut Tape, tokens: &[usize]) -> Result<(TensorId, Vec<TensorId>)> {
        let cfg = self.config;
        if tokens.is_empty() || tokens.len() > cfg.context {
            return shape_err(format!(
                "llama forward: sequence length {} outside 1..={}",
                tokens.len(),
                cfg.context
            ));
        }
        // Copy every parameter in as a leaf, in params() order.
        let mut leaf: Vec<TensorId> = Vec::with_capacity(self.params.len());
        for param in &self.params {
            leaf.push(tape.leaf(param.data.clone(), param.shape.clone())?);
        }
        let t = tokens.len();
        // No position embedding: position enters only through RoPE
        // on Q/K inside attention.
        let mut x = tape.embedding(leaf[self.token_embd], tokens)?;

        for block in &self.blocks {
            // x = x + attention(rms_norm(x))
            let h = tape.rms_norm(x, leaf[block.attn_norm], cfg.rms_eps)?;
            let attn = self.attention(tape, &leaf, block, h, t)?;
            x = tape.add(x, attn)?;
            // x = x + swiglu(rms_norm(x))
            let h = tape.rms_norm(x, leaf[block.ffn_norm], cfg.rms_eps)?;
            let gate = tape.matmul(h, leaf[block.ffn_gate])?;
            let gate = tape.silu(gate)?;
            let up = tape.matmul(h, leaf[block.ffn_up])?;
            let hidden = tape.mul(gate, up)?;
            let mlp = tape.matmul(hidden, leaf[block.ffn_down])?;
            x = tape.add(x, mlp)?;
        }

        let x = tape.rms_norm(x, leaf[self.output_norm], cfg.rms_eps)?;
        let logits = match self.output {
            Some(output) => tape.matmul(x, leaf[output])?,
            // Tied: logits = x @ token_embd^T. The embedding leaf is
            // shared with the input lookup, so both gradient paths
            // accumulate into the one parameter.
            None => {
                let embd_t = tape.transpose(leaf[self.token_embd])?;
                tape.matmul(x, embd_t)?
            }
        };
        Ok((logits, leaf))
    }

    /// Causal grouped-query self-attention over `h [T, d_model]`,
    /// with RoPE on Q/K. Query head `head` reads kv head
    /// `head / (n_head / n_kv_head)`.
    fn attention(
        &self,
        tape: &mut Tape,
        leaf: &[TensorId],
        block: &Block,
        h: TensorId,
        t: usize,
    ) -> Result<TensorId> {
        let cfg = self.config;
        let head_dim = cfg.head_dim();
        let q = tape.matmul(h, leaf[block.attn_q])?; // [T, d_model]
        let k = tape.matmul(h, leaf[block.attn_k])?; // [T, kv_dim]
        let v = tape.matmul(h, leaf[block.attn_v])?; // [T, kv_dim]
                                                     // Adjacent-pair RoPE within each head chunk; row r is at
                                                     // position r (the forward pass always starts at position 0).
        let q = tape.rope(q, head_dim, cfg.rope_theta, 0)?;
        let k = tape.rope(k, head_dim, cfg.rope_theta, 0)?;

        // Causal mask: 0 on/below the diagonal, -1e9 above it.
        let mut mask = vec![0.0f32; t * t];
        for i in 0..t {
            for j in (i + 1)..t {
                mask[i * t + j] = -1e9;
            }
        }
        let mask_id = tape.leaf(mask, vec![t, t])?;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let group = cfg.n_head / cfg.n_kv_head;

        let mut joined: Option<TensorId> = None;
        for head in 0..cfg.n_head {
            let kv_head = head / group;
            let q_h = tape.slice_cols(q, head * head_dim, (head + 1) * head_dim)?;
            let k_h = tape.slice_cols(k, kv_head * head_dim, (kv_head + 1) * head_dim)?;
            let v_h = tape.slice_cols(v, kv_head * head_dim, (kv_head + 1) * head_dim)?;
            let k_t = tape.transpose(k_h)?; // [head_dim, T]
            let scores = tape.matmul(q_h, k_t)?; // [T, T]
            let scores = tape.scale(scores, scale)?;
            let scores = tape.add(scores, mask_id)?;
            let weights = tape.softmax_rows(scores)?;
            let head_out = tape.matmul(weights, v_h)?; // [T, head_dim]
            joined = Some(match joined {
                None => head_out,
                Some(prev) => tape.concat_cols(prev, head_out)?,
            });
        }
        let joined = joined.expect("n_head >= 1 by config validation");
        tape.matmul(joined, leaf[block.attn_output])
    }

    /// Copy gradients from the tape back into the parameters.
    pub fn collect_grads(&mut self, tape: &Tape, leaf_ids: &[TensorId]) -> Result<()> {
        if leaf_ids.len() != self.params.len() {
            return shape_err(format!(
                "collect_grads: {} leaf ids for {} params",
                leaf_ids.len(),
                self.params.len()
            ));
        }
        for (param, &leaf) in self.params.iter_mut().zip(leaf_ids) {
            let grad = tape.grad(leaf)?;
            for (dst, &src) in param.grad.iter_mut().zip(grad) {
                *dst += src;
            }
        }
        Ok(())
    }

    /// Next-token logits for every position: flat `[T * vocab]`.
    pub fn logits(&self, tokens: &[usize]) -> Result<Vec<f32>> {
        let mut tape = Tape::new();
        let (logits, _) = self.forward(&mut tape, tokens)?;
        Ok(tape.data(logits)?.to_vec())
    }

    /// Mean next-token cross-entropy of `tokens` (every token after
    /// the first is a target), without updating the model.
    pub fn loss(&self, tokens: &[usize]) -> Result<f32> {
        self.loss_masked(&MaskedSequence::unmasked(tokens.to_vec()))
    }

    /// Mean next-token cross-entropy over the *unmasked* targets of
    /// `sequence` only (see [`MaskedSequence`]), without updating the
    /// model. Errors if no token contributes as a target.
    pub fn loss_masked(&self, sequence: &MaskedSequence) -> Result<f32> {
        let mut tape = Tape::new();
        let (loss_id, _) = self.masked_loss_id(&mut tape, sequence)?;
        tape.scalar(loss_id)
    }

    /// Build the (masked) loss on a tape: forward over
    /// `tokens[..n-1]`, cross-entropy against `tokens[1..]`, averaged
    /// over unmasked targets only. Returns `(loss_id, param_leaf_ids)`.
    /// Same masking construction as the GPT model: masked rows have
    /// their logits zeroed (uniform softmax, constant `ln(vocab)`
    /// loss, zero gradient to the real logits), then the mean is
    /// rescaled to contributing rows and the constant subtracted.
    fn masked_loss_id(
        &self,
        tape: &mut Tape,
        sequence: &MaskedSequence,
    ) -> Result<(TensorId, Vec<TensorId>)> {
        let tokens = &sequence.tokens;
        if tokens.len() < 2 {
            return shape_err("llama loss/train_step needs at least 2 tokens");
        }
        if sequence.loss_mask.len() != tokens.len() {
            return shape_err(format!(
                "masked sequence: {} tokens but {} mask entries",
                tokens.len(),
                sequence.loss_mask.len()
            ));
        }
        // Row i of the logits predicts tokens[i + 1]; it contributes
        // iff loss_mask[i + 1] is set.
        let rows = tokens.len() - 1;
        let contributing = sequence.contributing_targets();
        if contributing == 0 {
            return shape_err(
                "llama masked loss: no unmasked target tokens (mask masks out every target)",
            );
        }
        let (logits, leaf_ids) = self.forward(tape, &tokens[..rows])?;
        if contributing == rows {
            // Nothing masked: the plain-text path.
            let loss_id = tape.softmax_cross_entropy(logits, &tokens[1..])?;
            return Ok((loss_id, leaf_ids));
        }
        let vocab = self.config.vocab_size;
        let mut row_mask = vec![0.0f32; rows * vocab];
        for i in 0..rows {
            if sequence.loss_mask[i + 1] {
                row_mask[i * vocab..(i + 1) * vocab].fill(1.0);
            }
        }
        let row_mask_id = tape.leaf(row_mask, vec![rows, vocab])?;
        let masked_logits = tape.mul(logits, row_mask_id)?;
        let mean_all = tape.softmax_cross_entropy(masked_logits, &tokens[1..])?;
        let scale = rows as f32 / contributing as f32;
        let scaled = tape.scale(mean_all, scale)?;
        let constant = -((rows - contributing) as f32 / contributing as f32) * (vocab as f32).ln();
        let constant_id = tape.leaf(vec![constant], vec![1])?;
        let loss_id = tape.add(scaled, constant_id)?;
        Ok((loss_id, leaf_ids))
    }

    /// One training step on a window: inputs `tokens[..T]`, targets
    /// `tokens[1..=T]` (next-token prediction). Returns the loss.
    pub fn train_step(
        &mut self,
        tokens: &[usize],
        optimizer: &mut AdamW,
        grad_clip: f32,
    ) -> Result<f32> {
        self.train_step_masked(
            &MaskedSequence::unmasked(tokens.to_vec()),
            optimizer,
            grad_clip,
        )
    }

    /// One training step like [`Llama::train_step`], but only
    /// unmasked tokens contribute to the loss as targets (see
    /// [`MaskedSequence`]). The loss is the mean over contributing
    /// targets. Errors — without touching the model — if no token
    /// contributes.
    pub fn train_step_masked(
        &mut self,
        sequence: &MaskedSequence,
        optimizer: &mut AdamW,
        grad_clip: f32,
    ) -> Result<f32> {
        let mut tape = Tape::new();
        let (loss_id, leaf_ids) = self.masked_loss_id(&mut tape, sequence)?;
        let loss = tape.scalar(loss_id)?;
        tape.backward(loss_id)?;
        self.zero_grad();
        self.collect_grads(&tape, &leaf_ids)?;
        if grad_clip > 0.0 {
            clip_grad_norm(&mut self.params, grad_clip);
        }
        optimizer.step(&mut self.params);
        Ok(loss)
    }

    /// One training step at the scheduled learning rate for
    /// `options.step`, advancing the step counter on success.
    fn train_step_with_options(
        &mut self,
        sequence: &MaskedSequence,
        optimizer: &mut AdamW,
        options: &mut LlamaTrainOptions,
    ) -> Result<f32> {
        optimizer.set_lr(options.schedule.lr_at(options.step, options.base_lr));
        let loss = self.train_step_masked(sequence, optimizer, options.grad_clip)?;
        options.step += 1;
        Ok(loss)
    }

    /// Train on a token stream for `epochs` passes. Equivalent to
    /// [`Llama::train_on_sequences`] with one sequence.
    pub fn train_on_tokens(
        &mut self,
        tokens: &[usize],
        epochs: usize,
        lr: f32,
        seed: u64,
        on_epoch: impl FnMut(usize, f64),
    ) -> Result<f64> {
        self.train_on_sequences(&[tokens.to_vec()], epochs, lr, seed, on_epoch)
    }

    /// [`Llama::train_on_tokens`] with an LR schedule and clipping
    /// cap from `options` (see [`LlamaTrainOptions`]).
    /// `options.step` advances by one per optimizer update, across
    /// epochs and across calls.
    pub fn train_on_tokens_with_options(
        &mut self,
        tokens: &[usize],
        epochs: usize,
        options: &mut LlamaTrainOptions,
        seed: u64,
        on_epoch: impl FnMut(usize, f64),
    ) -> Result<f64> {
        self.train_on_sequences_with_options(&[tokens.to_vec()], epochs, options, seed, on_epoch)
    }

    /// Train on independent token sequences (e.g. one Q&A document
    /// each) for `epochs` passes. Each sequence is one training
    /// step, or split into `context + 1` windows (random offset per
    /// epoch) when longer. Sequences are shuffled deterministically
    /// per epoch. `on_epoch` is called with
    /// `(epoch_1_based, mean_loss)`; returns the final epoch mean loss.
    pub fn train_on_sequences(
        &mut self,
        sequences: &[Vec<usize>],
        epochs: usize,
        lr: f32,
        seed: u64,
        on_epoch: impl FnMut(usize, f64),
    ) -> Result<f64> {
        let masked: Vec<MaskedSequence> = sequences
            .iter()
            .map(|seq| MaskedSequence::unmasked(seq.clone()))
            .collect();
        self.train_on_masked_sequences(&masked, epochs, lr, seed, on_epoch)
    }

    /// [`Llama::train_on_sequences`] with an LR schedule and
    /// clipping cap from `options` (see [`LlamaTrainOptions`]).
    pub fn train_on_sequences_with_options(
        &mut self,
        sequences: &[Vec<usize>],
        epochs: usize,
        options: &mut LlamaTrainOptions,
        seed: u64,
        on_epoch: impl FnMut(usize, f64),
    ) -> Result<f64> {
        let masked: Vec<MaskedSequence> = sequences
            .iter()
            .map(|seq| MaskedSequence::unmasked(seq.clone()))
            .collect();
        self.train_on_masked_sequences_with_options(&masked, epochs, options, seed, on_epoch)
    }

    /// Train on independent masked sequences (e.g. one Q&A document
    /// each, prompt masked out via
    /// [`MaskedSequence::with_prompt_len`]) for `epochs` passes.
    /// Same loop as [`Llama::train_on_sequences`]: deterministic
    /// per-epoch shuffle, sequences longer than `context + 1` split
    /// into random-offset windows (tokens and mask sliced together;
    /// RoPE positions restart at each window). A sequence or window
    /// with no contributing target (e.g. prompt-only) is skipped; it
    /// is an error if no sequence contributes at all. Each step's
    /// loss is the mean over that step's contributing targets, and
    /// `on_epoch` receives the mean of step losses. Returns the
    /// final epoch mean loss.
    pub fn train_on_masked_sequences(
        &mut self,
        sequences: &[MaskedSequence],
        epochs: usize,
        lr: f32,
        seed: u64,
        on_epoch: impl FnMut(usize, f64),
    ) -> Result<f64> {
        self.train_on_masked_sequences_with_options(
            sequences,
            epochs,
            &mut LlamaTrainOptions::new(lr),
            seed,
            on_epoch,
        )
    }

    /// [`Llama::train_on_masked_sequences`] with an LR schedule and
    /// clipping cap from `options`: before every optimizer update
    /// the rate is set to `options.schedule.lr_at(options.step,
    /// options.base_lr)` and `options.step` advances. That makes the
    /// schedule span the whole run (all epochs), and a resumed run
    /// only needs its saved step counter to continue at the right rate.
    ///
    /// Note this builds a *fresh* optimizer and RNG from `seed` per
    /// call, so splitting a run across calls is not an exact resume;
    /// use [`Llama::train_on_masked_sequences_with_state`] (and a
    /// checkpoint) for that.
    pub fn train_on_masked_sequences_with_options(
        &mut self,
        sequences: &[MaskedSequence],
        epochs: usize,
        options: &mut LlamaTrainOptions,
        seed: u64,
        on_epoch: impl FnMut(usize, f64),
    ) -> Result<f64> {
        let mut state = TextTrainState::new(*options, seed);
        let loss =
            self.train_on_masked_sequences_with_state(sequences, epochs, &mut state, on_epoch)?;
        *options = state.options;
        Ok(loss)
    }

    /// [`Llama::train_on_masked_sequences`] driven by a persistent
    /// [`LlamaTrainState`]: optimizer moments, RNG, schedule step,
    /// epoch count and sequence order carry across calls, so
    /// training `N` epochs, checkpointing the state (see
    /// [`crate::checkpoint::save_llama_train_checkpoint`]), and later
    /// resuming for `M` more epochs on the same sequences produces
    /// bit-identical weights to one uninterrupted `N + M` epoch run.
    /// `on_epoch` receives the absolute epoch number
    /// (`state.epoch` after that epoch) and its mean loss.
    pub fn train_on_masked_sequences_with_state(
        &mut self,
        sequences: &[MaskedSequence],
        epochs: usize,
        state: &mut LlamaTrainState,
        mut on_epoch: impl FnMut(usize, f64),
    ) -> Result<f64> {
        validate_train_options(&state.options)?;
        for sequence in sequences {
            if sequence.loss_mask.len() != sequence.tokens.len() {
                return shape_err(format!(
                    "masked sequence: {} tokens but {} mask entries",
                    sequence.tokens.len(),
                    sequence.loss_mask.len()
                ));
            }
        }
        if sequences.iter().all(|seq| seq.contributing_targets() == 0) {
            return shape_err(
                "llama training needs at least one sequence with an unmasked target token",
            );
        }
        state.prepare_order(sequences.len())?;
        // `options` is authoritative for the hyper-parameters; the
        // optimizer carries the moments/step. (The lr itself is set
        // from the schedule before every update.)
        state.optimizer.weight_decay = state.options.weight_decay;
        let window = self.config.context + 1;
        let mut final_loss = f64::NAN;
        for _ in 0..epochs {
            state.rng.shuffle(&mut state.order);
            let mut total = 0.0f64;
            let mut steps = 0usize;
            for index in 0..state.order.len() {
                let sequence = &sequences[state.order[index]];
                if sequence.tokens.len() < 2 {
                    continue;
                }
                if sequence.tokens.len() <= window {
                    if sequence.contributing_targets() > 0 {
                        total += self.train_step_with_options(
                            sequence,
                            &mut state.optimizer,
                            &mut state.options,
                        )? as f64;
                        steps += 1;
                    }
                } else {
                    // Random-offset windows so positions do not
                    // memorize one fixed chunking of a long text.
                    let offset = state.rng.below(window);
                    let mut start = offset;
                    if start > 0 {
                        let first = window_of(sequence, 0, start + 1);
                        if first.contributing_targets() > 0 {
                            total += self.train_step_with_options(
                                &first,
                                &mut state.optimizer,
                                &mut state.options,
                            )? as f64;
                            steps += 1;
                        }
                    }
                    while start + 1 < sequence.tokens.len() {
                        let end = (start + window).min(sequence.tokens.len());
                        if end - start >= 2 {
                            let chunk = window_of(sequence, start, end);
                            if chunk.contributing_targets() > 0 {
                                total += self.train_step_with_options(
                                    &chunk,
                                    &mut state.optimizer,
                                    &mut state.options,
                                )? as f64;
                                steps += 1;
                            }
                        }
                        start += window - 1;
                    }
                }
            }
            state.epoch += 1;
            final_loss = total / steps.max(1) as f64;
            on_epoch(state.epoch as usize, final_loss);
        }
        Ok(final_loss)
    }
}

/// The sub-sequence `tokens[start..end]` with its mask slice (the
/// first token of a window becomes pure context: its mask entry is
/// then the never-used position-0 entry).
fn window_of(sequence: &MaskedSequence, start: usize, end: usize) -> MaskedSequence {
    MaskedSequence {
        tokens: sequence.tokens[start..end].to_vec(),
        loss_mask: sequence.loss_mask[start..end].to_vec(),
    }
}

/// The [`GptTrainOptions`] field checks, mirrored (its own validator
/// is private to `gpt`).
fn validate_train_options(options: &LlamaTrainOptions) -> Result<()> {
    options.schedule.validate()?;
    if !options.base_lr.is_finite() || options.base_lr < 0.0 {
        return shape_err(format!(
            "llama train options: base_lr must be finite and >= 0, got {}",
            options.base_lr
        ));
    }
    if !options.grad_clip.is_finite() || options.grad_clip < 0.0 {
        return shape_err(format!(
            "llama train options: grad_clip must be finite and >= 0 (0 disables), got {}",
            options.grad_clip
        ));
    }
    if !options.weight_decay.is_finite() || options.weight_decay < 0.0 {
        return shape_err(format!(
            "llama train options: weight_decay must be finite and >= 0, got {}",
            options.weight_decay
        ));
    }
    Ok(())
}

impl Llama {
    /// A fresh, empty KV cache for this model (see [`LlamaKvCache`]).
    pub fn new_cache(&self) -> LlamaKvCache {
        LlamaKvCache {
            config: self.config,
            keys: vec![Vec::new(); self.config.n_layer],
            values: vec![Vec::new(); self.config.n_layer],
            len: 0,
        }
    }

    /// Decode one `token` incrementally: append its per-layer K/V to
    /// `cache` (RoPE-rotated at position `cache.len()`) and return
    /// the next-token logits `[vocab]` after it. This is the
    /// KV-cached equivalent of the last row of
    /// `logits(&tokens_so_far)` — same values up to float rounding —
    /// at O(context) attention cost instead of recomputing the prefix.
    ///
    /// Errors, leaving the cache unchanged, if the cache is full
    /// (`cache.len() == context`), was created for a different
    /// config, or `token` is outside the vocabulary. A full cache
    /// cannot be slid in place: cached keys are already rotated at
    /// their old positions and deeper layers' K/V already attended
    /// to the dropped token, so sliding means clearing and
    /// re-prefilling the new window (which is what
    /// [`Llama::generate`] does).
    pub fn decode_step(&self, cache: &mut LlamaKvCache, token: usize) -> Result<Vec<f32>> {
        let cfg = self.config;
        if cache.config != cfg {
            return shape_err(format!(
                "kv cache config {:?} does not match model config {cfg:?}",
                cache.config
            ));
        }
        if token >= cfg.vocab_size {
            return Err(Error::InvalidLabel {
                label: token,
                num_classes: cfg.vocab_size,
            });
        }
        if cache.len >= cfg.context {
            return shape_err(format!(
                "kv cache full: {} tokens at context {}; clear and re-prefill to slide",
                cache.len, cfg.context
            ));
        }
        Ok(self.decode_token(cache, token))
    }

    /// Prefill `cache` with `tokens` (the prompt), decoding each in
    /// turn, and return the next-token logits after the last one.
    /// Errors, leaving the cache unchanged, if `tokens` is empty,
    /// would overflow the context, or holds an out-of-vocabulary id.
    pub fn prefill(&self, cache: &mut LlamaKvCache, tokens: &[usize]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return shape_err("llama prefill: tokens must be non-empty");
        }
        if cache.config != self.config {
            return shape_err(format!(
                "kv cache config {:?} does not match model config {:?}",
                cache.config, self.config
            ));
        }
        if cache.len + tokens.len() > self.config.context {
            return shape_err(format!(
                "llama prefill: {} cached + {} new tokens exceed context {}",
                cache.len,
                tokens.len(),
                self.config.context
            ));
        }
        for &token in tokens {
            if token >= self.config.vocab_size {
                return Err(Error::InvalidLabel {
                    label: token,
                    num_classes: self.config.vocab_size,
                });
            }
        }
        let mut logits = Vec::new();
        for &token in tokens {
            logits = self.decode_token(cache, token);
        }
        Ok(logits)
    }

    /// One incremental decode step; callers have validated the token,
    /// the cache config, and that the cache is not full.
    fn decode_token(&self, cache: &mut LlamaKvCache, token: usize) -> Vec<f32> {
        let cfg = self.config;
        let d = cfg.d_model;
        let head_dim = cfg.head_dim();
        let kv_dim = cfg.kv_dim();
        let position = cache.len;
        let param = |idx: usize| self.params[idx].data.as_slice();

        // x = token_embd[token] (no position embedding).
        let token_embd = param(self.token_embd);
        let mut x: Vec<f32> = token_embd[token * d..(token + 1) * d].to_vec();

        for (layer, block) in self.blocks.iter().enumerate() {
            // x = x + attention(rms_norm(x)), attending over cached
            // K/V plus this token's own K/V (causal by construction).
            let h = rms_norm_row(&x, param(block.attn_norm), cfg.rms_eps);
            let mut q = linear_row(&h, param(block.attn_q), d);
            let mut k = linear_row(&h, param(block.attn_k), kv_dim);
            let v = linear_row(&h, param(block.attn_v), kv_dim);
            rope_row_inplace(&mut q, head_dim, cfg.rope_theta, position);
            rope_row_inplace(&mut k, head_dim, cfg.rope_theta, position);
            cache.keys[layer].extend_from_slice(&k);
            cache.values[layer].extend_from_slice(&v);
            let keys = &cache.keys[layer];
            let values = &cache.values[layer];
            let attended = position + 1; // cached rows including current
            let scale = 1.0 / (head_dim as f32).sqrt();
            let group = cfg.n_head / cfg.n_kv_head;
            let mut joined = vec![0.0f32; d];
            for head in 0..cfg.n_head {
                let q_offset = head * head_dim;
                let kv_offset = (head / group) * head_dim;
                // scores[j] = (q_head . k_j_head) * scale, as in the
                // tape path (dot first, then scale).
                let mut scores = vec![0.0f32; attended];
                for (j, score) in scores.iter_mut().enumerate() {
                    let k_row = &keys[j * kv_dim + kv_offset..j * kv_dim + kv_offset + head_dim];
                    let mut dot = 0.0f32;
                    for p in 0..head_dim {
                        dot += q[q_offset + p] * k_row[p];
                    }
                    *score = dot * scale;
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for score in scores.iter_mut() {
                    *score = (*score - max).exp();
                    sum += *score;
                }
                for score in scores.iter_mut() {
                    *score /= sum;
                }
                // joined_head = sum_j weight[j] * v_j_head
                for (j, &weight) in scores.iter().enumerate() {
                    if weight == 0.0 {
                        continue;
                    }
                    let v_row = &values[j * kv_dim + kv_offset..j * kv_dim + kv_offset + head_dim];
                    for p in 0..head_dim {
                        joined[q_offset + p] += weight * v_row[p];
                    }
                }
            }
            let attn = linear_row(&joined, param(block.attn_output), d);
            for (dst, src) in x.iter_mut().zip(&attn) {
                *dst += src;
            }

            // x = x + swiglu(rms_norm(x))
            let h = rms_norm_row(&x, param(block.ffn_norm), cfg.rms_eps);
            let gate = linear_row(&h, param(block.ffn_gate), cfg.ffn_dim);
            let up = linear_row(&h, param(block.ffn_up), cfg.ffn_dim);
            let hidden: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
            let mlp = linear_row(&hidden, param(block.ffn_down), d);
            for (dst, src) in x.iter_mut().zip(&mlp) {
                *dst += src;
            }
        }
        cache.len += 1;

        let x = rms_norm_row(&x, param(self.output_norm), cfg.rms_eps);
        match self.output {
            Some(output) => linear_row(&x, param(output), cfg.vocab_size),
            // Tied: logits[v] = x . token_embd[v].
            None => (0..cfg.vocab_size)
                .map(|v| {
                    let row = &token_embd[v * d..(v + 1) * d];
                    x.iter().zip(row).map(|(a, b)| a * b).sum()
                })
                .collect(),
        }
    }

    /// Generate up to `max_tokens` new tokens continuing `prompt`,
    /// decoding incrementally with a KV cache: the prompt is
    /// prefilled once, then each generated token is one
    /// [`Llama::decode_step`] instead of a full-prefix forward.
    ///
    /// `temperature <= 0` means greedy decoding; `top_k == 0`
    /// disables top-k filtering. Stops early on `<eos>`
    /// ([`EOS_ID`], not included in output — so with
    /// `vocab_size <= EOS_ID` generation never stops early). Returns
    /// only the newly generated tokens. Greedy output is identical
    /// to [`Llama::generate_uncached`]. For top-p / repetition
    /// penalty see [`Llama::generate_with_sampling`]; this entry
    /// point keeps them off and produces exactly the output (and
    /// RNG consumption) it always has.
    ///
    /// Context sliding matches the uncached path exactly: only the
    /// last `context` tokens are ever in the window, at RoPE
    /// positions `0..context`. Once the cache is full, the next
    /// token would shift every position and drop the oldest token —
    /// cached (already-rotated) keys cannot be reused across that —
    /// so the cache is cleared and the slid window re-prefilled.
    pub fn generate(
        &self,
        prompt: &[usize],
        max_tokens: usize,
        temperature: f32,
        top_k: usize,
        rng: &mut Rng,
    ) -> Result<Vec<usize>> {
        // No validate(): the legacy entry point keeps its exact
        // historical behaviour for every input.
        self.generate_impl(
            prompt,
            max_tokens,
            &SamplingConfig {
                temperature,
                top_k,
                top_p: 1.0,
                repetition_penalty: 1.0,
            },
            rng,
        )
    }

    /// [`Llama::generate`] with full [`SamplingConfig`] controls
    /// (temperature, top-k, top-p nucleus, repetition penalty — see
    /// [`crate::gpt::sample_token_with_sampling`] for the order
    /// they apply in). The config is validated first; an invalid
    /// one is an error before any token is generated. The
    /// repetition penalty's seen set is the whole prompt plus the
    /// tokens generated so far (not just the live context window).
    pub fn generate_with_sampling(
        &self,
        prompt: &[usize],
        max_tokens: usize,
        sampling: &SamplingConfig,
        rng: &mut Rng,
    ) -> Result<Vec<usize>> {
        sampling.validate()?;
        self.generate_impl(prompt, max_tokens, sampling, rng)
    }

    fn generate_impl(
        &self,
        prompt: &[usize],
        max_tokens: usize,
        sampling: &SamplingConfig,
        rng: &mut Rng,
    ) -> Result<Vec<usize>> {
        if prompt.is_empty() {
            return shape_err("llama generate: prompt must be non-empty");
        }
        let context = self.config.context;
        // The live window: the last `context` tokens, as the
        // uncached path would slice them. Kept so a slide can
        // re-prefill it.
        let start = prompt.len().saturating_sub(context);
        let mut window: Vec<usize> = prompt[start..].to_vec();
        // Repetition-penalty seen set: full prompt + generated.
        let mut seen: Vec<usize> = prompt.to_vec();
        let mut generated = Vec::new();
        if max_tokens == 0 {
            return Ok(generated);
        }
        let mut cache = self.new_cache();
        let mut logits = self.prefill(&mut cache, &window)?;
        for step in 0..max_tokens {
            let next = sample_token_with_sampling(&logits, &seen, sampling, rng);
            if next == EOS_ID {
                break;
            }
            generated.push(next);
            seen.push(next);
            if step + 1 == max_tokens {
                break;
            }
            if cache.len() < context {
                logits = self.decode_step(&mut cache, next)?;
                window.push(next);
            } else {
                // Window slides: drop the oldest token, positions
                // reset, cache invalid — re-prefill the new window.
                window.remove(0);
                window.push(next);
                cache.clear();
                logits = self.prefill(&mut cache, &window)?;
            }
        }
        Ok(generated)
    }

    /// [`Llama::generate`] without the KV cache: recomputes the full
    /// (windowed) prefix on the tape for every token. Kept as the
    /// reference path the cached decoder is checked against.
    pub fn generate_uncached(
        &self,
        prompt: &[usize],
        max_tokens: usize,
        temperature: f32,
        top_k: usize,
        rng: &mut Rng,
    ) -> Result<Vec<usize>> {
        self.generate_uncached_impl(
            prompt,
            max_tokens,
            &SamplingConfig {
                temperature,
                top_k,
                top_p: 1.0,
                repetition_penalty: 1.0,
            },
            rng,
        )
    }

    /// [`Llama::generate_with_sampling`] without the KV cache; the
    /// reference path for the cached sampling decoder. Greedy
    /// output (including with a repetition penalty) matches the
    /// cached path.
    pub fn generate_uncached_with_sampling(
        &self,
        prompt: &[usize],
        max_tokens: usize,
        sampling: &SamplingConfig,
        rng: &mut Rng,
    ) -> Result<Vec<usize>> {
        sampling.validate()?;
        self.generate_uncached_impl(prompt, max_tokens, sampling, rng)
    }

    fn generate_uncached_impl(
        &self,
        prompt: &[usize],
        max_tokens: usize,
        sampling: &SamplingConfig,
        rng: &mut Rng,
    ) -> Result<Vec<usize>> {
        if prompt.is_empty() {
            return shape_err("llama generate: prompt must be non-empty");
        }
        let vocab = self.config.vocab_size;
        // `sequence` is prompt + generated: exactly the seen set.
        let mut sequence: Vec<usize> = prompt.to_vec();
        let mut generated = Vec::new();
        for _ in 0..max_tokens {
            let start = sequence.len().saturating_sub(self.config.context);
            let logits = self.logits(&sequence[start..])?;
            let last = &logits[logits.len() - vocab..];
            let next = sample_token_with_sampling(last, &sequence, sampling, rng);
            if next == EOS_ID {
                break;
            }
            generated.push(next);
            sequence.push(next);
        }
        Ok(generated)
    }
}

/// `y = x @ weight` for one row (no bias): `x [in]`,
/// `weight [in, out]` row-major. Accumulation order mirrors the
/// tape matmul (input index outer).
fn linear_row(x: &[f32], weight: &[f32], out_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; out_dim];
    for (p, &x_p) in x.iter().enumerate() {
        if x_p == 0.0 {
            continue;
        }
        let w_row = &weight[p * out_dim..(p + 1) * out_dim];
        for (dst, &w) in y.iter_mut().zip(w_row) {
            *dst += x_p * w;
        }
    }
    y
}

/// RMS norm of one row, same formula/order as the tape op.
fn rms_norm_row(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(weight)
        .map(|(&v, &w)| v * inv_rms * w)
        .collect()
}

/// SiLU, same stable-sigmoid formula as the tape op.
fn silu(x: f32) -> f32 {
    let s = if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    };
    x * s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> LlamaConfig {
        LlamaConfig::new(64, 16, 32, 2, 4)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// Finite-difference gradient check for a scalar loss over leaf
    /// tensors (same construction as `tests/gradcheck.rs`).
    fn gradcheck(
        name: &str,
        inputs: &[(Vec<f32>, Vec<usize>)],
        loss_fn: &dyn Fn(&mut Tape, &[TensorId]) -> Result<TensorId>,
    ) {
        let mut tape = Tape::new();
        let mut ids = Vec::new();
        for (data, shape) in inputs {
            ids.push(tape.leaf(data.clone(), shape.clone()).unwrap());
        }
        let loss = loss_fn(&mut tape, &ids).unwrap();
        tape.backward(loss).unwrap();
        let analytic: Vec<Vec<f32>> = ids
            .iter()
            .map(|&id| tape.grad(id).unwrap().to_vec())
            .collect();

        let eps = 1e-3f32;
        for (which, (data, _)) in inputs.iter().enumerate() {
            for i in 0..data.len() {
                let eval = |delta: f32| -> f32 {
                    let mut tape = Tape::new();
                    let mut ids = Vec::new();
                    for (j, (d, s)) in inputs.iter().enumerate() {
                        let mut d = d.clone();
                        if j == which {
                            d[i] += delta;
                        }
                        ids.push(tape.leaf(d, s.clone()).unwrap());
                    }
                    let loss = loss_fn(&mut tape, &ids).unwrap();
                    tape.scalar(loss).unwrap()
                };
                let numeric = (eval(eps) - eval(-eps)) / (2.0 * eps);
                let exact = analytic[which][i];
                let tol = 1e-2 + 1e-2 * exact.abs();
                assert!(
                    (numeric - exact).abs() <= tol,
                    "{name}: input {which} element {i}: analytic {exact}, numeric {numeric}"
                );
            }
        }
    }

    #[test]
    fn config_defaults_and_validation() {
        let cfg = tiny_config();
        assert_eq!(cfg.n_kv_head, 4); // plain MHA by default
        assert_eq!(cfg.ffn_dim, 88); // 8*32/3 rounded up to a multiple of 8
        assert_eq!(cfg.rope_theta, 10_000.0);
        assert_eq!(cfg.rms_eps, 1e-5);
        assert!(!cfg.tied_embeddings);
        assert_eq!(cfg.head_dim(), 8);
        assert_eq!(cfg.kv_dim(), 32);
        assert_eq!(LlamaConfig::default_ffn_dim(64), 176);
        assert_eq!(LlamaConfig::default_ffn_dim(24), 64);

        let bad = |mutate: &dyn Fn(&mut LlamaConfig)| {
            let mut cfg = tiny_config();
            mutate(&mut cfg);
            assert!(Llama::new(cfg, &mut Rng::new(1)).is_err(), "{cfg:?}");
        };
        bad(&|c| c.d_model = 30); // not divisible by 4 heads
        bad(&|c| c.d_model = 12); // head_dim 3 is odd: no RoPE pairs
        bad(&|c| c.n_kv_head = 3); // 4 query heads, groups of 4/3
        bad(&|c| c.n_kv_head = 0);
        bad(&|c| c.n_layer = 0);
        bad(&|c| c.ffn_dim = 0);
        bad(&|c| c.rope_theta = 0.0);
        bad(&|c| c.rope_theta = f32::NAN);
        bad(&|c| c.rms_eps = -1e-5);
        bad(&|c| c.rms_eps = 0.0);
        bad(&|c| c.vocab_size = usize::MAX / 2); // param total overflow
        bad(&|c| c.context = usize::MAX); // no position table bounds it
                                          // GQA and tied are valid.
        let mut cfg = tiny_config();
        cfg.n_kv_head = 1;
        cfg.tied_embeddings = true;
        assert!(Llama::new(cfg, &mut Rng::new(1)).is_ok());
    }

    #[test]
    fn gguf_tensor_names_shapes_and_tied_omission() {
        // GQA (2 kv heads) + explicit ffn width, so every shape is
        // distinguishable: d=32, kv_dim=16, ffn=48, vocab=20.
        let mut cfg = LlamaConfig::new(20, 16, 32, 2, 4);
        cfg.n_kv_head = 2;
        cfg.ffn_dim = 48;
        let model = Llama::new(cfg, &mut Rng::new(7)).unwrap();
        let tensors = model.gguf_tensors();
        let names_shapes: Vec<(&str, &[usize])> =
            tensors.iter().map(|t| (t.name, t.shape)).collect();
        let block = |n: usize| {
            vec![
                (format!("blk.{n}.attn_norm.weight"), vec![32]),
                (format!("blk.{n}.attn_q.weight"), vec![32, 32]),
                (format!("blk.{n}.attn_k.weight"), vec![32, 16]),
                (format!("blk.{n}.attn_v.weight"), vec![32, 16]),
                (format!("blk.{n}.attn_output.weight"), vec![32, 32]),
                (format!("blk.{n}.ffn_norm.weight"), vec![32]),
                (format!("blk.{n}.ffn_gate.weight"), vec![32, 48]),
                (format!("blk.{n}.ffn_up.weight"), vec![32, 48]),
                (format!("blk.{n}.ffn_down.weight"), vec![48, 32]),
            ]
        };
        let mut expected: Vec<(String, Vec<usize>)> =
            vec![("token_embd.weight".into(), vec![20, 32])];
        expected.extend(block(0));
        expected.extend(block(1));
        expected.push(("output_norm.weight".into(), vec![32]));
        expected.push(("output.weight".into(), vec![32, 20]));
        assert_eq!(names_shapes.len(), expected.len());
        for ((name, shape), (want_name, want_shape)) in names_shapes.iter().zip(&expected) {
            assert_eq!(name, want_name);
            assert_eq!(shape, &want_shape.as_slice());
            assert!(!name.contains("bias"), "llama has no biases: {name}");
        }
        for tensor in &tensors {
            assert_eq!(
                tensor.data.len(),
                tensor.shape.iter().product::<usize>(),
                "{}",
                tensor.name
            );
        }
        // The accessor is params() re-labelled, in the same order.
        for (tensor, param) in tensors.iter().zip(model.params()) {
            assert_eq!(tensor.name, param.name);
            assert_eq!(tensor.shape, param.shape.as_slice());
            assert_eq!(tensor.data, param.data.as_slice());
        }

        // Tied: no output.weight anywhere, one param fewer.
        cfg.tied_embeddings = true;
        let tied = Llama::new(cfg, &mut Rng::new(7)).unwrap();
        assert_eq!(tied.params().len(), model.params().len() - 1);
        assert!(tied
            .gguf_tensors()
            .iter()
            .all(|t| t.name != "output.weight"));
        assert_eq!(
            tied.gguf_tensors().last().unwrap().name,
            "output_norm.weight"
        );
    }

    #[test]
    fn forward_logits_shape_and_causality() {
        let mut cfg = tiny_config();
        cfg.n_kv_head = 2; // exercise GQA in the tape path too
        let model = Llama::new(cfg, &mut Rng::new(5)).unwrap();
        let logits = model.logits(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(logits.len(), 5 * 64);
        assert!(logits.iter().all(|v| v.is_finite()));
        // Causal: changing the last token must not change earlier logits.
        let changed = model.logits(&[1, 2, 3, 4, 9]).unwrap();
        assert_eq!(logits[..4 * 64], changed[..4 * 64]);
        assert_ne!(logits[4 * 64..], changed[4 * 64..]);
        // Out-of-range inputs are errors, not panics.
        assert!(model.logits(&[]).is_err());
        assert!(model.logits(&[0; 17]).is_err()); // over context 16
        assert!(model.logits(&[64]).is_err()); // outside vocab
    }

    #[test]
    fn gradcheck_rms_norm() {
        let x = (
            vec![
                0.5, -1.0, 2.0, 0.3, 1.5, -0.7, -2.0, 0.9, 0.1, 3.0, -0.4, 1.2,
            ],
            vec![3, 4],
        );
        let w = (vec![1.0, 0.5, -0.3, 2.0], vec![4]);
        gradcheck("rms_norm", &[x, w], &|tape, ids| {
            let y = tape.rms_norm(ids[0], ids[1], 1e-5)?;
            let weights = tape.leaf(
                vec![
                    1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, -0.5, 2.5, -1.5, 0.3, 1.1,
                ],
                vec![3, 4],
            )?;
            let weighted = tape.mul(y, weights)?;
            tape.mean(weighted)
        });
    }

    #[test]
    fn gradcheck_silu() {
        // Includes negative inputs, where silu is non-monotonic.
        let x = (vec![-3.0, -1.5, -0.2, 0.0, 0.7, 2.5], vec![2, 3]);
        gradcheck("silu", &[x], &|tape, ids| {
            let y = tape.silu(ids[0])?;
            let w = tape.leaf(vec![1.0, -2.0, 0.5, 3.0, -1.0, 2.0], vec![2, 3])?;
            let weighted = tape.mul(y, w)?;
            tape.sum(weighted)
        });
    }

    #[test]
    fn gradcheck_rope() {
        // Two heads of head_dim 4, rows at positions 2, 3, 4.
        let x = (
            vec![
                0.5, -1.0, 2.0, 0.3, 1.5, -0.7, -2.0, 0.9, //
                0.1, 3.0, -0.4, 1.2, -1.1, 0.6, 0.8, -2.2, //
                1.9, -0.3, 0.4, -1.6, 2.4, 1.0, -0.9, 0.2,
            ],
            vec![3, 8],
        );
        gradcheck("rope", &[x], &|tape, ids| {
            let y = tape.rope(ids[0], 4, 10_000.0, 2)?;
            let w = tape.leaf(
                (0..24).map(|i| (i as f32 - 11.0) * 0.17).collect(),
                vec![3, 8],
            )?;
            let weighted = tape.mul(y, w)?;
            tape.sum(weighted)
        });
    }

    #[test]
    fn gradcheck_full_model_tied_gqa_masked() {
        // Every parameter tensor of a tied GQA model, a few entries
        // each, against finite differences of the masked loss. This
        // covers the tied-embedding gradient (input lookup + output
        // head into one leaf) and masked-row gradient zeroing.
        let mut cfg = LlamaConfig::new(16, 8, 16, 2, 2);
        cfg.n_kv_head = 1;
        cfg.ffn_dim = 24;
        cfg.tied_embeddings = true;
        let model = Llama::new(cfg, &mut Rng::new(9)).unwrap();
        let sequence = MaskedSequence::with_prompt_len(vec![3, 5, 7, 9, 11, 13], 2).unwrap();

        let mut tape = Tape::new();
        let (loss_id, leaf_ids) = model.masked_loss_id(&mut tape, &sequence).unwrap();
        tape.backward(loss_id).unwrap();
        let analytic: Vec<Vec<f32>> = leaf_ids
            .iter()
            .map(|&id| tape.grad(id).unwrap().to_vec())
            .collect();

        let eps = 1e-3f32;
        for (p, param) in model.params().iter().enumerate() {
            let mut indices = vec![0, param.data.len() / 2, param.data.len() - 1];
            indices.dedup();
            for i in indices {
                let eval = |delta: f32| -> f32 {
                    let mut perturbed = model.clone();
                    perturbed.params_mut()[p].data[i] += delta;
                    perturbed.loss_masked(&sequence).unwrap()
                };
                let numeric = (eval(eps) - eval(-eps)) / (2.0 * eps);
                let exact = analytic[p][i];
                let tol = 1e-2 + 1e-2 * exact.abs();
                assert!(
                    (numeric - exact).abs() <= tol,
                    "param {} element {i}: analytic {exact}, numeric {numeric}",
                    param.name
                );
            }
        }
    }

    #[test]
    fn rms_norm_properties() {
        let mut tape = Tape::new();
        let x = tape
            .leaf(vec![3.0, -1.0, 0.5, 2.0, 4.0, 4.0, 4.0, 4.0], vec![2, 4])
            .unwrap();
        let w = tape.leaf(vec![1.0; 4], vec![4]).unwrap();
        let y = tape.rms_norm(x, w, 1e-6).unwrap();
        let y = tape.data(y).unwrap().to_vec();
        // Unit RMS per row (gain 1, negligible eps).
        for row in y.chunks_exact(4) {
            let rms = (row.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
            assert!((rms - 1.0).abs() < 1e-5, "row rms {rms}");
        }
        // No mean subtraction: a constant row normalizes to ~[1,1,1,1],
        // where layer norm would give zeros.
        assert!(y[4..].iter().all(|&v| (v - 1.0).abs() < 1e-5), "{y:?}");

        // Scale invariance for positive scale, and gain linearity.
        let scaled = tape.leaf(vec![21.0, -7.0, 3.5, 14.0], vec![1, 4]).unwrap();
        let y_scaled = tape.rms_norm(scaled, w, 1e-6).unwrap();
        assert!(max_abs_diff(tape.data(y_scaled).unwrap(), &y[..4]) < 1e-5);
        let w2 = tape.leaf(vec![2.0; 4], vec![4]).unwrap();
        let x1 = tape.leaf(vec![3.0, -1.0, 0.5, 2.0], vec![1, 4]).unwrap();
        let y2 = tape.rms_norm(x1, w2, 1e-6).unwrap();
        let doubled: Vec<f32> = y[..4].iter().map(|v| 2.0 * v).collect();
        assert!(max_abs_diff(tape.data(y2).unwrap(), &doubled) < 1e-6);
        // Zero row stays zero; bad shapes/eps are errors.
        let zero = tape.leaf(vec![0.0; 4], vec![1, 4]).unwrap();
        let yz = tape.rms_norm(zero, w, 1e-5).unwrap();
        assert_eq!(tape.data(yz).unwrap(), &[0.0; 4]);
        let bad_w = tape.leaf(vec![1.0; 3], vec![3]).unwrap();
        assert!(tape.rms_norm(x1, bad_w, 1e-5).is_err());
        assert!(tape.rms_norm(x1, w, -1.0).is_err());
    }

    #[test]
    fn silu_properties() {
        let mut tape = Tape::new();
        let x = tape.leaf(vec![0.0, 20.0, -20.0, 1.0], vec![1, 4]).unwrap();
        let y = tape.silu(x).unwrap();
        let y = tape.data(y).unwrap();
        assert_eq!(y[0], 0.0);
        assert!((y[1] - 20.0).abs() < 1e-5, "silu(20) = {}", y[1]);
        assert!(y[2].abs() < 1e-6 && y[2] < 0.0, "silu(-20) = {}", y[2]);
        // silu(1) = sigmoid(1) = 0.7310586...
        assert!((y[3] - 0.731_058_6).abs() < 1e-6, "silu(1) = {}", y[3]);
    }

    #[test]
    fn rope_relative_position_norm_and_known_angle() {
        let rope_one = |v: &[f32], head_dim: usize, position: usize| -> Vec<f32> {
            let mut tape = Tape::new();
            let x = tape.leaf(v.to_vec(), vec![1, v.len()]).unwrap();
            let y = tape.rope(x, head_dim, 10_000.0, position).unwrap();
            tape.data(y).unwrap().to_vec()
        };
        // Known angle: head_dim 2, pair 0 has freq theta^0 = 1, so at
        // position 1, [1, 0] rotates by exactly 1 radian.
        let rotated = rope_one(&[1.0, 0.0], 2, 1);
        assert!((rotated[0] - 1.0f32.cos()).abs() < 1e-6, "{rotated:?}");
        assert!((rotated[1] - 1.0f32.sin()).abs() < 1e-6, "{rotated:?}");
        // Position 0 is the identity.
        let q = [0.5, -1.0, 2.0, 0.3, 1.5, -0.7, -2.0, 0.9];
        assert_eq!(rope_one(&q, 8, 0), q.to_vec());

        // Relative-position property: rope(q, m) . rope(k, n) depends
        // only on m - n. This is the whole point of RoPE.
        let k = [1.1, 0.4, -0.6, 1.8, -0.2, 2.2, 0.7, -1.3];
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let d_5_2 = dot(&rope_one(&q, 8, 5), &rope_one(&k, 8, 2));
        let d_9_6 = dot(&rope_one(&q, 8, 9), &rope_one(&k, 8, 6));
        let d_3_0 = dot(&rope_one(&q, 8, 3), &rope_one(&k, 8, 0));
        assert!((d_5_2 - d_9_6).abs() < 1e-5, "{d_5_2} vs {d_9_6}");
        assert!((d_5_2 - d_3_0).abs() < 1e-5, "{d_5_2} vs {d_3_0}");
        // A different offset really is a different dot product.
        let d_4_2 = dot(&rope_one(&q, 8, 4), &rope_one(&k, 8, 2));
        assert!((d_5_2 - d_4_2).abs() > 1e-3, "{d_5_2} vs {d_4_2}");
        // Norm preservation (orthogonal rotation).
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm(&rope_one(&q, 8, 7)) - norm(&q)).abs() < 1e-5);
        // Multi-head rows rotate each head chunk independently, and
        // start_position offsets rows: row 0 at start 5 equals the
        // single-row rotation at position 5.
        let mut tape = Tape::new();
        let two_heads: Vec<f32> = q.iter().chain(k.iter()).copied().collect();
        let x = tape.leaf(two_heads, vec![1, 16]).unwrap();
        let y = tape.rope(x, 8, 10_000.0, 5).unwrap();
        let y = tape.data(y).unwrap().to_vec();
        assert!(max_abs_diff(&y[..8], &rope_one(&q, 8, 5)) < 1e-6);
        assert!(max_abs_diff(&y[8..], &rope_one(&k, 8, 5)) < 1e-6);
        // Bad head_dim / theta are errors.
        let x = tape.leaf(vec![0.0; 8], vec![1, 8]).unwrap();
        assert!(tape.rope(x, 3, 10_000.0, 0).is_err());
        assert!(tape.rope(x, 6, 10_000.0, 0).is_err()); // does not divide 8
        assert!(tape.rope(x, 8, 0.0, 0).is_err());
    }

    #[test]
    fn kv_cache_matches_forward_and_uncached_including_slide() {
        // vocab < EOS_ID, so generation never stops early on <eos>;
        // context 8 with 20 generated tokens forces window slides.
        // GQA + tied, the combination most likely to diverge.
        let mut cfg = LlamaConfig::new(64, 8, 32, 2, 4);
        cfg.n_kv_head = 2;
        cfg.tied_embeddings = true;
        let model = Llama::new(cfg, &mut Rng::new(3)).unwrap();

        // Step-by-step: cached logits equal the full forward's last row.
        let tokens = [5usize, 9, 2, 40, 17, 63, 0, 21];
        let mut cache = model.new_cache();
        for (i, &token) in tokens.iter().enumerate() {
            let cached = model.decode_step(&mut cache, token).unwrap();
            let full = model.logits(&tokens[..=i]).unwrap();
            let last = &full[full.len() - 64..];
            assert!(
                max_abs_diff(&cached, last) < 1e-4,
                "position {i}: cached vs full diff {}",
                max_abs_diff(&cached, last)
            );
        }
        assert_eq!(cache.len(), 8);
        // Full cache / wrong config / bad token are errors and leave
        // the cache unchanged.
        assert!(model.decode_step(&mut cache, 1).is_err());
        assert_eq!(cache.len(), 8);
        let mut other_cache = Llama::new(tiny_config(), &mut Rng::new(3))
            .unwrap()
            .new_cache();
        assert!(model.decode_step(&mut other_cache, 1).is_err());
        cache.clear();
        assert!(cache.is_empty());
        assert!(model.decode_step(&mut cache, 64).is_err());
        assert!(model.prefill(&mut cache, &[1, 2, 999]).is_err());
        assert!(cache.is_empty());
        assert!(model.prefill(&mut cache, &[]).is_err());

        // Greedy generation: cached == uncached, across slides.
        let prompt = [5usize, 9, 2];
        let cached = model
            .generate(&prompt, 20, 0.0, 0, &mut Rng::new(1))
            .unwrap();
        let uncached = model
            .generate_uncached(&prompt, 20, 0.0, 0, &mut Rng::new(1))
            .unwrap();
        assert_eq!(cached.len(), 20);
        assert_eq!(cached, uncached);
        // Sampled generation is deterministic for a fixed seed.
        let sampled_a = model
            .generate(&prompt, 12, 0.8, 10, &mut Rng::new(42))
            .unwrap();
        let sampled_b = model
            .generate(&prompt, 12, 0.8, 10, &mut Rng::new(42))
            .unwrap();
        assert_eq!(sampled_a, sampled_b);
        assert!(model.generate(&[], 4, 0.0, 0, &mut Rng::new(1)).is_err());
    }

    #[test]
    fn masked_loss_semantics() {
        let model = Llama::new(tiny_config(), &mut Rng::new(11)).unwrap();
        let tokens = vec![5usize, 6, 7, 8, 9, 10];
        // All-true mask is plain loss.
        let plain = model.loss(&tokens).unwrap();
        let unmasked = model
            .loss_masked(&MaskedSequence::unmasked(tokens.clone()))
            .unwrap();
        assert!((plain - unmasked).abs() < 1e-6, "{plain} vs {unmasked}");
        // A masked-out final target contributes nothing: changing it
        // cannot change the loss (it is never an input either).
        let mask = vec![true, true, true, true, true, false];
        let a = MaskedSequence::new(tokens.clone(), mask.clone()).unwrap();
        let mut changed = tokens.clone();
        *changed.last_mut().unwrap() = 63;
        let b = MaskedSequence::new(changed, mask).unwrap();
        assert!((model.loss_masked(&a).unwrap() - model.loss_masked(&b).unwrap()).abs() < 1e-6);
        // Nothing contributing is an error, for loss and training.
        let all_masked = MaskedSequence::with_prompt_len(vec![1, 2, 3], 3).unwrap();
        assert!(model.loss_masked(&all_masked).is_err());
        let mut model = model.clone();
        assert!(model
            .train_on_masked_sequences(&[all_masked], 1, 0.01, 42, |_, _| {})
            .is_err());
    }

    #[test]
    fn tiny_overfit_qa_learns_exact_greedy_answer() {
        // Q&A-like data: shared prompt prefix, distinguishing prompt
        // token, then the answer; only answer tokens are targets.
        let qa: Vec<(Vec<usize>, Vec<usize>)> = vec![
            (vec![10, 11], vec![20, 21, 22]),
            (vec![10, 12], vec![23, 24, 25]),
            (vec![10, 13], vec![26, 27, 28]),
            (vec![10, 14], vec![20, 24, 28]),
        ];
        let mut sequences: Vec<MaskedSequence> = qa
            .iter()
            .map(|(prompt, answer)| {
                let mut tokens = prompt.clone();
                tokens.extend_from_slice(answer);
                MaskedSequence::with_prompt_len(tokens, prompt.len()).unwrap()
            })
            .collect();
        // A prompt-only sequence contributes nothing and is skipped.
        sequences.push(MaskedSequence::with_prompt_len(vec![10, 15], 2).unwrap());

        let cfg = LlamaConfig::new(32, 16, 32, 2, 4);
        let mut model = Llama::new(cfg, &mut Rng::new(42)).unwrap();
        let before: f32 = sequences[..4]
            .iter()
            .map(|s| model.loss_masked(s).unwrap())
            .sum::<f32>()
            / 4.0;
        let mut losses = Vec::new();
        // Generous epochs (as in the GPT masked-QA test): exact
        // greedy answers must sit in a deep basin, invariant to
        // ~1e-6 trajectory perturbations across platforms.
        let final_loss = model
            .train_on_masked_sequences(&sequences, 150, 0.01, 42, |_, loss| losses.push(loss))
            .unwrap();
        assert!(
            final_loss < before as f64 * 0.4,
            "masked loss {before} -> {final_loss}"
        );
        assert!(final_loss < 0.1, "final masked loss {final_loss}");
        for (prompt, answer) in &qa {
            let generated = model
                .generate(prompt, answer.len(), 0.0, 0, &mut Rng::new(1))
                .unwrap();
            assert_eq!(&generated, answer, "prompt {prompt:?}");
            // The uncached reference agrees.
            let uncached = model
                .generate_uncached(prompt, answer.len(), 0.0, 0, &mut Rng::new(1))
                .unwrap();
            assert_eq!(&uncached, answer, "prompt {prompt:?} (uncached)");
        }
    }

    #[test]
    fn from_params_round_trip_and_mismatch() {
        let mut cfg = tiny_config();
        cfg.tied_embeddings = true;
        let model = Llama::new(cfg, &mut Rng::new(13)).unwrap();
        let restored = Llama::from_params(cfg, model.params().to_vec()).unwrap();
        assert_eq!(
            model.logits(&[1, 2, 3]).unwrap(),
            restored.logits(&[1, 2, 3]).unwrap()
        );
        // Wrong name, wrong shape and wrong count are all errors.
        let mut params = model.params().to_vec();
        params[0].name = "tok_emb".into();
        assert!(Llama::from_params(cfg, params).is_err());
        let mut params = model.params().to_vec();
        params.pop();
        assert!(Llama::from_params(cfg, params).is_err());
        // Untied params do not fit a tied config (extra output.weight).
        let untied = Llama::new(tiny_config(), &mut Rng::new(13)).unwrap();
        assert!(Llama::from_params(cfg, untied.params().to_vec()).is_err());
    }

    #[test]
    fn train_options_step_advances_and_validates() {
        let cfg = LlamaConfig::new(32, 16, 32, 1, 4);
        let mut model = Llama::new(cfg, &mut Rng::new(17)).unwrap();
        let sequences = vec![vec![1usize, 2, 3, 4], vec![5usize, 6, 7, 8]];
        let mut options = LlamaTrainOptions::new(0.01);
        model
            .train_on_sequences_with_options(&sequences, 3, &mut options, 42, |_, _| {})
            .unwrap();
        assert_eq!(options.step, 6); // 3 epochs x 2 sequences
        let mut bad = LlamaTrainOptions::new(-1.0);
        assert!(model
            .train_on_sequences_with_options(&sequences, 1, &mut bad, 42, |_, _| {})
            .is_err());
    }
}
