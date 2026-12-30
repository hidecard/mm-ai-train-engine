//! Tiny GPT: a decoder-only Transformer language model, from scratch.
//!
//! Architecture (pre-LN, GPT-2 style), for a token sequence of length `T`:
//!
//! ```text
//! x = tok_emb[tokens] + pos_emb[0..T]              [T, d_model]
//! for each block:
//!     x = x + causal_multi_head_attention(layer_norm(x))
//!     x = x + mlp_gelu(layer_norm(x))              (hidden = 4 * d_model)
//! logits = layer_norm(x) @ head.weight + head.bias [T, vocab]
//! ```
//!
//! With tied embeddings ([`Gpt::new_with_tied_embeddings`]) there is
//! no `head.weight`: logits are `layer_norm(x) @ tok_emb^T +
//! head.bias`, so the embedding table doubles as the output head
//! (saving `d_model * vocab_size` parameters). The bias is kept.
//!
//! Attention is scaled dot-product with a causal mask, computed with the
//! tape ops (matmul / transpose / scale / add-mask / row-softmax), split
//! into heads with column slices and rejoined by concatenation. Training
//! is next-token cross-entropy with AdamW and global-norm gradient
//! clipping. Everything is deterministic for a fixed seed.
//!
//! Generation ([`Gpt::generate`]) uses a per-layer KV cache
//! ([`KvCache`]): each new token is decoded incrementally against the
//! cached keys/values instead of recomputing the whole prefix.
//! [`Gpt::generate_uncached`] keeps the original full-prefix path as a
//! reference; both produce the same greedy output, including when the
//! context window slides (see `generate` for how sliding is handled).
//!
//! Training optionally masks the loss per token ([`MaskedSequence`]):
//! only unmasked tokens contribute as targets, which is what Q&A
//! fine-tuning wants — condition on the question, learn the answer.
//!
//! This is a *tiny* CPU model for learning and small personal datasets —
//! it is not an LLM and will not become one by training longer on a laptop.

use crate::error::{shape_err, Error, Result};
use crate::nn::{check_param_total, Param};
use crate::optim::{AdamW, Optimizer};
use crate::rng::Rng;
use crate::schedule::{clip_grad_norm, LrSchedule};
use crate::tape::{Tape, TensorId};
use crate::tokenizer::EOS_ID;

/// Hyper-parameters of a [`Gpt`] model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GptConfig {
    pub vocab_size: usize,
    /// Maximum sequence length (position embedding table size).
    pub context: usize,
    pub d_model: usize,
    pub n_layer: usize,
    pub n_head: usize,
}

impl GptConfig {
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.context == 0 || self.d_model == 0 {
            return shape_err(format!("gpt config dims must be non-zero: {self:?}"));
        }
        if self.n_layer == 0 || self.n_head == 0 {
            return shape_err(format!(
                "gpt config needs at least 1 layer and 1 head: {self:?}"
            ));
        }
        if self.d_model % self.n_head != 0 {
            return shape_err(format!(
                "d_model {} must divide evenly into {} heads",
                self.d_model, self.n_head
            ));
        }
        if self.n_layer > 4096 {
            return shape_err(format!(
                "gpt n_layer {} is implausibly large (limit 4096)",
                self.n_layer
            ));
        }
        // Total parameters, checked: config dims come from model
        // files, and Gpt::new allocates every parameter up front.
        let (v, ctx, d, layers) = (self.vocab_size, self.context, self.d_model, self.n_layer);
        let total = (|| {
            let d2 = d.checked_mul(d)?;
            // Per block: 2 layer norms (4d), q/k/v/proj (4*(d^2+d)),
            // fc (4d^2+4d), mlp proj (4d^2+d).
            let per_layer = 12usize
                .checked_mul(d2)?
                .checked_add(13usize.checked_mul(d)?)?;
            v.checked_mul(d)? // tok_emb
                .checked_add(ctx.checked_mul(d)?)? // pos_emb
                .checked_add(layers.checked_mul(per_layer)?)?
                .checked_add(2usize.checked_mul(d)?)? // ln_f
                .checked_add(d.checked_mul(v)?)? // head weight
                .checked_add(v) // head bias
        })();
        check_param_total(total, "gpt config")
    }

    pub fn head_dim(&self) -> usize {
        if self.n_head == 0 {
            return 0;
        }
        self.d_model / self.n_head
    }
}

/// A token sequence with a per-token loss mask, for training where only
/// some tokens should be learned as targets (Q&A: learn the answer,
/// merely condition on the question).
///
/// `loss_mask[i]` says whether `tokens[i]` contributes to the loss **as
/// a target** — i.e. whether the prediction made at position `i - 1`
/// is scored against it. Two consequences worth knowing:
///
/// - `loss_mask[0]` is never used (nothing predicts the first token).
/// - The first answer token *does* contribute when it is unmasked,
///   even though it is predicted from the last prompt token. So for a
///   prompt of length `P` followed by an answer, the mask is
///   `false` for the first `P` tokens and `true` for the rest —
///   exactly what [`MaskedSequence::with_prompt_len`] builds.
///
/// Masked tokens still act as *inputs*: they are attended to and
/// condition later predictions. Masking removes their loss/gradient
/// contribution as targets, not their presence in the context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskedSequence {
    pub tokens: Vec<usize>,
    /// Same length as `tokens`; see the type docs for the semantics.
    pub loss_mask: Vec<bool>,
}

impl MaskedSequence {
    /// Build from tokens and a same-length mask (`true` = contributes
    /// as a target).
    pub fn new(tokens: Vec<usize>, loss_mask: Vec<bool>) -> Result<Self> {
        if tokens.len() != loss_mask.len() {
            return shape_err(format!(
                "masked sequence: {} tokens but {} mask entries",
                tokens.len(),
                loss_mask.len()
            ));
        }
        Ok(Self { tokens, loss_mask })
    }

    /// Every token contributes — plain-text training, unchanged.
    pub fn unmasked(tokens: Vec<usize>) -> Self {
        let loss_mask = vec![true; tokens.len()];
        Self { tokens, loss_mask }
    }

    /// The first `prompt_len` tokens are prompt (masked out as
    /// targets); the remaining tokens — answer plus `<eos>` — are
    /// learned. `prompt_len` may equal the token count (nothing to
    /// learn; training skips such a sequence) but not exceed it.
    pub fn with_prompt_len(tokens: Vec<usize>, prompt_len: usize) -> Result<Self> {
        if prompt_len > tokens.len() {
            return shape_err(format!(
                "masked sequence: prompt_len {prompt_len} exceeds {} tokens",
                tokens.len()
            ));
        }
        let loss_mask = (0..tokens.len()).map(|i| i >= prompt_len).collect();
        Ok(Self { tokens, loss_mask })
    }

    /// How many tokens actually contribute to the loss as targets
    /// (unmasked tokens after the first position).
    pub fn contributing_targets(&self) -> usize {
        self.loss_mask.iter().skip(1).filter(|&&m| m).count()
    }

    /// The sub-sequence `tokens[start..end]` with its mask slice.
    /// Used when a long sequence is split into context windows; note
    /// the first token of a window becomes pure context (its mask
    /// entry is then the never-used position-0 entry).
    fn window(&self, start: usize, end: usize) -> MaskedSequence {
        MaskedSequence {
            tokens: self.tokens[start..end].to_vec(),
            loss_mask: self.loss_mask[start..end].to_vec(),
        }
    }
}

/// Per-run training options for the `train_*_with_options` helpers:
/// an [`LrSchedule`] over optimizer updates plus the gradient-clipping
/// cap. Reuse the same options across calls to keep counting steps;
/// set `step` from a checkpoint to resume the schedule where it left off.
///
/// The defaults match the plain `train_on_*` helpers exactly: constant
/// rate, clipping at global norm 1.0, AdamW weight decay 0.01.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GptTrainOptions {
    /// Learning-rate schedule, indexed by `step`.
    pub schedule: LrSchedule,
    /// Base (peak) learning rate the schedule scales.
    pub base_lr: f32,
    /// Global-norm gradient clipping cap per step; `0.0` disables
    /// clipping (the `train_step` convention).
    pub grad_clip: f32,
    /// AdamW decoupled weight decay.
    pub weight_decay: f32,
    /// Optimizer updates already taken in this run (the schedule index
    /// of the next update). Advanced by the training helpers.
    pub step: u64,
}

impl GptTrainOptions {
    /// Constant rate `base_lr`, clipping at 1.0, weight decay 0.01 —
    /// the plain helpers' behaviour, ready to customize.
    pub fn new(base_lr: f32) -> Self {
        Self {
            schedule: LrSchedule::Constant,
            base_lr,
            grad_clip: 1.0,
            weight_decay: 0.01,
            step: 0,
        }
    }

    pub fn with_schedule(mut self, schedule: LrSchedule) -> Self {
        self.schedule = schedule;
        self
    }

    pub fn with_grad_clip(mut self, grad_clip: f32) -> Self {
        self.grad_clip = grad_clip;
        self
    }

    /// Start counting from `step` instead of 0 (checkpoint resume).
    pub fn with_start_step(mut self, step: u64) -> Self {
        self.step = step;
        self
    }

    pub(crate) fn validate(&self) -> Result<()> {
        self.schedule.validate()?;
        if !self.base_lr.is_finite() || self.base_lr < 0.0 {
            return shape_err(format!(
                "gpt train options: base_lr must be finite and >= 0, got {}",
                self.base_lr
            ));
        }
        if !self.grad_clip.is_finite() || self.grad_clip < 0.0 {
            return shape_err(format!(
                "gpt train options: grad_clip must be finite and >= 0 (0 disables), got {}",
                self.grad_clip
            ));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return shape_err(format!(
                "gpt train options: weight_decay must be finite and >= 0, got {}",
                self.weight_decay
            ));
        }
        Ok(())
    }
}

/// Stateful text-training run: everything besides the weights that
/// determines the next update, kept across calls so a run can be
/// checkpointed and resumed bit-exactly (see
/// [`crate::checkpoint::save_gpt_train_checkpoint`]).
///
/// The plain `train_*_with_options` helpers build a fresh state from
/// `(options, seed)` per call; the `*_with_state` helpers take this
/// struct instead, so the AdamW moments, the shuffle/window RNG, the
/// schedule step, the completed-epoch count and the current sequence
/// order all survive between calls. `order` is the permutation the
/// last epoch trained in (the next epoch shuffles *it*, not the
/// identity, exactly as an uninterrupted run does); it is empty
/// before the first epoch and must be a permutation of
/// `0..sequences.len()` afterwards — resuming onto a different
/// number of sequences is an error, not a silent reshuffle.
#[derive(Debug, Clone)]
pub struct TextTrainState {
    /// Schedule / base lr / clipping / weight decay / step counter.
    pub options: GptTrainOptions,
    /// AdamW optimizer with its moment buffers and step count.
    pub optimizer: AdamW,
    /// Shuffle + random-window RNG.
    pub rng: Rng,
    /// Epochs completed so far in this run.
    pub epoch: u64,
    /// Sequence order of the last epoch (empty before the first).
    pub order: Vec<usize>,
}

impl TextTrainState {
    /// Fresh state: AdamW at the scheduled rate for `options.step`,
    /// RNG seeded with `seed`, no epochs done, identity order.
    pub fn new(options: GptTrainOptions, seed: u64) -> Self {
        let optimizer = AdamW::new(options.schedule.lr_at(options.step, options.base_lr))
            .with_weight_decay(options.weight_decay);
        Self {
            options,
            optimizer,
            rng: Rng::new(seed),
            epoch: 0,
            order: Vec::new(),
        }
    }

    /// Validate (or initialize) `order` for `num_sequences`
    /// sequences. An empty order becomes the identity; a non-empty
    /// one must be a permutation of `0..num_sequences`.
    pub(crate) fn prepare_order(&mut self, num_sequences: usize) -> Result<()> {
        if self.order.is_empty() {
            self.order = (0..num_sequences).collect();
            return Ok(());
        }
        validate_order(&self.order, num_sequences)
    }
}

/// `order` must be a permutation of `0..num_sequences`.
pub(crate) fn validate_order(order: &[usize], num_sequences: usize) -> Result<()> {
    if order.len() != num_sequences {
        return shape_err(format!(
            "train state order has {} entries but {} sequences were given; \
             exact resume needs the same sequences in the same order",
            order.len(),
            num_sequences
        ));
    }
    let mut seen = vec![false; num_sequences];
    for &index in order {
        if index >= num_sequences || seen[index] {
            return shape_err(format!(
                "train state order {order:?} is not a permutation of 0..{num_sequences}"
            ));
        }
        seen[index] = true;
    }
    Ok(())
}

/// Per-layer key/value cache for incremental decoding.
///
/// Created by [`Gpt::new_cache`], filled one token at a time by
/// [`Gpt::decode_step`] / [`Gpt::prefill`]. The cache holds, for every
/// layer, the K and V row of each token decoded so far, so decoding a
/// new token costs O(context) attention work instead of recomputing
/// the whole prefix. Memory is
/// `2 * n_layer * len * d_model` floats.
///
/// A cache is tied to the model (config *and* weights) that filled it:
/// do not reuse it with a different model, and discard it if the
/// weights change (e.g. after a training step). Using it with a model
/// of a different config is an error.
#[derive(Debug, Clone)]
pub struct KvCache {
    config: GptConfig,
    /// `keys[layer]` is flat `[len, d_model]`, one row per token.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    len: usize,
}

impl KvCache {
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

/// Parameter indices of one Transformer block inside [`Gpt::params`].
#[derive(Debug, Clone, Copy)]
struct Block {
    ln1_w: usize,
    ln1_b: usize,
    q_w: usize,
    q_b: usize,
    k_w: usize,
    k_b: usize,
    v_w: usize,
    v_b: usize,
    attn_proj_w: usize,
    attn_proj_b: usize,
    ln2_w: usize,
    ln2_b: usize,
    fc_w: usize,
    fc_b: usize,
    mlp_proj_w: usize,
    mlp_proj_b: usize,
}

#[derive(Debug, Clone)]
pub struct Gpt {
    config: GptConfig,
    params: Vec<Param>,
    blocks: Vec<Block>,
    tok_emb: usize,
    pos_emb: usize,
    ln_f_w: usize,
    ln_f_b: usize,
    /// `None` when embeddings are tied (no `head.weight` param).
    head_w: Option<usize>,
    head_b: usize,
}

const LN_EPS: f32 = 1e-5;

impl Gpt {
    /// Build a randomly initialized model (GPT-2 style init: normal(0, 0.02),
    /// residual projections scaled by `1/sqrt(2 * n_layer)`).
    pub fn new(config: GptConfig, rng: &mut Rng) -> Result<Self> {
        Self::new_with_tied_embeddings(config, rng, false)
    }

    /// Like [`Gpt::new`], optionally with tied embeddings: no
    /// `head.weight` parameter, logits computed as
    /// `layer_norm(x) @ tok_emb^T + head.bias`. Every other
    /// parameter is initialized exactly as in the untied model for
    /// the same seed (the head weight was the last RNG draw).
    pub fn new_with_tied_embeddings(
        config: GptConfig,
        rng: &mut Rng,
        tied_embeddings: bool,
    ) -> Result<Self> {
        config.validate()?;
        let d = config.d_model;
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

        let tok_emb = add(
            &mut params,
            "tok_emb".into(),
            vec![config.vocab_size, d],
            normal(rng, config.vocab_size * d, 0.02),
        );
        let pos_emb = add(
            &mut params,
            "pos_emb".into(),
            vec![config.context, d],
            normal(rng, config.context * d, 0.02),
        );

        let residual_std = 0.02 / (2.0 * config.n_layer as f32).sqrt();
        let mut blocks = Vec::with_capacity(config.n_layer);
        for layer in 0..config.n_layer {
            let p = format!("block{layer}");
            let ln = |params: &mut Vec<Param>, name: &str| -> (usize, usize) {
                let w = add(params, format!("{p}.{name}.weight"), vec![d], vec![1.0; d]);
                let b = add(params, format!("{p}.{name}.bias"), vec![d], vec![0.0; d]);
                (w, b)
            };
            let linear = |params: &mut Vec<Param>,
                          rng: &mut Rng,
                          name: &str,
                          in_dim: usize,
                          out_dim: usize,
                          std: f32|
             -> (usize, usize) {
                let w = add(
                    params,
                    format!("{p}.{name}.weight"),
                    vec![in_dim, out_dim],
                    normal(rng, in_dim * out_dim, std),
                );
                let b = add(
                    params,
                    format!("{p}.{name}.bias"),
                    vec![out_dim],
                    vec![0.0; out_dim],
                );
                (w, b)
            };
            let (ln1_w, ln1_b) = ln(&mut params, "ln1");
            let (q_w, q_b) = linear(&mut params, rng, "attn.q", d, d, 0.02);
            let (k_w, k_b) = linear(&mut params, rng, "attn.k", d, d, 0.02);
            let (v_w, v_b) = linear(&mut params, rng, "attn.v", d, d, 0.02);
            let (attn_proj_w, attn_proj_b) =
                linear(&mut params, rng, "attn.proj", d, d, residual_std);
            let (ln2_w, ln2_b) = ln(&mut params, "ln2");
            let (fc_w, fc_b) = linear(&mut params, rng, "mlp.fc", d, 4 * d, 0.02);
            let (mlp_proj_w, mlp_proj_b) =
                linear(&mut params, rng, "mlp.proj", 4 * d, d, residual_std);
            blocks.push(Block {
                ln1_w,
                ln1_b,
                q_w,
                q_b,
                k_w,
                k_b,
                v_w,
                v_b,
                attn_proj_w,
                attn_proj_b,
                ln2_w,
                ln2_b,
                fc_w,
                fc_b,
                mlp_proj_w,
                mlp_proj_b,
            });
        }

        let ln_f_w = add(&mut params, "ln_f.weight".into(), vec![d], vec![1.0; d]);
        let ln_f_b = add(&mut params, "ln_f.bias".into(), vec![d], vec![0.0; d]);
        let head_w = if tied_embeddings {
            None
        } else {
            Some(add(
                &mut params,
                "head.weight".into(),
                vec![d, config.vocab_size],
                normal(rng, d * config.vocab_size, 0.02),
            ))
        };
        let head_b = add(
            &mut params,
            "head.bias".into(),
            vec![config.vocab_size],
            vec![0.0; config.vocab_size],
        );

        Ok(Self {
            config,
            params,
            blocks,
            tok_emb,
            pos_emb,
            ln_f_w,
            ln_f_b,
            head_w,
            head_b,
        })
    }

    /// Rebuild a model from a config + saved parameters, validating every
    /// name and shape against a fresh model of that config.
    pub fn from_params(config: GptConfig, params: Vec<Param>) -> Result<Self> {
        Self::from_params_with_tied_embeddings(config, params, false)
    }

    /// [`Gpt::from_params`] for a tied-embedding model (params have
    /// no `head.weight`). Passing untied params here, or tied params
    /// to [`Gpt::from_params`], is a param-count/name error.
    pub fn from_params_with_tied_embeddings(
        config: GptConfig,
        params: Vec<Param>,
        tied_embeddings: bool,
    ) -> Result<Self> {
        let mut model = Self::new_with_tied_embeddings(config, &mut Rng::new(0), tied_embeddings)?;
        if model.params.len() != params.len() {
            return shape_err(format!(
                "gpt params: file has {}, config {config:?} needs {}",
                params.len(),
                model.params.len()
            ));
        }
        for (dst, src) in model.params.iter_mut().zip(&params) {
            if dst.name != src.name || dst.shape != src.shape {
                return shape_err(format!(
                    "gpt param mismatch: file has {} {:?}, config expects {} {:?}",
                    src.name, src.shape, dst.name, dst.shape
                ));
            }
            dst.data.copy_from_slice(&src.data);
            dst.zero_grad();
        }
        Ok(model)
    }

    pub fn config(&self) -> GptConfig {
        self.config
    }

    /// Whether the output head reuses `tok_emb` (no `head.weight`).
    pub fn tied_embeddings(&self) -> bool {
        self.head_w.is_none()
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

    /// Forward pass on a tape. `tokens` length must be `1..=context`.
    /// Returns `(logits_id [T, vocab], param_leaf_ids)` with leaf ids in
    /// `params()` order, like [`crate::nn::Mlp::forward`].
    pub fn forward(&self, tape: &mut Tape, tokens: &[usize]) -> Result<(TensorId, Vec<TensorId>)> {
        let cfg = self.config;
        if tokens.is_empty() || tokens.len() > cfg.context {
            return shape_err(format!(
                "gpt forward: sequence length {} outside 1..={}",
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
        let positions: Vec<usize> = (0..t).collect();
        let tok = tape.embedding(leaf[self.tok_emb], tokens)?;
        let pos = tape.embedding(leaf[self.pos_emb], &positions)?;
        let mut x = tape.add(tok, pos)?;

        for block in &self.blocks {
            // x = x + attention(ln1(x))
            let h = tape.layer_norm(x, leaf[block.ln1_w], leaf[block.ln1_b], LN_EPS)?;
            let attn = self.attention(tape, &leaf, block, h, t)?;
            x = tape.add(x, attn)?;
            // x = x + mlp(ln2(x))
            let h = tape.layer_norm(x, leaf[block.ln2_w], leaf[block.ln2_b], LN_EPS)?;
            let fc = tape.matmul(h, leaf[block.fc_w])?;
            let fc = tape.add(fc, leaf[block.fc_b])?;
            let fc = tape.gelu(fc)?;
            let mlp = tape.matmul(fc, leaf[block.mlp_proj_w])?;
            let mlp = tape.add(mlp, leaf[block.mlp_proj_b])?;
            x = tape.add(x, mlp)?;
        }

        let x = tape.layer_norm(x, leaf[self.ln_f_w], leaf[self.ln_f_b], LN_EPS)?;
        let logits = match self.head_w {
            Some(head_w) => tape.matmul(x, leaf[head_w])?,
            // Tied: logits = x @ tok_emb^T. The embedding leaf is
            // shared with the input lookup, so both gradient paths
            // accumulate into the one parameter.
            None => {
                let emb_t = tape.transpose(leaf[self.tok_emb])?;
                tape.matmul(x, emb_t)?
            }
        };
        let logits = tape.add(logits, leaf[self.head_b])?;
        Ok((logits, leaf))
    }

    /// Causal multi-head self-attention over `h [T, d_model]`.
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
        let project = |tape: &mut Tape, w: usize, b: usize| -> Result<TensorId> {
            let y = tape.matmul(h, leaf[w])?;
            tape.add(y, leaf[b])
        };
        let q = project(tape, block.q_w, block.q_b)?;
        let k = project(tape, block.k_w, block.k_b)?;
        let v = project(tape, block.v_w, block.v_b)?;

        // Causal mask: 0 on/below the diagonal, -1e9 above it.
        let mut mask = vec![0.0f32; t * t];
        for i in 0..t {
            for j in (i + 1)..t {
                mask[i * t + j] = -1e9;
            }
        }
        let mask_id = tape.leaf(mask, vec![t, t])?;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut joined: Option<TensorId> = None;
        for head in 0..cfg.n_head {
            let (start, end) = (head * head_dim, (head + 1) * head_dim);
            let q_h = tape.slice_cols(q, start, end)?; // [T, head_dim]
            let k_h = tape.slice_cols(k, start, end)?;
            let v_h = tape.slice_cols(v, start, end)?;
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
        let out = tape.matmul(joined, leaf[block.attn_proj_w])?;
        tape.add(out, leaf[block.attn_proj_b])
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
    fn masked_loss_id(
        &self,
        tape: &mut Tape,
        sequence: &MaskedSequence,
    ) -> Result<(TensorId, Vec<TensorId>)> {
        let tokens = &sequence.tokens;
        if tokens.len() < 2 {
            return shape_err("gpt loss/train_step needs at least 2 tokens");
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
                "gpt masked loss: no unmasked target tokens (mask masks out every target)",
            );
        }
        let (logits, leaf_ids) = self.forward(tape, &tokens[..rows])?;
        if contributing == rows {
            // Nothing masked: the original plain-text path, bit for bit.
            let loss_id = tape.softmax_cross_entropy(logits, &tokens[1..])?;
            return Ok((loss_id, leaf_ids));
        }
        // Masked rows: zero their logits before cross-entropy. A zero
        // logit row has uniform softmax, so its cross-entropy is the
        // constant ln(vocab) whatever the target, and the gradient
        // reaching the real logits is multiplied by the same 0 — the
        // masked target contributes neither loss nor gradient. The
        // tape loss is the mean over all `rows`; rescale it to the
        // mean over contributing rows and subtract the constant the
        // masked rows added:
        //   loss = rows/contributing * tape_loss
        //          - (rows - contributing)/contributing * ln(vocab)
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

    /// One training step like [`Gpt::train_step`], but only unmasked
    /// tokens contribute to the loss as targets (see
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
        options: &mut GptTrainOptions,
    ) -> Result<f32> {
        optimizer.set_lr(options.schedule.lr_at(options.step, options.base_lr));
        let loss = self.train_step_masked(sequence, optimizer, options.grad_clip)?;
        options.step += 1;
        Ok(loss)
    }

    /// Train on a token stream for `epochs` passes. Equivalent to
    /// [`Gpt::train_on_sequences`] with one sequence.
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

    /// [`Gpt::train_on_tokens`] with an LR schedule and clipping cap from
    /// `options` (see [`GptTrainOptions`]). `options.step` advances by
    /// one per optimizer update, across epochs and across calls.
    pub fn train_on_tokens_with_options(
        &mut self,
        tokens: &[usize],
        epochs: usize,
        options: &mut GptTrainOptions,
        seed: u64,
        on_epoch: impl FnMut(usize, f64),
    ) -> Result<f64> {
        self.train_on_sequences_with_options(&[tokens.to_vec()], epochs, options, seed, on_epoch)
    }

    /// Train on independent token sequences (e.g. one Q&A document each)
    /// for `epochs` passes. Each sequence is one training step, or split
    /// into `context + 1` windows (random offset per epoch) when longer.
    /// Sequences are shuffled deterministically per epoch, so the model
    /// learns to condition on the sequence content, not its position in
    /// a concatenated stream. `on_epoch` is called with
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

    /// [`Gpt::train_on_sequences`] with an LR schedule and clipping cap
    /// from `options` (see [`GptTrainOptions`]).
    pub fn train_on_sequences_with_options(
        &mut self,
        sequences: &[Vec<usize>],
        epochs: usize,
        options: &mut GptTrainOptions,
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
    /// each, prompt masked out via [`MaskedSequence::with_prompt_len`])
    /// for `epochs` passes. Same loop as [`Gpt::train_on_sequences`]:
    /// deterministic per-epoch shuffle, sequences longer than
    /// `context + 1` split into random-offset windows (tokens and mask
    /// sliced together). A sequence or window with no contributing
    /// target (e.g. prompt-only) is skipped; it is an error if no
    /// sequence contributes at all. Each step's loss is the mean over
    /// that step's contributing targets, and `on_epoch` receives the
    /// mean of step losses. Returns the final epoch mean loss.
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
            &mut GptTrainOptions::new(lr),
            seed,
            on_epoch,
        )
    }

    /// [`Gpt::train_on_masked_sequences`] with an LR schedule and
    /// clipping cap from `options`: before every optimizer update the
    /// rate is set to `options.schedule.lr_at(options.step,
    /// options.base_lr)` and `options.step` advances. That makes the
    /// schedule span the whole run (all epochs), and a resumed run only
    /// needs its saved step counter to continue at the right rate.
    ///
    /// Note this builds a *fresh* optimizer and RNG from `seed` per
    /// call, so splitting a run across calls is not an exact resume;
    /// use [`Gpt::train_on_masked_sequences_with_state`] (and a
    /// checkpoint) for that.
    pub fn train_on_masked_sequences_with_options(
        &mut self,
        sequences: &[MaskedSequence],
        epochs: usize,
        options: &mut GptTrainOptions,
        seed: u64,
        on_epoch: impl FnMut(usize, f64),
    ) -> Result<f64> {
        let mut state = TextTrainState::new(*options, seed);
        let loss =
            self.train_on_masked_sequences_with_state(sequences, epochs, &mut state, on_epoch)?;
        *options = state.options;
        Ok(loss)
    }

    /// [`Gpt::train_on_masked_sequences`] driven by a persistent
    /// [`TextTrainState`]: optimizer moments, RNG, schedule step,
    /// epoch count and sequence order carry across calls, so
    /// training `N` epochs, checkpointing the state (see
    /// [`crate::checkpoint::save_gpt_train_checkpoint`]), and later
    /// resuming for `M` more epochs on the same sequences produces
    /// bit-identical weights to one uninterrupted `N + M` epoch run.
    /// `on_epoch` receives the absolute epoch number
    /// (`state.epoch` after that epoch) and its mean loss.
    pub fn train_on_masked_sequences_with_state(
        &mut self,
        sequences: &[MaskedSequence],
        epochs: usize,
        state: &mut TextTrainState,
        mut on_epoch: impl FnMut(usize, f64),
    ) -> Result<f64> {
        state.options.validate()?;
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
                "gpt training needs at least one sequence with an unmasked target token",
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
                    // Random-offset windows so positions do not memorize
                    // one fixed chunking of a long text.
                    let offset = state.rng.below(window);
                    let mut start = offset;
                    if start > 0 {
                        let first = sequence.window(0, start + 1);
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
                            let chunk = sequence.window(start, end);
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

    /// A fresh, empty KV cache for this model (see [`KvCache`]).
    pub fn new_cache(&self) -> KvCache {
        KvCache {
            config: self.config,
            keys: vec![Vec::new(); self.config.n_layer],
            values: vec![Vec::new(); self.config.n_layer],
            len: 0,
        }
    }

    /// Decode one `token` incrementally: append its per-layer K/V to
    /// `cache` (at position `cache.len()`) and return the next-token
    /// logits `[vocab]` after it. This is the KV-cached equivalent of
    /// the last row of `logits(&tokens_so_far)` — same values up to
    /// float rounding — at O(context) attention cost instead of
    /// recomputing the prefix.
    ///
    /// Errors, leaving the cache unchanged, if the cache is full
    /// (`cache.len() == context`), was created for a different config,
    /// or `token` is outside the vocabulary. A full cache cannot be
    /// slid in place: position embeddings are absolute and deeper
    /// layers' K/V already attended to the dropped token, so sliding
    /// means clearing and re-prefilling the new window (which is what
    /// [`Gpt::generate`] does).
    pub fn decode_step(&self, cache: &mut KvCache, token: usize) -> Result<Vec<f32>> {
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
    pub fn prefill(&self, cache: &mut KvCache, tokens: &[usize]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return shape_err("gpt prefill: tokens must be non-empty");
        }
        if cache.config != self.config {
            return shape_err(format!(
                "kv cache config {:?} does not match model config {:?}",
                cache.config, self.config
            ));
        }
        if cache.len + tokens.len() > self.config.context {
            return shape_err(format!(
                "gpt prefill: {} cached + {} new tokens exceed context {}",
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
    fn decode_token(&self, cache: &mut KvCache, token: usize) -> Vec<f32> {
        let cfg = self.config;
        let d = cfg.d_model;
        let head_dim = cfg.head_dim();
        let position = cache.len;
        let param = |idx: usize| self.params[idx].data.as_slice();

        // x = tok_emb[token] + pos_emb[position]
        let tok_emb = param(self.tok_emb);
        let pos_emb = param(self.pos_emb);
        let mut x: Vec<f32> = (0..d)
            .map(|j| tok_emb[token * d + j] + pos_emb[position * d + j])
            .collect();

        for (layer, block) in self.blocks.iter().enumerate() {
            // x = x + attention(ln1(x)), attending over cached K/V
            // plus this token's own K/V (causal by construction).
            let h = layer_norm_row(&x, param(block.ln1_w), param(block.ln1_b));
            let q = linear_row(&h, param(block.q_w), param(block.q_b), d);
            let k = linear_row(&h, param(block.k_w), param(block.k_b), d);
            let v = linear_row(&h, param(block.v_w), param(block.v_b), d);
            cache.keys[layer].extend_from_slice(&k);
            cache.values[layer].extend_from_slice(&v);
            let keys = &cache.keys[layer];
            let values = &cache.values[layer];
            let attended = position + 1; // cached rows including current
            let scale = 1.0 / (head_dim as f32).sqrt();
            let mut joined = vec![0.0f32; d];
            for head in 0..cfg.n_head {
                let offset = head * head_dim;
                // scores[j] = (q_head . k_j_head) * scale, as in the
                // tape path (dot first, then scale).
                let mut scores = vec![0.0f32; attended];
                for (j, score) in scores.iter_mut().enumerate() {
                    let k_row = &keys[j * d + offset..j * d + offset + head_dim];
                    let mut dot = 0.0f32;
                    for p in 0..head_dim {
                        dot += q[offset + p] * k_row[p];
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
                    let v_row = &values[j * d + offset..j * d + offset + head_dim];
                    for p in 0..head_dim {
                        joined[offset + p] += weight * v_row[p];
                    }
                }
            }
            let attn = linear_row(
                &joined,
                param(block.attn_proj_w),
                param(block.attn_proj_b),
                d,
            );
            for (dst, src) in x.iter_mut().zip(&attn) {
                *dst += src;
            }

            // x = x + mlp(ln2(x))
            let h = layer_norm_row(&x, param(block.ln2_w), param(block.ln2_b));
            let fc = linear_row(&h, param(block.fc_w), param(block.fc_b), 4 * d);
            let fc: Vec<f32> = fc.iter().map(|&v| gelu(v)).collect();
            let mlp = linear_row(&fc, param(block.mlp_proj_w), param(block.mlp_proj_b), d);
            for (dst, src) in x.iter_mut().zip(&mlp) {
                *dst += src;
            }
        }
        cache.len += 1;

        let x = layer_norm_row(&x, param(self.ln_f_w), param(self.ln_f_b));
        match self.head_w {
            Some(head_w) => linear_row(&x, param(head_w), param(self.head_b), cfg.vocab_size),
            // Tied: logits[v] = x . tok_emb[v] + head.bias[v].
            None => {
                let tok_emb = param(self.tok_emb);
                let head_b = param(self.head_b);
                (0..cfg.vocab_size)
                    .map(|v| {
                        let row = &tok_emb[v * d..(v + 1) * d];
                        x.iter().zip(row).map(|(a, b)| a * b).sum::<f32>() + head_b[v]
                    })
                    .collect()
            }
        }
    }

    /// Generate up to `max_tokens` new tokens continuing `prompt`,
    /// decoding incrementally with a KV cache: the prompt is prefilled
    /// once, then each generated token is one [`Gpt::decode_step`]
    /// instead of a full-prefix forward.
    ///
    /// `temperature <= 0` means greedy decoding; `top_k == 0` disables
    /// top-k filtering. Stops early on `<eos>` (not included in
    /// output). Returns only the newly generated tokens. Greedy output
    /// is identical to [`Gpt::generate_uncached`]. For top-p /
    /// repetition penalty see [`Gpt::generate_with_sampling`]; this
    /// entry point keeps them off and produces exactly the output
    /// (and RNG consumption) it always has.
    ///
    /// Context sliding matches the uncached path exactly: only the
    /// last `context` tokens are ever in the window, at positions
    /// `0..context`. Once the cache is full, the next token would
    /// shift every position and drop the oldest token — cached K/V
    /// cannot be reused across that (absolute position embeddings,
    /// and deeper K/V already attended to the dropped token) — so
    /// the cache is cleared and the slid window re-prefilled. Within
    /// the context, generation is incremental; a prompt already at or
    /// over the context therefore re-prefills per token, same cost
    /// order as the uncached path, with identical output.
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

    /// [`Gpt::generate`] with full [`SamplingConfig`] controls
    /// (temperature, top-k, top-p nucleus, repetition penalty — see
    /// [`sample_token_with_sampling`] for the order they apply in).
    /// The config is validated first; an invalid one is an error
    /// before any token is generated. The repetition penalty's seen
    /// set is the whole prompt plus the tokens generated so far
    /// (not just the live context window).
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
            return shape_err("gpt generate: prompt must be non-empty");
        }
        let context = self.config.context;
        // The live window: the last `context` tokens, as the uncached
        // path would slice them. Kept so a slide can re-prefill it.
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

    /// [`Gpt::generate`] without the KV cache: recomputes the full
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

    /// [`Gpt::generate_with_sampling`] without the KV cache; the
    /// reference path for the cached sampling decoder. Greedy output
    /// (including with a repetition penalty) matches the cached path.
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
            return shape_err("gpt generate: prompt must be non-empty");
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

/// `y = x @ weight + bias` for one row: `x [in]`, `weight [in, out]`
/// row-major, `bias [out]`. Accumulation order mirrors the tape
/// matmul (input index outer), bias added last.
fn linear_row(x: &[f32], weight: &[f32], bias: &[f32], out_dim: usize) -> Vec<f32> {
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
    for (dst, &b) in y.iter_mut().zip(bias) {
        *dst += b;
    }
    y
}

/// Layer norm of one row, same formula/order as the tape op.
fn layer_norm_row(x: &[f32], weight: &[f32], bias: &[f32]) -> Vec<f32> {
    let d = x.len() as f32;
    let mean = x.iter().sum::<f32>() / d;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d;
    let inv_std = 1.0 / (var + LN_EPS).sqrt();
    x.iter()
        .zip(weight)
        .zip(bias)
        .map(|((&v, &w), &b)| (v - mean) * inv_std * w + b)
        .collect()
}

/// GELU (tanh approximation), same constants as the tape op.
fn gelu(x: f32) -> f32 {
    const GELU_C: f32 = 0.797_884_6; // sqrt(2/pi)
    0.5 * x * (1.0 + (GELU_C * (x + 0.044715 * x * x * x)).tanh())
}

/// Sampling controls for text generation: temperature, top-k,
/// top-p (nucleus) and repetition penalty.
///
/// The defaults are neutral apart from temperature/top-k, which
/// match the CLI `generate` defaults: temperature 0.8, top-k 40,
/// top-p 1.0 (off), repetition penalty 1.0 (off).
///
/// [`sample_token_with_sampling`] applies them in this order:
/// 1. **Repetition penalty** on the raw logits (CTRL style): for
///    each distinct token in the seen set (prompt + already
///    generated), a positive logit is divided by the penalty and a
///    negative logit is multiplied by it, so a penalty above 1.0
///    pushes already-seen tokens down either way (below 1.0 rewards
///    them). 1.0 is off. This step runs even under greedy decoding,
///    so a penalty can break a greedy repetition loop.
/// 2. **Temperature**: logits are divided by it. `temperature <= 0`
///    is greedy (argmax of the penalized logits, no RNG draw).
/// 3. **Top-k**: keep only the `top_k` highest logits (`0` = off).
/// 4. **Top-p (nucleus)**: sort the survivors by probability,
///    descending, and keep the smallest set whose cumulative
///    probability (softmax over the top-k survivors) reaches
///    `top_p`; the top token is always kept. 1.0 is off.
/// 5. Sample from the renormalized survivors with one RNG draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingConfig {
    /// `<= 0` = greedy; higher = more random. Must be finite.
    pub temperature: f32,
    /// Keep only the top-k tokens; `0` disables top-k filtering.
    pub top_k: usize,
    /// Nucleus mass in `(0, 1]`; `1.0` disables top-p filtering.
    pub top_p: f32,
    /// CTRL repetition penalty, finite and `> 0`; `1.0` is off,
    /// `> 1.0` discourages repeating seen tokens.
    pub repetition_penalty: f32,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 1.0,
            repetition_penalty: 1.0,
        }
    }
}

impl SamplingConfig {
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }

    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    pub fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = top_p;
        self
    }

    pub fn with_repetition_penalty(mut self, repetition_penalty: f32) -> Self {
        self.repetition_penalty = repetition_penalty;
        self
    }

    /// Check every field, with a clear error naming the bad one:
    /// temperature finite (`<= 0` stays greedy, the historical
    /// meaning), top-p in `(0, 1]`, repetition penalty finite and
    /// `> 0`. Top-k accepts any value (`0` = off).
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() {
            return shape_err(format!(
                "sampling config: temperature must be finite (<= 0 means greedy), got {}",
                self.temperature
            ));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return shape_err(format!(
                "sampling config: top_p must be in (0, 1] (1.0 = off), got {}",
                self.top_p
            ));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return shape_err(format!(
                "sampling config: repetition_penalty must be finite and > 0 \
                 (1.0 = off), got {}",
                self.repetition_penalty
            ));
        }
        Ok(())
    }
}

/// Sample one token from logits with temperature + optional top-k.
/// The historical entry point: exactly
/// [`sample_token_with_sampling`] with top-p and repetition penalty
/// off, so output and RNG consumption are unchanged.
pub fn sample_token(logits: &[f32], temperature: f32, top_k: usize, rng: &mut Rng) -> usize {
    sample_token_with_sampling(
        logits,
        &[],
        &SamplingConfig {
            temperature,
            top_k,
            top_p: 1.0,
            repetition_penalty: 1.0,
        },
        rng,
    )
}

/// Sample one token from `logits` under `config`, with `seen` the
/// tokens already in the sequence (prompt + generated so far) for
/// the repetition penalty. See [`SamplingConfig`] for the order of
/// operations. `config` should have passed
/// [`SamplingConfig::validate`] (the `generate_with_sampling`
/// entry points check it); this function itself never errors.
///
/// With `top_p == 1.0` and `repetition_penalty == 1.0` this is
/// bit-identical to the historical temperature/top-k sampler,
/// including candidate order and the single RNG draw (none when
/// greedy).
pub fn sample_token_with_sampling(
    logits: &[f32],
    seen: &[usize],
    config: &SamplingConfig,
    rng: &mut Rng,
) -> usize {
    if logits.is_empty() {
        return 0;
    }
    // 1. Repetition penalty (CTRL style), once per distinct seen
    // token. Skipped entirely at 1.0 so the legacy path is exact.
    let penalized: Vec<f32>;
    let logits: &[f32] = if config.repetition_penalty != 1.0 {
        penalized = {
            let mut adjusted = logits.to_vec();
            let mut applied = vec![false; logits.len()];
            for &token in seen {
                if token < adjusted.len() && !applied[token] {
                    applied[token] = true;
                    let logit = adjusted[token];
                    adjusted[token] = if logit > 0.0 {
                        logit / config.repetition_penalty
                    } else if logit < 0.0 {
                        logit * config.repetition_penalty
                    } else {
                        logit
                    };
                }
            }
            adjusted
        };
        &penalized
    } else {
        logits
    };
    // 2. Temperature; <= 0 is greedy over the penalized logits.
    if config.temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
    }
    let mut scored: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v / config.temperature))
        .collect();
    // 3. Top-k.
    if config.top_k > 0 && config.top_k < scored.len() {
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(config.top_k);
    }
    // 4. Top-p (nucleus). Skipped at 1.0 so candidate order — and
    // therefore the RNG mapping — stays the legacy one.
    if config.top_p < 1.0 {
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let max = scored
            .iter()
            .map(|(_, v)| *v)
            .fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scored.iter().map(|(_, v)| (v - max).exp()).collect();
        let total: f32 = weights.iter().sum();
        // Smallest prefix (always including the top token) whose
        // cumulative probability reaches top_p.
        let mut cumulative = 0.0f32;
        let mut keep = scored.len();
        for (i, w) in weights.iter().enumerate() {
            cumulative += w / total;
            if cumulative >= config.top_p {
                keep = i + 1;
                break;
            }
        }
        scored.truncate(keep);
    }
    // 5. Sample from the survivors, renormalized.
    let max = scored
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = scored.iter().map(|(_, v)| (v - max).exp()).collect();
    let total: f32 = weights.iter().sum();
    let mut pick = rng.next_f32() * total;
    for (i, w) in weights.iter().enumerate() {
        pick -= w;
        if pick <= 0.0 {
            return scored[i].0;
        }
    }
    scored[scored.len() - 1].0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::Tokenizer;

    fn tiny_config() -> GptConfig {
        GptConfig {
            vocab_size: 64,
            context: 16,
            d_model: 32,
            n_layer: 2,
            n_head: 4,
        }
    }

    #[test]
    fn forward_logits_shape_and_causality() {
        let model = Gpt::new(tiny_config(), &mut Rng::new(5)).unwrap();
        let tokens = [1usize, 2, 3, 4, 5];
        let logits = model.logits(&tokens).unwrap();
        assert_eq!(logits.len(), 5 * 64);
        assert!(logits.iter().all(|v| v.is_finite()));
        // Causal: changing the last token must not change earlier logits.
        let changed = model.logits(&[1, 2, 3, 4, 9]).unwrap();
        assert_eq!(logits[..4 * 64], changed[..4 * 64]);
        assert_ne!(logits[4 * 64..], changed[4 * 64..]);
    }

    #[test]
    fn config_validation() {
        let mut cfg = tiny_config();
        cfg.d_model = 30; // not divisible by 4 heads
        assert!(Gpt::new(cfg, &mut Rng::new(1)).is_err());
        cfg = tiny_config();
        cfg.n_layer = 0;
        assert!(Gpt::new(cfg, &mut Rng::new(1)).is_err());
    }

    #[test]
    fn overfits_a_tiny_repeated_text() {
        let text = "the cat sat. the cat sat. the cat sat. ".repeat(4);
        let tok = Tokenizer::train(&text, 300).unwrap();
        let mut tokens = tok.encode(&text);
        tokens.push(EOS_ID);
        let cfg = GptConfig {
            vocab_size: tok.vocab_size(),
            context: 32,
            d_model: 32,
            n_layer: 2,
            n_head: 4,
        };
        let mut model = Gpt::new(cfg, &mut Rng::new(42)).unwrap();
        let mut losses = Vec::new();
        model
            .train_on_tokens(&tokens, 60, 0.005, 42, |_, loss| losses.push(loss))
            .unwrap();
        let (first, last) = (losses[0], *losses.last().unwrap());
        assert!(last < first * 0.3, "loss {first} -> {last}");
        assert!(last < 1.0, "final loss {last}");
        // Greedy continuation of a memorized prefix stays on-pattern.
        let prompt = tok.encode("the cat sat. the cat");
        let out = model
            .generate(&prompt, 12, 0.0, 0, &mut Rng::new(1))
            .unwrap();
        let decoded = tok.decode(&out).unwrap();
        assert!(
            decoded.contains("sat"),
            "greedy continuation: {decoded:?} (loss {first} -> {last})"
        );
    }
}
