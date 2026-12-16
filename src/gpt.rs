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
//! Attention is scaled dot-product with a causal mask, computed with the
//! tape ops (matmul / transpose / scale / add-mask / row-softmax), split
//! into heads with column slices and rejoined by concatenation. Training
//! is next-token cross-entropy with AdamW and global-norm gradient
//! clipping. Everything is deterministic for a fixed seed.
//!
//! This is a *tiny* CPU model for learning and small personal datasets —
//! it is not an LLM and will not become one by training longer on a laptop.

use crate::error::{shape_err, Result};
use crate::nn::Param;
use crate::optim::{AdamW, Optimizer};
use crate::rng::Rng;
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
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_head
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
    head_w: usize,
    head_b: usize,
}

const LN_EPS: f32 = 1e-5;

impl Gpt {
    /// Build a randomly initialized model (GPT-2 style init: normal(0, 0.02),
    /// residual projections scaled by `1/sqrt(2 * n_layer)`).
    pub fn new(config: GptConfig, rng: &mut Rng) -> Result<Self> {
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
        let head_w = add(
            &mut params,
            "head.weight".into(),
            vec![d, config.vocab_size],
            normal(rng, d * config.vocab_size, 0.02),
        );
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
        let mut model = Self::new(config, &mut Rng::new(0))?;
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
        let logits = tape.matmul(x, leaf[self.head_w])?;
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

    /// One training step on a window: inputs `tokens[..T]`, targets
    /// `tokens[1..=T]` (next-token prediction). Returns the loss.
    pub fn train_step(
        &mut self,
        tokens: &[usize],
        optimizer: &mut AdamW,
        grad_clip: f32,
    ) -> Result<f32> {
        if tokens.len() < 2 {
            return shape_err("gpt train_step needs at least 2 tokens");
        }
        // inputs = tokens[..n-1], targets = tokens[1..n]
        let inputs = &tokens[..tokens.len() - 1];
        let mut tape = Tape::new();
        let (logits, leaf_ids) = self.forward(&mut tape, inputs)?;
        let loss_id = tape.softmax_cross_entropy(logits, &tokens[1..])?;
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
        mut on_epoch: impl FnMut(usize, f64),
    ) -> Result<f64> {
        if sequences.iter().all(|seq| seq.len() < 2) {
            return shape_err("gpt training needs at least one sequence of 2+ tokens");
        }
        let window = self.config.context + 1;
        let mut optimizer = AdamW::new(lr).with_weight_decay(0.01);
        let mut rng = Rng::new(seed);
        let mut order: Vec<usize> = (0..sequences.len()).collect();
        let mut final_loss = f64::NAN;
        for epoch in 1..=epochs {
            rng.shuffle(&mut order);
            let mut total = 0.0f64;
            let mut steps = 0usize;
            for &index in &order {
                let sequence = &sequences[index];
                if sequence.len() < 2 {
                    continue;
                }
                if sequence.len() <= window {
                    total += self.train_step(sequence, &mut optimizer, 1.0)? as f64;
                    steps += 1;
                } else {
                    // Random-offset windows so positions do not memorize
                    // one fixed chunking of a long text.
                    let offset = rng.below(window);
                    let mut start = offset;
                    if start > 0 {
                        total +=
                            self.train_step(&sequence[..start + 1], &mut optimizer, 1.0)? as f64;
                        steps += 1;
                    }
                    while start + 1 < sequence.len() {
                        let end = (start + window).min(sequence.len());
                        if end - start >= 2 {
                            total +=
                                self.train_step(&sequence[start..end], &mut optimizer, 1.0)? as f64;
                            steps += 1;
                        }
                        start += window - 1;
                    }
                }
            }
            final_loss = total / steps.max(1) as f64;
            on_epoch(epoch, final_loss);
        }
        Ok(final_loss)
    }

    /// Generate up to `max_tokens` new tokens continuing `prompt`.
    /// `temperature <= 0` means greedy decoding; `top_k == 0` disables
    /// top-k filtering. Stops early on `<eos>` (not included in output).
    /// Returns only the newly generated tokens.
    pub fn generate(
        &self,
        prompt: &[usize],
        max_tokens: usize,
        temperature: f32,
        top_k: usize,
        rng: &mut Rng,
    ) -> Result<Vec<usize>> {
        if prompt.is_empty() {
            return shape_err("gpt generate: prompt must be non-empty");
        }
        let vocab = self.config.vocab_size;
        let mut sequence: Vec<usize> = prompt.to_vec();
        let mut generated = Vec::new();
        for _ in 0..max_tokens {
            let start = sequence.len().saturating_sub(self.config.context);
            let logits = self.logits(&sequence[start..])?;
            let last = &logits[logits.len() - vocab..];
            let next = sample_token(last, temperature, top_k, rng);
            if next == EOS_ID {
                break;
            }
            generated.push(next);
            sequence.push(next);
        }
        Ok(generated)
    }
}

fn clip_grad_norm(params: &mut [Param], max_norm: f32) {
    let norm: f32 = params
        .iter()
        .flat_map(|p| p.grad.iter())
        .map(|g| g * g)
        .sum::<f32>()
        .sqrt();
    if norm > max_norm && norm.is_finite() {
        let scale = max_norm / norm;
        for param in params.iter_mut() {
            for g in &mut param.grad {
                *g *= scale;
            }
        }
    }
}

/// Sample one token from logits with temperature + optional top-k.
pub fn sample_token(logits: &[f32], temperature: f32, top_k: usize, rng: &mut Rng) -> usize {
    if temperature <= 0.0 {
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
        .map(|(i, &v)| (i, v / temperature))
        .collect();
    if top_k > 0 && top_k < scored.len() {
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);
    }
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
