//! # Mm AI Train Engine
//!
//! A from-scratch AI **training** engine in pure Rust — std only, zero
//! external crates. No Burn, no Candle, no ndarray: the tensor core,
//! reverse-mode autodiff, layers, losses, optimizers, dataloader, RNG and
//! checkpoint format are all implemented in this crate.
//!
//! ## Architecture
//!
//! - [`tape`] — dense f32 tensors on an arena tape + backpropagation.
//!   Ops: add/sub (with bias-row broadcasting), mul, matmul, transpose,
//!   relu/tanh/sigmoid/gelu/silu, sum/mean, scale, MSE, softmax cross-entropy,
//!   embedding lookup, layer norm, RMS norm, RoPE, row softmax,
//!   column slice/concat.
//! - [`nn`] — [`nn::Param`], [`nn::Linear`] (`y = x@W + b`), [`nn::Mlp`]
//!   builder with He/Xavier init.
//! - [`tokenizer`] — byte-level BPE tokenizer trained on your own text
//!   (any UTF-8, incl. Myanmar; no unknown tokens).
//! - [`gpt`] — tiny decoder-only Transformer (causal multi-head attention,
//!   pre-LN, GELU MLP) for text / Q&A training and generation.
//! - [`llama`] — tiny llama-shaped Transformer (RMSNorm, RoPE, SwiGLU,
//!   GQA, no biases, tied-embedding option) trained natively in the
//!   llama.cpp GGUF architecture, with GGUF-named weight tensors.
//! - [`flac`] — FLAC decoder (own implementation) feeding [`audio`].
//! - [`audio`] — WAV decoder + own FFT/log-mel features + MLP audio
//!   classifier (folder-per-class).
//! - [`forecast`] — univariate + multivariate time-series forecasting
//!   (window MLP / GRU, naive-baseline metrics).
//! - [`tune`] — grid/random hyperparameter search for tabular MLPs.
//! - [`cv`] — k-fold cross-validation (stratified classification).
//! - [`ensemble`] — bagged MLP ensembles in one GGUF bundle
//!   (serve/telegram/bot/export + quantized bundles).
//! - [`explain`] — permutation feature importance for tabular models.
//! - [`evaluate`] — held-out metrics (confusion, ROC/PR AUC, calibration, drift).
//! - [`distill`] — distill an ensemble/single teacher into one MLP.
//! - [`active`] — uncertainty scores + active-learning row selection.
//! - [`prune`] — magnitude pruning with sparsity report + masked fine-tune.
//! - [`text_augment`] — word dropout/swap text augmentation.
//! - [`audio_augment`] — noise/gain/stretch/pitch/shift audio augmentation.
//! - [`augment`] — image data augmentation (flip/shift/rotate/crop/…).
//! - [`cnn`] — small CNN (conv3x3 -> relu -> maxpool, twice, + linear head)
//!   for grayscale image classification.
//! - [`image`] — PNG/JPEG/PGM/PPM loading, folder-per-class datasets,
//!   synthetic shapes generator.
//! - [`png`] — PNG decoder (gray/RGB/RGBA/palette, filters, Adam7).
//! - [`optim`] — SGD with momentum, AdamW.
//! - [`data`] — [`data::Dataset`] + [`data::DataLoader`] (batching, seeded
//!   shuffle).
//! - [`formats`] — CSV and JSONL file loaders (own std-only parsers).
//! - [`sqlite`] — SQLite database file reader (b-tree, records, overflow).
//! - [`inflate`] — DEFLATE/zlib decoder (own implementation).
//! - [`pdf`] — PDF text extraction (FlateDecode streams, Tj/TJ operators).
//! - [`gguf`] — GGUF v3 container read/write (custom mmte-* architectures).
//! - [`gguf_llama`] — llama-architecture GGUF export/import for a
//!   natively llama-shaped model (metadata, tensor names, byte-BPE
//!   tokenizer mapping).
//! - [`jpeg`] — baseline JPEG decoder (Huffman/DCT, 4:2:0 etc).
//! - [`serve`] — web chat server (own HTTP/1.1, localhost default).
//! - [`telegram`] — Telegram bot via system curl transport.
//! - [`ffi`] — C ABI (`mmte_*`) for embedding in the Flutter app.
//! - [`checkpoint`] — own documented binary format, validated load.
//! - [`schedule`] — LR schedules (cosine/warmup/step), gradient clipping,
//!   early stopping.
//! - [`onnx`] — ONNX export for MLP models (own protobuf writer, opset 13).
//! - [`diag`] — `doctor` self-checks and `bench` speed measurements.
//! - [`train`] — epoch helpers: forward -> loss -> backward -> step.
//! - [`rng`] — deterministic xorshift64* RNG (init, shuffle, synthetic data).
//!
//! ## Example
//!
//! ```rust
//! use mm_ai_train_engine::data::{DataLoader, Dataset};
//! use mm_ai_train_engine::nn::{Activation, Mlp};
//! use mm_ai_train_engine::optim::AdamW;
//! use mm_ai_train_engine::rng::Rng;
//! use mm_ai_train_engine::train::train_epoch_regression;
//!
//! // XOR: the classic problem a single linear layer cannot solve.
//! let dataset = Dataset::regression(
//!     vec![vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0], vec![1.0, 1.0]],
//!     vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]],
//! )
//! .unwrap();
//! let mut loader = DataLoader::new(dataset, 4, false, 42).unwrap();
//! let mut model = Mlp::new(&[2, 16, 1], Activation::Tanh, &mut Rng::new(42)).unwrap();
//! let mut optimizer = AdamW::new(0.05);
//!
//! let mut loss = f64::MAX;
//! for _ in 0..300 {
//!     loss = train_epoch_regression(&mut model, &mut loader, &mut optimizer).unwrap();
//! }
//! assert!(loss < 0.05, "final XOR loss {loss}");
//! let preds = model.predict(&[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], 4).unwrap();
//! assert!(preds[0] < 0.5 && preds[1] > 0.5 && preds[2] > 0.5 && preds[3] < 0.5);
//! ```
//!
//! Errors are values: every fallible operation returns [`error::Result`]
//! with a descriptive [`error::Error`] instead of panicking on bad input.

pub mod active;
pub mod audio;
pub mod audio_augment;
pub mod augment;
pub mod checkpoint;
pub mod cnn;
pub mod cv;
pub mod data;
pub mod diag;
pub mod distill;
pub mod ensemble;
pub mod error;
pub mod evaluate;
pub mod explain;
pub mod ffi;
pub mod flac;
pub mod forecast;
pub mod formats;
pub mod gguf;
pub mod gguf_llama;
pub mod gpt;
pub mod image;
pub mod inflate;
pub mod jpeg;
pub mod llama;
pub mod nn;
pub mod onnx;
pub mod optim;
pub mod pdf;
pub mod png;
pub mod prune;
pub mod rng;
pub mod schedule;
pub mod serve;
pub mod sqlite;
pub mod tape;
pub mod telegram;
pub mod text_augment;
pub mod tokenizer;
pub mod train;
pub mod tune;
#[cfg(any(target_arch = "wasm32", test))]
pub mod wasm;
