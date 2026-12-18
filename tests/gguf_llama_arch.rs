//! llama-architecture GGUF export/import (`src/gguf_llama.rs`).
//!
//! Structural exactness (metadata keys/types/values, tensor names,
//! ggml `ne` dimension order), bit-identical F32 round-trip,
//! Q8_0/Q4_0 tolerance with F32 norms, tied output, foreign-file
//! import (on-disk `[out, in]` layout, llama.cpp metadata defaults),
//! and clear errors for missing/extra/wrong tensors.
//!
//! NOTE: no llama.cpp binary exists in this environment, so nothing
//! here claims llama.cpp itself loads these files — that check still
//! needs a real binary (see module docs in `gguf_llama.rs`).

use mm_ai_train_engine::gguf::{
    architecture, parse_gguf_bytes, write_gguf_bytes, MetaValue, Quantization,
};
use mm_ai_train_engine::gguf_llama::{
    gpt2_byte_to_unicode, gpt2_unicode_to_bytes, llama_from_gguf, llama_from_gguf_bytes,
    llama_gguf_bytes, llama_gguf_compat_report, llama_tensor_specs, LlamaExportOptions,
    LlamaGgufConfig,
};
use mm_ai_train_engine::llama::{Llama, LlamaConfig};
use mm_ai_train_engine::nn::Param;
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::tokenizer::{Tokenizer, EOS_ID};

fn tokenizer() -> Tokenizer {
    let corpus = "the cat sat on the mat. the cat ate the fish. \
                  မင်္ဂလာပါ မြန်မာ မင်္ဂလာပါ မြန်မာ "
        .repeat(30);
    Tokenizer::train(&corpus, 320).unwrap()
}

fn config(tokenizer: &Tokenizer) -> LlamaGgufConfig {
    LlamaGgufConfig {
        vocab_size: tokenizer.vocab_size(),
        d_model: 32,
        n_layer: 2,
        n_head: 4,
        n_kv_head: 2,
        context_length: 64,
        ffn_dim: 64,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
    }
}

/// Deterministic distinct values in [-0.5, 0.5] per tensor/position,
/// so a transpose or offset bug changes the data observably.
fn tensors(config: &LlamaGgufConfig, tied: bool) -> Vec<Param> {
    llama_tensor_specs(config, tied)
        .into_iter()
        .enumerate()
        .map(|(index, (name, shape))| {
            let numel: usize = shape.iter().product();
            let data = (0..numel)
                .map(|i| {
                    let x = ((index + 1) * 1_000_003 + i * 97) % 2001;
                    x as f32 / 2000.0 - 0.5
                })
                .collect();
            Param::new(name, shape, data).unwrap()
        })
        .collect()
}

fn export(
    config: &LlamaGgufConfig,
    tensors: &[Param],
    tokenizer: &Tokenizer,
    quant: Quantization,
) -> Vec<u8> {
    llama_gguf_bytes(
        config,
        tensors,
        tokenizer,
        &LlamaExportOptions {
            name: "tiny llama".into(),
            quantization: quant,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn structural_metadata_and_tensor_layout_exact() {
    let tok = tokenizer();
    let cfg = config(&tok);
    let params = tensors(&cfg, false);
    let bytes = export(&cfg, &params, &tok, Quantization::F32);
    assert_eq!(&bytes[0..4], b"GGUF");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3);

    let file = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(architecture(&file), Some("llama"));
    let meta = &file.metadata;
    let u32_of = |key: &str| meta[key].as_u32().unwrap_or_else(|| panic!("{key}"));
    assert_eq!(meta["general.name"].as_str(), Some("tiny llama"));
    assert_eq!(u32_of("general.file_type"), 0);
    assert_eq!(u32_of("general.alignment"), 32);
    assert_eq!(u32_of("llama.context_length"), 64);
    assert_eq!(u32_of("llama.embedding_length"), 32);
    assert_eq!(u32_of("llama.block_count"), 2);
    assert_eq!(u32_of("llama.feed_forward_length"), 64);
    assert_eq!(u32_of("llama.attention.head_count"), 4);
    assert_eq!(u32_of("llama.attention.head_count_kv"), 2);
    assert_eq!(
        meta["llama.attention.layer_norm_rms_epsilon"].as_f64(),
        Some(1e-5f32 as f64)
    );
    assert_eq!(meta["llama.rope.freq_base"].as_f64(), Some(10_000.0));
    assert_eq!(u32_of("llama.rope.dimension_count"), 8); // head_dim
    assert_eq!(u32_of("llama.vocab_size"), cfg.vocab_size as u32);
    assert!(!meta.contains_key("mmte.quantization"));

    // Tokenizer: ggml gpt2 byte-BPE, GPT-2 alphabet, i32 token_type.
    assert_eq!(meta["tokenizer.ggml.model"].as_str(), Some("gpt2"));
    assert_eq!(meta["tokenizer.ggml.pre"].as_str(), Some("gpt-2"));
    let tokens = meta["tokenizer.ggml.tokens"].as_str_array().unwrap();
    assert_eq!(tokens.len(), cfg.vocab_size);
    assert_eq!(tokens[0], "Ā"); // byte 0
    assert_eq!(tokens[b' ' as usize], "Ġ");
    assert_eq!(tokens[b'\n' as usize], "Ċ");
    assert_eq!(tokens[b'a' as usize], "a");
    assert_eq!(tokens[EOS_ID], "<eos>");
    let types = meta["tokenizer.ggml.token_type"].as_i32_array().unwrap();
    assert_eq!(types.len(), cfg.vocab_size);
    assert!(types
        .iter()
        .enumerate()
        .all(|(id, &t)| t == if id == EOS_ID { 3 } else { 1 }));
    // token_type must be the i32 array type, not u32.
    assert_eq!(meta["tokenizer.ggml.token_type"].as_u32_array(), None);
    let merges = meta["tokenizer.ggml.merges"].as_str_array().unwrap();
    assert_eq!(merges.len(), tok.merges().len());
    assert!(merges.iter().all(|m| m.matches(' ').count() == 1));
    assert_eq!(u32_of("tokenizer.ggml.eos_token_id"), EOS_ID as u32);
    assert_eq!(u32_of("tokenizer.ggml.bos_token_id"), EOS_ID as u32);
    assert_eq!(meta["tokenizer.ggml.add_bos_token"].as_bool(), Some(false));
    assert_eq!(meta["tokenizer.ggml.add_eos_token"].as_bool(), Some(false));

    // Tensor names in canonical order; parsed shapes are reversed
    // ggml ne, i.e. [out, in] for matrices — this pins ne order:
    // attn_k ne=[32, 16] (d, kv_dim), ffn_down ne=[64, 32].
    let names: Vec<&str> = file.tensors.iter().map(|t| t.name.as_str()).collect();
    let expected: Vec<String> = llama_tensor_specs(&cfg, false)
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(names, expected);
    let shape_of = |name: &str| {
        file.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .shape
            .clone()
    };
    assert_eq!(shape_of("token_embd.weight"), vec![cfg.vocab_size, 32]);
    assert_eq!(shape_of("blk.0.attn_norm.weight"), vec![32]);
    assert_eq!(shape_of("blk.0.attn_q.weight"), vec![32, 32]);
    assert_eq!(shape_of("blk.1.attn_k.weight"), vec![16, 32]);
    assert_eq!(shape_of("blk.1.attn_v.weight"), vec![16, 32]);
    assert_eq!(shape_of("blk.1.attn_output.weight"), vec![32, 32]);
    assert_eq!(shape_of("blk.0.ffn_gate.weight"), vec![64, 32]);
    assert_eq!(shape_of("blk.0.ffn_up.weight"), vec![64, 32]);
    assert_eq!(shape_of("blk.0.ffn_down.weight"), vec![32, 64]);
    assert_eq!(shape_of("output_norm.weight"), vec![32]);
    assert_eq!(shape_of("output.weight"), vec![cfg.vocab_size, 32]);
}

#[test]
fn f32_round_trip_data_config_tokenizer_identical() {
    let tok = tokenizer();
    let cfg = config(&tok);
    // Shuffled input order must not matter; output is canonical.
    let mut params = tensors(&cfg, false);
    params.reverse();
    let bytes = export(&cfg, &params, &tok, Quantization::F32);

    let model = llama_from_gguf_bytes(&bytes).unwrap();
    assert_eq!(model.config, cfg);
    assert!(!model.tied_output);
    let expected = tensors(&cfg, false);
    assert_eq!(model.tensors.len(), expected.len());
    for (got, want) in model.tensors.iter().zip(&expected) {
        assert_eq!(got.name, want.name);
        assert_eq!(got.shape, want.shape, "{}", want.name);
        assert_eq!(got.data, want.data, "{}", want.name);
    }
    assert_eq!(model.tokenizer.model, "gpt2");
    assert_eq!(model.tokenizer.pre.as_deref(), Some("gpt-2"));
    assert_eq!(model.tokenizer.merges, tok.merges());
    assert_eq!(model.tokenizer.eos_token_id, Some(EOS_ID));
    let restored = model.tokenizer.to_tokenizer().unwrap();
    assert_eq!(restored, tok);
    let text = "the cat မင်္ဂလာပါ hello,world";
    assert_eq!(restored.encode(text), tok.encode(text));
}

#[test]
fn tied_output_omits_output_weight_and_round_trips() {
    let tok = tokenizer();
    let cfg = config(&tok);
    let params = tensors(&cfg, true);
    let bytes = export(&cfg, &params, &tok, Quantization::F32);
    let file = parse_gguf_bytes(&bytes).unwrap();
    assert!(file.tensors.iter().all(|t| t.name != "output.weight"));
    let model = llama_from_gguf(&file).unwrap();
    assert!(model.tied_output);
    assert_eq!(model.tensors.len(), params.len());
    for (got, want) in model.tensors.iter().zip(&params) {
        assert_eq!(got.data, want.data, "{}", want.name);
    }
}

#[test]
fn quantized_round_trip_within_tolerance_norms_stay_f32() {
    let tok = tokenizer();
    let cfg = config(&tok);
    let params = tensors(&cfg, false);
    for (quant, file_type, tolerance) in [
        (Quantization::Q8_0, 7u32, 0.01f32),
        (Quantization::Q4_0, 2u32, 0.08f32),
    ] {
        let bytes = export(&cfg, &params, &tok, quant);
        let file = parse_gguf_bytes(&bytes).unwrap();
        assert_eq!(
            file.metadata["general.file_type"].as_u32(),
            Some(file_type),
            "{quant:?}"
        );
        assert_eq!(
            file.metadata["general.quantization_version"].as_u32(),
            Some(2)
        );
        assert_eq!(
            file.metadata["mmte.quantization"].as_str(),
            Some(quant.name())
        );
        let model = llama_from_gguf(&file).unwrap();
        for (got, want) in model.tensors.iter().zip(&params) {
            assert_eq!(got.shape, want.shape, "{}", want.name);
            if want.shape.len() == 1 {
                // Norm weights are never quantized: bit-identical.
                assert_eq!(got.data, want.data, "norm {} must stay F32", want.name);
            } else {
                let max_err = got
                    .data
                    .iter()
                    .zip(&want.data)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < tolerance,
                    "{quant:?} {} max err {max_err}",
                    want.name
                );
                assert!(max_err > 0.0, "{quant:?} {} was not quantized", want.name);
            }
        }
    }
}

#[test]
fn foreign_llama_file_imports_with_defaults_and_transpose() {
    // Simulate a llama.cpp-written file: on-disk shapes ([out, in]
    // as parsed, i.e. reversed ne), no head_count_kv / rope keys
    // (llama.cpp defaults), no token_type.
    let tok = tokenizer();
    let cfg = config(&tok);
    let engine = tensors(&cfg, true);
    let disk: Vec<Param> = engine
        .iter()
        .map(|p| {
            if p.shape.len() == 2 && p.name != "token_embd.weight" {
                let (r, c) = (p.shape[0], p.shape[1]);
                let mut data = vec![0.0; p.data.len()];
                for i in 0..r {
                    for j in 0..c {
                        data[j * r + i] = p.data[i * c + j];
                    }
                }
                Param::new(p.name.clone(), vec![c, r], data).unwrap()
            } else {
                p.clone()
            }
        })
        .collect();
    // Reuse our exported tokenizer strings, drop the optional keys.
    let ours = parse_gguf_bytes(&export(&cfg, &engine, &tok, Quantization::F32)).unwrap();
    let mut metadata: Vec<(String, MetaValue)> = ours
        .metadata
        .into_iter()
        .filter(|(k, _)| {
            !matches!(
                k.as_str(),
                "llama.attention.head_count_kv"
                    | "llama.rope.freq_base"
                    | "llama.rope.dimension_count"
                    | "llama.vocab_size"
                    | "tokenizer.ggml.token_type"
                    | "general.alignment"
            )
        })
        .collect();
    // kv heads are declared (the tensors are GQA-shaped, so the
    // kv=heads default would not match them); the rope keys stay
    // absent to exercise their defaults.
    metadata.push((
        "llama.attention.head_count_kv".into(),
        MetaValue::U32(cfg.n_kv_head as u32),
    ));
    let bytes = write_gguf_bytes(&metadata, &disk).unwrap();
    let model = llama_from_gguf_bytes(&bytes).unwrap();
    assert_eq!(model.config.rope_theta, 10_000.0); // default
    assert_eq!(model.config.n_kv_head, cfg.n_kv_head);
    assert!(model.tied_output);
    assert!(model.tokenizer.token_types.is_empty());
    for (got, want) in model.tensors.iter().zip(&engine) {
        assert_eq!(got.shape, want.shape, "{}", want.name);
        assert_eq!(got.data, want.data, "{}", want.name);
    }
    assert_eq!(model.tokenizer.to_tokenizer().unwrap(), tok);
}

#[test]
fn foreign_llama_missing_tensors_clear_error() {
    let tok = tokenizer();
    let cfg = config(&tok);
    let params = tensors(&cfg, false);
    let file = parse_gguf_bytes(&export(&cfg, &params, &tok, Quantization::F32)).unwrap();
    // Drop two block tensors and add a foreign extra, as a truncated
    // or different-variant llama file might look.
    let mut kept: Vec<Param> = file
        .tensors
        .iter()
        .filter(|t| t.name != "blk.1.ffn_gate.weight" && t.name != "blk.0.attn_k.weight")
        .cloned()
        .collect();
    kept.push(Param::new("rope_freqs.weight", vec![4], vec![1.0; 4]).unwrap());
    let metadata: Vec<(String, MetaValue)> = file
        .metadata
        .into_iter()
        .filter(|(k, _)| k != "general.alignment")
        .collect();
    let bytes = write_gguf_bytes(&metadata, &kept).unwrap();
    let err = llama_from_gguf_bytes(&bytes).unwrap_err().to_string();
    assert!(
        err.contains("missing tensor \"blk.1.ffn_gate.weight\""),
        "{err}"
    );
    assert!(
        err.contains("missing tensor \"blk.0.attn_k.weight\""),
        "{err}"
    );
    assert!(
        err.contains("unexpected tensor \"rope_freqs.weight\""),
        "{err}"
    );

    // Wrong architecture is named, not reinterpreted.
    let mut metadata = metadata;
    for (key, value) in &mut metadata {
        if key == "general.architecture" {
            *value = MetaValue::Str("qwen2".into());
        }
    }
    let bytes = write_gguf_bytes(&metadata, &kept).unwrap();
    let err = llama_from_gguf_bytes(&bytes).unwrap_err().to_string();
    assert!(err.contains("\"qwen2\""), "{err}");
}

#[test]
fn export_validation_errors() {
    let tok = tokenizer();
    let cfg = config(&tok);
    let params = tensors(&cfg, false);
    let options = LlamaExportOptions::default();

    // Missing tensor.
    let short = &params[..params.len() - 2];
    let err = llama_gguf_bytes(&cfg, short, &tok, &options)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("missing tensor \"output_norm.weight\""),
        "{err}"
    );

    // Bias tensor has no slot.
    let mut with_bias = params.clone();
    with_bias.push(Param::new("blk.0.attn_q.bias", vec![32], vec![0.0; 32]).unwrap());
    let err = llama_gguf_bytes(&cfg, &with_bias, &tok, &options)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("unexpected tensor \"blk.0.attn_q.bias\""),
        "{err}"
    );

    // Wrong shape (transposed attn_k: the classic convention bug).
    let mut wrong = params.clone();
    let k = wrong
        .iter_mut()
        .find(|t| t.name == "blk.0.attn_k.weight")
        .unwrap();
    k.shape = vec![16, 32];
    let err = llama_gguf_bytes(&cfg, &wrong, &tok, &options)
        .unwrap_err()
        .to_string();
    assert!(err.contains("blk.0.attn_k.weight"), "{err}");
    assert!(err.contains("expected [32, 16]"), "{err}");

    // Config validation: kv heads, head_dim parity, vocab mismatch.
    let mut bad = cfg;
    bad.n_kv_head = 3;
    assert!(llama_gguf_bytes(&bad, &params, &tok, &options).is_err());
    let mut bad = cfg;
    bad.n_head = 8; // head_dim 4, ok; kv 2 divides 8... use d_model
    bad.d_model = 40; // head_dim 5, odd
    let err = llama_gguf_bytes(&bad, &params, &tok, &options)
        .unwrap_err()
        .to_string();
    assert!(err.contains("head_dim"), "{err}");
    let byte_tok = Tokenizer::byte_level();
    let err = llama_gguf_bytes(&cfg, &params, &byte_tok, &options)
        .unwrap_err()
        .to_string();
    assert!(err.contains("vocab"), "{err}");
}

#[test]
fn compat_report_passes_for_llama_arch() {
    let tok = tokenizer();
    let cfg = config(&tok);
    let params = tensors(&cfg, true);
    let bytes = export(&cfg, &params, &tok, Quantization::Q8_0);
    let file = parse_gguf_bytes(&bytes).unwrap();
    let report = llama_gguf_compat_report(&file);
    assert!(report.convertible, "{}", report.summary());
    assert!(report.blockers.is_empty());
    assert!(report.summary().contains("convertible"));
    assert!(!report.summary().contains("NOT convertible"));
    // Caveats are notes, not hidden: pre-tokenizer + unverified binary.
    assert!(report.notes.iter().any(|n| n.contains("pre-tokenizer")));
    assert!(report.notes.iter().any(|n| n.contains("llama.cpp binary")));
}

#[test]
fn gpt2_byte_alphabet_round_trips() {
    assert_eq!(gpt2_byte_to_unicode(b' '), 'Ġ');
    assert_eq!(gpt2_byte_to_unicode(b'\n'), 'Ċ');
    assert_eq!(gpt2_byte_to_unicode(b'a'), 'a');
    assert_eq!(gpt2_byte_to_unicode(0), 'Ā');
    assert_eq!(gpt2_byte_to_unicode(255), 'ÿ');
    let all: Vec<u8> = (0..=255).collect();
    let text: String = all.iter().map(|&b| gpt2_byte_to_unicode(b)).collect();
    assert_eq!(gpt2_unicode_to_bytes(&text), Some(all));
    // Printable ASCII (incl. "<eos>") is in the alphabet; special
    // tokens are told apart by token_type / exact string, not here.
    assert_eq!(gpt2_unicode_to_bytes("<eos>"), Some(b"<eos>".to_vec()));
    assert_eq!(gpt2_unicode_to_bytes("မြန်မာ"), None);
    // Myanmar bytes survive as a token string.
    let bytes = "မြန်မာ".as_bytes();
    let text: String = bytes.iter().map(|&b| gpt2_byte_to_unicode(b)).collect();
    assert_eq!(gpt2_unicode_to_bytes(&text).unwrap(), bytes);
}

#[test]
fn real_llama_core_params_export_and_round_trip() {
    // The integrator wiring: LlamaConfig -> LlamaGgufConfig is a
    // field-for-field map (context -> context_length), and
    // Llama::params() already uses GGUF names in [in, out] shapes.
    let tok = tokenizer();
    for tied in [false, true] {
        let mut core = LlamaConfig::new(tok.vocab_size(), 64, 32, 2, 4);
        core.n_kv_head = 2;
        core.tied_embeddings = tied;
        let model = Llama::new(core, &mut Rng::new(3)).unwrap();
        let cfg = LlamaGgufConfig {
            vocab_size: core.vocab_size,
            d_model: core.d_model,
            n_layer: core.n_layer,
            n_head: core.n_head,
            n_kv_head: core.n_kv_head,
            context_length: core.context,
            ffn_dim: core.ffn_dim,
            rope_theta: core.rope_theta,
            rms_eps: core.rms_eps,
        };
        let bytes = export(&cfg, model.params(), &tok, Quantization::F32);
        let back = llama_from_gguf_bytes(&bytes).unwrap();
        assert_eq!(back.config, cfg);
        assert_eq!(back.tied_output, tied);
        assert_eq!(back.tensors.len(), model.params().len());
        for (got, want) in back.tensors.iter().zip(model.params()) {
            assert_eq!(got.name, want.name);
            assert_eq!(got.shape, want.shape, "{}", want.name);
            assert_eq!(got.data, want.data, "{}", want.name);
        }
    }
}
