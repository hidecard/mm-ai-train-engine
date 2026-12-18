//! llama.cpp GGUF compatibility spike (docs/en/09-llama-gguf.md).
//!
//! The verdict under test: a trained `mmte-gpt` model is NOT losslessly
//! convertible to llama.cpp's `llama` architecture (learned positions vs
//! RoPE, LayerNorm vs RMSNorm, GELU MLP vs SwiGLU, biases vs none), so
//! the engine reports measured blockers and refuses the export instead
//! of writing a file that loads but computes garbage. The one piece of
//! genuine groundwork is `MetaValue::ArrayI32`, the GGUF element type
//! llama.cpp expects for `tokenizer.ggml.token_type`.

use mm_ai_train_engine::checkpoint::TextModelFile;
use mm_ai_train_engine::gguf::{
    architecture, check_llama_exportable, llama_compat_report, parse_gguf_bytes, save_text_gguf,
    write_gguf_bytes, MetaValue,
};
use mm_ai_train_engine::gpt::{Gpt, GptConfig};
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::tokenizer::BASE_VOCAB;

fn tiny_text_model() -> TextModelFile {
    let config = GptConfig {
        vocab_size: BASE_VOCAB,
        context: 16,
        d_model: 32,
        n_layer: 2,
        n_head: 4,
    };
    let model = Gpt::new(config, &mut Rng::new(7)).unwrap();
    TextModelFile {
        config,
        merges: Vec::new(),
        final_loss: 1.0,
        train_tokens: 100,
        params: model.params().to_vec(),
    }
}

#[test]
fn llama_report_names_every_architectural_blocker() {
    let report = llama_compat_report(&tiny_text_model());
    assert!(!report.convertible);
    let components: Vec<&str> = report.blockers.iter().map(|b| b.component).collect();
    assert_eq!(
        components,
        ["positions", "normalization", "ffn", "biases", "tokenizer"]
    );
    // Measured values from this model appear in the report.
    let positions = &report.blockers[0];
    assert!(positions.ours.contains("[16, 32]"), "{}", positions.ours);
    assert!(positions.llama.contains("RoPE"));
    assert!(report.blockers[1].llama.contains("RMSNorm"));
    assert!(report.blockers[2].ours.contains("[32, 128]"));
    assert!(report.blockers[2].llama.contains("SwiGLU"));
    assert!(report.blockers[4].ours.contains("0 merges"));
    // The tensors that genuinely would copy byte-for-byte are listed.
    assert!(report
        .exact_copies
        .iter()
        .any(|c| c == "tok_emb -> token_embd.weight"));
    assert!(report
        .exact_copies
        .iter()
        .any(|c| c == "block1.attn.q.weight -> blk.1.attn_q.weight"));
    assert!(report
        .exact_copies
        .iter()
        .any(|c| c.contains("llama.attention.head_count_kv=4")));
    let summary = report.summary();
    assert!(summary.contains("NOT convertible"));
    assert!(summary.contains("09-llama-gguf.md"));
}

#[test]
fn llama_export_guard_refuses_with_reasons() {
    let err = check_llama_exportable(&tiny_text_model()).unwrap_err();
    let message = err.to_string();
    assert!(message.contains("RoPE"), "{message}");
    assert!(message.contains("SwiGLU"), "{message}");
    assert!(message.contains("RMSNorm"), "{message}");
}

#[test]
fn mmte_gpt_gguf_does_not_claim_to_be_llama() {
    let dir = std::env::temp_dir().join(format!("mmte-gguf-llama-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    save_text_gguf(&path, &tiny_text_model()).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let file = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(architecture(&file), Some("mmte-gpt"));
    assert!(
        file.metadata.keys().all(|k| !k.starts_with("llama.")),
        "no llama.* metadata may be claimed: {:?}",
        file.metadata.keys().collect::<Vec<_>>()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn array_i32_matches_gguf_spec_bytes_and_round_trips() {
    // tokenizer.ggml.token_type values: 1 = NORMAL, 3 = CONTROL,
    // 6 = BYTE in llama.cpp's token-type enum.
    let metadata = vec![(
        "tokenizer.ggml.token_type".to_string(),
        MetaValue::ArrayI32(vec![1, 1, 3, 6]),
    )];
    let bytes = write_gguf_bytes(&metadata, &[]).unwrap();

    // Hand-built expected prefix per the GGUF v3 spec: magic, version,
    // tensor count, KV count (token_type + auto general.alignment),
    // then the KV: key string, value type 9 (ARRAY), element type 5
    // (INT32), element count, little-endian i32 values.
    let mut expected: Vec<u8> = Vec::new();
    expected.extend_from_slice(b"GGUF");
    expected.extend_from_slice(&3u32.to_le_bytes());
    expected.extend_from_slice(&0u64.to_le_bytes()); // tensors
    expected.extend_from_slice(&2u64.to_le_bytes()); // metadata KVs
    let key = "tokenizer.ggml.token_type";
    expected.extend_from_slice(&(key.len() as u64).to_le_bytes());
    expected.extend_from_slice(key.as_bytes());
    expected.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    expected.extend_from_slice(&5u32.to_le_bytes()); // INT32 elements
    expected.extend_from_slice(&4u64.to_le_bytes()); // count
    for value in [1i32, 1, 3, 6] {
        expected.extend_from_slice(&value.to_le_bytes());
    }
    assert_eq!(&bytes[..expected.len()], &expected[..]);

    let file = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(
        file.metadata["tokenizer.ggml.token_type"].as_i32_array(),
        Some(&[1, 1, 3, 6][..])
    );
    // It must not be silently reinterpreted as a u32 array.
    assert_eq!(
        file.metadata["tokenizer.ggml.token_type"].as_u32_array(),
        None
    );
}

#[test]
fn array_i32_negative_values_survive() {
    let metadata = vec![("k".to_string(), MetaValue::ArrayI32(vec![-2, 0, i32::MIN]))];
    let bytes = write_gguf_bytes(&metadata, &[]).unwrap();
    let file = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(
        file.metadata["k"].as_i32_array(),
        Some(&[-2, 0, i32::MIN][..])
    );
}
