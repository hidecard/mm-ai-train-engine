//! Text stage tests: byte-BPE tokenizer, tiny GPT training/generation,
//! text model file round-trips (binary + JSON), text JSONL loading.

use mm_ai_train_engine::checkpoint::{
    load_any_model, load_text_model_any, save_text_model_any, AnyModelFile, TextModelFile,
};
use mm_ai_train_engine::formats::{format_qa, qa_prompt, text_documents_from_jsonl_str};
use mm_ai_train_engine::gpt::{Gpt, GptConfig, MaskedSequence};
use mm_ai_train_engine::optim::AdamW;
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::tokenizer::{Tokenizer, EOS_ID};

fn temp_path(tag: &str, ext: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "mm-ai-train-engine-text-test-{}-{tag}.{ext}",
        std::process::id()
    ))
}

#[test]
fn tokenizer_round_trips_myanmar_english_and_emoji() {
    let corpus = "မင်္ဂလာပါ hello world. ရန်ကုန်မြို့ Yangon city. ".repeat(15);
    let tok = Tokenizer::train(&corpus, 384).unwrap();
    for text in [
        "မင်္ဂလာပါ! Hello, Mm AI Train Engine.",
        "ရန်ကုန်မြို့သည် မြန်မာနိုင်ငံ၏ အကြီးဆုံးမြို့ ဖြစ်သည်။",
        "emoji 🚀 and numbers ၁၂၃ 456, punctuation?!",
        "unseen words xyzzy plugh",
    ] {
        let ids = tok.encode(text);
        assert!(!ids.contains(&EOS_ID));
        assert_eq!(tok.decode(&ids).unwrap(), text);
    }
}

#[test]
fn text_jsonl_documents_and_qa_template() {
    let jsonl = "\
{\"text\": \"raw document here\"}
{\"question\": \"What is the capital of Myanmar?\", \"answer\": \"Naypyidaw.\"}

{\"question\": \"မင်္ဂလာပါ\", \"answer\": \"မင်္ဂလာပါ။\"}
";
    let docs = text_documents_from_jsonl_str(jsonl).unwrap();
    assert_eq!(docs.len(), 3);
    assert_eq!(docs[0], "raw document here");
    assert_eq!(
        docs[1],
        "Question: What is the capital of Myanmar?\nAnswer: Naypyidaw."
    );
    assert_eq!(qa_prompt("Hello?"), "Question: Hello?\nAnswer:");
    assert_eq!(format_qa(" Q ", " A "), "Question: Q\nAnswer: A");
    // Bad records are clear errors.
    assert!(text_documents_from_jsonl_str("{\"features\": [1, 2], \"label\": 0}").is_err());
    assert!(text_documents_from_jsonl_str("{\"question\": \"only q\"}").is_err());
    assert!(text_documents_from_jsonl_str("{\"text\": 42}").is_err());
    assert!(text_documents_from_jsonl_str("").is_err());
}

#[test]
fn tiny_gpt_learns_qa_and_model_file_round_trips() {
    let docs = vec![
        format_qa("What is the capital of Myanmar?", "Naypyidaw."),
        format_qa("What is the biggest city?", "Yangon."),
        format_qa("မင်္ဂလာပါ", "မင်္ဂလာပါ။ နေကောင်းပါသလား?"),
        format_qa("Hello", "Hello! How are you?"),
    ];
    let corpus = docs.join("\n").repeat(3);
    let tok = Tokenizer::train(&corpus, 384).unwrap();
    let sequences: Vec<Vec<usize>> = docs
        .iter()
        .cycle()
        .take(8)
        .map(|doc| {
            let mut seq = tok.encode(doc);
            seq.push(EOS_ID);
            seq
        })
        .collect();
    let config = GptConfig {
        vocab_size: tok.vocab_size(),
        context: 40,
        d_model: 32,
        n_layer: 2,
        n_head: 4,
    };
    let mut model = Gpt::new(config, &mut Rng::new(42)).unwrap();
    let mut losses = Vec::new();
    let final_loss = model
        .train_on_sequences(&sequences, 60, 0.005, 42, |_, loss| losses.push(loss))
        .unwrap();
    assert!(
        final_loss < losses[0] * 0.25,
        "loss {} -> {final_loss}",
        losses[0]
    );

    let answer = |m: &Gpt, t: &Tokenizer, question: &str| -> String {
        let prompt = t.encode(&qa_prompt(question));
        let out = m.generate(&prompt, 30, 0.0, 0, &mut Rng::new(1)).unwrap();
        t.decode(&out).unwrap().trim().to_string()
    };
    assert!(
        answer(&model, &tok, "What is the capital of Myanmar?").contains("Naypyidaw"),
        "capital answer"
    );
    assert!(
        answer(&model, &tok, "Hello").contains("How are you"),
        "hello answer"
    );

    // Binary + JSON round-trip: identical greedy answers.
    let file = TextModelFile {
        config,
        merges: tok.merges().to_vec(),
        final_loss,
        train_tokens: sequences.iter().map(|s| s.len()).sum(),
        params: model.params().to_vec(),
    };
    for ext in ["bin", "json"] {
        let path = temp_path("roundtrip", ext);
        save_text_model_any(&path, &file).unwrap();
        let loaded = load_text_model_any(&path).unwrap();
        assert_eq!(loaded.config, config);
        assert_eq!(loaded.merges, file.merges);
        let loaded_tok = loaded.tokenizer().unwrap();
        let loaded_model = loaded.to_gpt().unwrap();
        assert_eq!(
            answer(
                &loaded_model,
                &loaded_tok,
                "What is the capital of Myanmar?"
            ),
            answer(&model, &tok, "What is the capital of Myanmar?")
        );
        match load_any_model(&path).unwrap() {
            AnyModelFile::Text(_) => {}
            AnyModelFile::Mlp(_) => panic!("text model sniffed as MLP"),
            AnyModelFile::Image(_) => panic!("text model sniffed as image"),
            AnyModelFile::Llama(_) => panic!("text model sniffed as llama"),
            AnyModelFile::Audio(_) | AnyModelFile::Forecast(_) => {
                panic!("text model sniffed as audio/forecast")
            }
        }
        let _ = std::fs::remove_file(&path);
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn kv_cache_decode_matches_full_forward_and_uncached_generate() {
    // vocab < EOS_ID, so generation never stops early on <eos>.
    let config = GptConfig {
        vocab_size: 64,
        context: 16,
        d_model: 32,
        n_layer: 2,
        n_head: 4,
    };
    let model = Gpt::new(config, &mut Rng::new(7)).unwrap();

    // Prefill + incremental decode logits match the last row of a
    // full-prefix forward at every step.
    let prompt = vec![3usize, 11, 7, 42, 5];
    let mut cache = model.new_cache();
    assert!(cache.is_empty());
    assert_eq!(cache.capacity(), 16);
    let mut prefix = prompt.clone();
    let cached = model.prefill(&mut cache, &prompt).unwrap();
    assert_eq!(cache.len(), prompt.len());
    let full = model.logits(&prefix).unwrap();
    let diff = max_abs_diff(&cached, &full[full.len() - 64..]);
    assert!(diff < 1e-5, "prefill logits diff {diff}");
    for &token in &[9usize, 9, 20, 1, 33] {
        let cached = model.decode_step(&mut cache, token).unwrap();
        prefix.push(token);
        assert_eq!(cache.len(), prefix.len());
        let full = model.logits(&prefix).unwrap();
        let diff = max_abs_diff(&cached, &full[full.len() - 64..]);
        assert!(diff < 1e-5, "decode logits diff {diff} at {prefix:?}");
    }

    // Greedy generation is token-identical cached vs uncached:
    // within the context, crossing the slide boundary repeatedly,
    // starting exactly at the context, and starting beyond it
    // (prompt longer than context is windowed to its last tokens).
    for (prompt, max_tokens) in [
        (vec![3usize, 11, 7, 42, 5], 40usize),
        ((0..16).map(|i| (i * 5) % 61 + 1).collect::<Vec<_>>(), 12),
        ((0..25).map(|i| (i * 3) % 61 + 1).collect::<Vec<_>>(), 12),
    ] {
        let cached = model
            .generate(&prompt, max_tokens, 0.0, 0, &mut Rng::new(1))
            .unwrap();
        let uncached = model
            .generate_uncached(&prompt, max_tokens, 0.0, 0, &mut Rng::new(1))
            .unwrap();
        assert_eq!(cached.len(), max_tokens);
        assert_eq!(cached, uncached, "prompt {prompt:?}");
    }
    // Sampled generation with the same seed also agrees.
    let prompt = vec![3usize, 11, 7, 42, 5];
    assert_eq!(
        model
            .generate(&prompt, 20, 0.8, 5, &mut Rng::new(99))
            .unwrap(),
        model
            .generate_uncached(&prompt, 20, 0.8, 5, &mut Rng::new(99))
            .unwrap()
    );

    // Errors leave the cache unchanged: full cache, bad token,
    // prefill overflow, cache from a different config.
    let mut cache = model.new_cache();
    model.prefill(&mut cache, &[1usize; 16]).unwrap();
    assert!(model.decode_step(&mut cache, 2).is_err());
    assert_eq!(cache.len(), 16);
    cache.clear();
    assert!(cache.is_empty());
    assert!(model.decode_step(&mut cache, 64).is_err());
    assert!(model.prefill(&mut cache, &[1usize; 17]).is_err());
    assert!(model.prefill(&mut cache, &[]).is_err());
    assert_eq!(cache.len(), 0);
    let other = Gpt::new(
        GptConfig {
            context: 8,
            ..config
        },
        &mut Rng::new(7),
    )
    .unwrap();
    let mut foreign = other.new_cache();
    assert!(model.decode_step(&mut foreign, 1).is_err());
}

#[test]
fn masked_loss_ignores_masked_targets_and_matches_unmasked_when_all_true() {
    let config = GptConfig {
        vocab_size: 32,
        context: 16,
        d_model: 16,
        n_layer: 2,
        n_head: 2,
    };
    let model = Gpt::new(config, &mut Rng::new(3)).unwrap();

    // The last token is a masked target only (it is never an input),
    // so changing it must change neither the loss nor the gradient:
    // after one identical training step the parameters still agree.
    let mask = vec![false, false, false, true, true, false];
    let a = MaskedSequence::new(vec![5, 6, 7, 8, 9, 10], mask.clone()).unwrap();
    let b = MaskedSequence::new(vec![5, 6, 7, 8, 9, 11], mask).unwrap();
    assert_eq!(a.contributing_targets(), 2);
    let (loss_a, loss_b) = (
        model.loss_masked(&a).unwrap(),
        model.loss_masked(&b).unwrap(),
    );
    assert!(
        (loss_a - loss_b).abs() < 1e-6,
        "masked target changed loss: {loss_a} vs {loss_b}"
    );
    let (mut model_a, mut model_b) = (model.clone(), model.clone());
    let step_a = model_a
        .train_step_masked(&a, &mut AdamW::new(0.01), 1.0)
        .unwrap();
    let step_b = model_b
        .train_step_masked(&b, &mut AdamW::new(0.01), 1.0)
        .unwrap();
    assert!((step_a - step_b).abs() < 1e-6);
    for (pa, pb) in model_a.params().iter().zip(model_b.params()) {
        let diff = max_abs_diff(&pa.data, &pb.data);
        assert!(
            diff < 1e-6,
            "masked target changed params {}: {diff}",
            pa.name
        );
    }

    // with_prompt_len masks exactly the prompt; the first answer
    // token (predicted from the last prompt token) still counts.
    let qa = MaskedSequence::with_prompt_len(vec![5, 6, 7, 8, 9], 3).unwrap();
    assert_eq!(qa.loss_mask, vec![false, false, false, true, true]);
    assert_eq!(qa.contributing_targets(), 2);

    // All-true mask is plain training: same loss, and the masked
    // training loop reproduces train_on_sequences exactly.
    let tokens = vec![5usize, 6, 7, 8, 9, 10];
    let plain = model.loss(&tokens).unwrap();
    let unmasked = model
        .loss_masked(&MaskedSequence::unmasked(tokens.clone()))
        .unwrap();
    assert!((plain - unmasked).abs() < 1e-6, "{plain} vs {unmasked}");
    let sequences = vec![tokens.clone(), vec![1usize, 2, 3, 4, 5]];
    let masked: Vec<MaskedSequence> = sequences
        .iter()
        .map(|s| MaskedSequence::unmasked(s.clone()))
        .collect();
    let (mut plain_model, mut masked_model) = (model.clone(), model.clone());
    let plain_final = plain_model
        .train_on_sequences(&sequences, 3, 0.01, 42, |_, _| {})
        .unwrap();
    let masked_final = masked_model
        .train_on_masked_sequences(&masked, 3, 0.01, 42, |_, _| {})
        .unwrap();
    assert!((plain_final - masked_final).abs() < 1e-9);
    for (pa, pb) in plain_model.params().iter().zip(masked_model.params()) {
        assert!(max_abs_diff(&pa.data, &pb.data) < 1e-6, "{}", pa.name);
    }

    // Invalid masks are errors, not silent no-ops.
    assert!(MaskedSequence::new(vec![1, 2], vec![true]).is_err());
    assert!(MaskedSequence::with_prompt_len(vec![1, 2], 3).is_err());
    let all_masked = MaskedSequence::with_prompt_len(vec![1, 2, 3], 3).unwrap();
    assert_eq!(all_masked.contributing_targets(), 0);
    assert!(model.loss_masked(&all_masked).is_err());
    let mut model = model.clone();
    assert!(model
        .train_on_masked_sequences(&[all_masked], 1, 0.01, 42, |_, _| {})
        .is_err());
}

#[test]
fn masked_training_learns_answers_from_prompts() {
    // Q&A-like data: a shared prompt prefix, a distinguishing prompt
    // token, then the answer. Only answer tokens are targets.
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

    let config = GptConfig {
        vocab_size: 32,
        context: 16,
        d_model: 32,
        n_layer: 2,
        n_head: 4,
    };
    let mut model = Gpt::new(config, &mut Rng::new(42)).unwrap();
    let before: f32 = sequences[..4]
        .iter()
        .map(|s| model.loss_masked(s).unwrap())
        .sum::<f32>()
        / 4.0;
    let mut losses = Vec::new();
    // 100 epochs, not 50: at 50 this tiny model's exact greedy
    // answers are chaotically sensitive to ~1e-6 trajectory
    // perturbations (clip-norm rounding, libm ulp differences across
    // platforms) and can land in a wrong basin on some CI runners.
    // At 100 epochs the loss is ~0.0006 with logit gaps > 7, which
    // is perturbation-invariant.
    let final_loss = model
        .train_on_masked_sequences(&sequences, 100, 0.01, 42, |_, loss| losses.push(loss))
        .unwrap();
    assert!(
        final_loss < before as f64 * 0.4,
        "masked loss {before} -> {final_loss}"
    );
    assert!(final_loss < 1.0, "final masked loss {final_loss}");
    // Greedy answers conditioned on each prompt.
    for (prompt, answer) in &qa {
        let generated = model
            .generate(prompt, answer.len(), 0.0, 0, &mut Rng::new(1))
            .unwrap();
        assert_eq!(&generated, answer, "prompt {prompt:?}");
    }
}

#[test]
fn context_256_forward_prefill_and_generate() {
    let config = GptConfig {
        vocab_size: 64,
        context: 256,
        d_model: 32,
        n_layer: 2,
        n_head: 4,
    };
    let model = Gpt::new(config, &mut Rng::new(9)).unwrap();

    // Full forward + cached prefill at 200 and at exactly 256.
    for len in [200usize, 256] {
        let prompt: Vec<usize> = (0..len).map(|i| (i * 7) % 61 + 1).collect();
        let full = model.logits(&prompt).unwrap();
        assert_eq!(full.len(), len * 64);
        assert!(full.iter().all(|v| v.is_finite()));
        let mut cache = model.new_cache();
        let cached = model.prefill(&mut cache, &prompt).unwrap();
        assert_eq!(cache.len(), len);
        let diff = max_abs_diff(&cached, &full[full.len() - 64..]);
        assert!(diff < 1e-4, "context {len} prefill diff {diff}");
    }

    // Generation within the context (200 + 16 < 256, incremental)
    // and sliding past a full 256 window both match uncached.
    let prompt: Vec<usize> = (0..200).map(|i| (i * 7) % 61 + 1).collect();
    let cached = model
        .generate(&prompt, 16, 0.0, 0, &mut Rng::new(1))
        .unwrap();
    let uncached = model
        .generate_uncached(&prompt, 16, 0.0, 0, &mut Rng::new(1))
        .unwrap();
    assert_eq!(cached.len(), 16);
    assert_eq!(cached, uncached);

    let prompt: Vec<usize> = (0..256).map(|i| (i * 7) % 61 + 1).collect();
    let cached = model
        .generate(&prompt, 4, 0.0, 0, &mut Rng::new(1))
        .unwrap();
    let uncached = model
        .generate_uncached(&prompt, 4, 0.0, 0, &mut Rng::new(1))
        .unwrap();
    assert_eq!(cached.len(), 4);
    assert_eq!(cached, uncached);
}
