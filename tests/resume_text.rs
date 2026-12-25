//! Text-training resume + tied embeddings: bit-exact checkpoint /
//! resume for GPT and llama, corrupt/mismatched checkpoint errors,
//! tied-embedding parameter counts and model-file/GGUF round-trips,
//! and the `train-text --resume/--checkpoint-out/--tied-embeddings`
//! CLI flags end to end.

use std::path::PathBuf;
use std::process::Command;

use mm_ai_train_engine::checkpoint::{
    load_any_model, load_text_model_any, load_text_train_checkpoint, save_gpt_train_checkpoint,
    save_llama_train_checkpoint, save_text_model_any, AnyModelFile, LlamaModelFile, TextModelFile,
    TextTrainCheckpoint,
};
use mm_ai_train_engine::gguf::Quantization;
use mm_ai_train_engine::gpt::{Gpt, GptConfig, GptTrainOptions, MaskedSequence, TextTrainState};
use mm_ai_train_engine::llama::{Llama, LlamaConfig};
use mm_ai_train_engine::nn::Param;
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::schedule::LrSchedule;
use mm_ai_train_engine::tokenizer::{Tokenizer, EOS_ID};

fn temp_path(tag: &str, ext: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mm-ai-train-engine-resume-text-{}-{tag}.{ext}",
        std::process::id()
    ))
}

/// Sequences exercising every resume-sensitive path: several short
/// ones (shuffle order matters) plus one longer than the context
/// window (random-offset windows consume RNG per epoch), one with a
/// masked prompt.
fn sequences(tok: &Tokenizer) -> Vec<MaskedSequence> {
    let docs = [
        "the cat sat on the mat",
        "yangon is the biggest city",
        "the dog ran to the river",
        "naypyidaw is the capital city",
        "a tiny model learns tiny text",
    ];
    let mut seqs: Vec<MaskedSequence> = docs
        .iter()
        .map(|doc| {
            let mut seq = tok.encode(doc);
            seq.push(EOS_ID);
            MaskedSequence::unmasked(seq)
        })
        .collect();
    let long = "the cat and the dog and the bird ".repeat(6);
    let mut seq = tok.encode(&long);
    seq.push(EOS_ID);
    seqs.push(MaskedSequence::unmasked(seq));
    let prompt = tok.encode("Question: biggest city? Answer:");
    let mut seq = prompt.clone();
    seq.extend(tok.encode(" Yangon."));
    seq.push(EOS_ID);
    seqs.push(MaskedSequence::with_prompt_len(seq, prompt.len()).unwrap());
    seqs
}

fn corpus_tokenizer() -> Tokenizer {
    let corpus = "the cat sat on the mat. yangon is the biggest city. \
                  the dog ran to the river. naypyidaw is the capital city. \
                  a tiny model learns tiny text. the cat and the dog and the bird. \
                  Question: biggest city? Answer: Yangon."
        .repeat(4);
    Tokenizer::train(&corpus, 320).unwrap()
}

fn train_options() -> GptTrainOptions {
    // Warmup+cosine so the schedule step matters, clipping on.
    GptTrainOptions::new(0.005)
        .with_schedule(LrSchedule::warmup_cosine(3, 40, 0.1).unwrap())
        .with_grad_clip(0.5)
}

fn assert_params_bit_exact(a: &[Param], b: &[Param]) {
    assert_eq!(a.len(), b.len(), "param count");
    for (pa, pb) in a.iter().zip(b) {
        assert_eq!(pa.name, pb.name);
        assert_eq!(pa.shape, pb.shape);
        assert_eq!(pa.data.len(), pb.data.len(), "{}", pa.name);
        for (i, (x, y)) in pa.data.iter().zip(&pb.data).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "param {} element {i}: {x} vs {y}",
                pa.name
            );
        }
    }
}

fn assert_state_equal(a: &TextTrainState, b: &TextTrainState) {
    assert_eq!(a.epoch, b.epoch);
    assert_eq!(a.options, b.options);
    assert_eq!(a.order, b.order);
    assert_eq!(a.rng.state(), b.rng.state());
    assert_eq!(a.optimizer.state(), b.optimizer.state());
}

#[test]
fn gpt_resume_is_bit_exact() {
    let tok = corpus_tokenizer();
    let seqs = sequences(&tok);
    let config = GptConfig {
        vocab_size: tok.vocab_size(),
        context: 16,
        d_model: 32,
        n_layer: 2,
        n_head: 4,
    };

    // Uninterrupted: 5 epochs.
    let mut whole = Gpt::new(config, &mut Rng::new(42)).unwrap();
    let mut whole_state = TextTrainState::new(train_options(), 7);
    whole
        .train_on_masked_sequences_with_state(&seqs, 5, &mut whole_state, |_, _| {})
        .unwrap();

    // Split: 2 epochs, checkpoint to disk, reload, 3 more.
    let path = temp_path("gpt", "ckpt");
    let mut split = Gpt::new(config, &mut Rng::new(42)).unwrap();
    let mut split_state = TextTrainState::new(train_options(), 7);
    split
        .train_on_masked_sequences_with_state(&seqs, 2, &mut split_state, |_, _| {})
        .unwrap();
    save_gpt_train_checkpoint(&path, &split, tok.merges(), &split_state).unwrap();

    let ckpt = match load_text_train_checkpoint(&path).unwrap() {
        TextTrainCheckpoint::Gpt(ckpt) => ckpt,
        other => panic!("expected gpt checkpoint, got arch {}", other.arch()),
    };
    assert_eq!(ckpt.config, config);
    assert!(!ckpt.tied_embeddings);
    assert_eq!(ckpt.merges, tok.merges());
    assert_eq!(ckpt.state.epoch, 2);
    let mut resumed = ckpt.to_gpt().unwrap();
    let mut resumed_state = ckpt.state;
    let mut epochs_seen = Vec::new();
    resumed
        .train_on_masked_sequences_with_state(&seqs, 3, &mut resumed_state, |epoch, _| {
            epochs_seen.push(epoch)
        })
        .unwrap();
    assert_eq!(epochs_seen, vec![3, 4, 5], "absolute epoch numbering");

    assert_params_bit_exact(whole.params(), resumed.params());
    assert_state_equal(&whole_state, &resumed_state);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn llama_tied_resume_is_bit_exact() {
    let tok = corpus_tokenizer();
    let seqs = sequences(&tok);
    let mut config = LlamaConfig::new(tok.vocab_size(), 16, 32, 2, 4);
    config.n_kv_head = 2; // GQA
    config.tied_embeddings = true;

    let mut whole = Llama::new(config, &mut Rng::new(42)).unwrap();
    let mut whole_state = TextTrainState::new(train_options(), 7);
    whole
        .train_on_masked_sequences_with_state(&seqs, 4, &mut whole_state, |_, _| {})
        .unwrap();

    let path = temp_path("llama", "ckpt");
    let mut split = Llama::new(config, &mut Rng::new(42)).unwrap();
    let mut split_state = TextTrainState::new(train_options(), 7);
    split
        .train_on_masked_sequences_with_state(&seqs, 1, &mut split_state, |_, _| {})
        .unwrap();
    save_llama_train_checkpoint(&path, &split, tok.merges(), &split_state).unwrap();

    let ckpt = match load_text_train_checkpoint(&path).unwrap() {
        TextTrainCheckpoint::Llama(ckpt) => ckpt,
        other => panic!("expected llama checkpoint, got arch {}", other.arch()),
    };
    assert_eq!(ckpt.config, config);
    assert!(ckpt.config.tied_embeddings);
    assert_eq!(ckpt.state.epoch, 1);
    let mut resumed = ckpt.to_llama().unwrap();
    let mut resumed_state = ckpt.state;
    resumed
        .train_on_masked_sequences_with_state(&seqs, 3, &mut resumed_state, |_, _| {})
        .unwrap();

    assert_params_bit_exact(whole.params(), resumed.params());
    assert_state_equal(&whole_state, &resumed_state);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn corrupt_and_mismatched_checkpoints_are_clear_errors() {
    let tok = corpus_tokenizer();
    let seqs = sequences(&tok);
    let config = GptConfig {
        vocab_size: tok.vocab_size(),
        context: 16,
        d_model: 32,
        n_layer: 1,
        n_head: 4,
    };
    let mut model = Gpt::new(config, &mut Rng::new(1)).unwrap();
    let mut state = TextTrainState::new(train_options(), 7);
    model
        .train_on_masked_sequences_with_state(&seqs, 1, &mut state, |_, _| {})
        .unwrap();
    let path = temp_path("corrupt", "ckpt");
    save_gpt_train_checkpoint(&path, &model, tok.merges(), &state).unwrap();
    let bytes = std::fs::read(&path).unwrap();

    // Garbage / a finished model file: not a checkpoint.
    let garbage = temp_path("garbage", "ckpt");
    std::fs::write(&garbage, b"not a checkpoint at all").unwrap();
    let err = load_text_train_checkpoint(&garbage)
        .unwrap_err()
        .to_string();
    assert!(err.contains("not a text training checkpoint"), "{err}");

    // Truncated mid-optimizer-state.
    std::fs::write(&garbage, &bytes[..bytes.len() / 2]).unwrap();
    assert!(load_text_train_checkpoint(&garbage).is_err());

    // Trailing garbage byte.
    let mut trailed = bytes.clone();
    trailed.push(0);
    std::fs::write(&garbage, &trailed).unwrap();
    let err = load_text_train_checkpoint(&garbage)
        .unwrap_err()
        .to_string();
    assert!(err.contains("trailing"), "{err}");

    // Config mismatch: flip the tied flag (offset: magic 4 + version
    // 4 + arch 1 + 5 config u32 = 29) — params then disagree with
    // the declared config and loading must refuse.
    let mut flipped = bytes.clone();
    flipped[29] ^= 1;
    std::fs::write(&garbage, &flipped).unwrap();
    assert!(load_text_train_checkpoint(&garbage).is_err());

    // Resuming onto a different number of sequences: order mismatch.
    let ckpt = match load_text_train_checkpoint(&path).unwrap() {
        TextTrainCheckpoint::Gpt(ckpt) => ckpt,
        _ => unreachable!(),
    };
    let mut resumed = ckpt.to_gpt().unwrap();
    let mut resumed_state = ckpt.state;
    let err = resumed
        .train_on_masked_sequences_with_state(&seqs[..3], 1, &mut resumed_state, |_, _| {})
        .unwrap_err()
        .to_string();
    assert!(err.contains("same sequences"), "{err}");

    // Saving with a tokenizer that disagrees with the config vocab.
    let other_tok = Tokenizer::train("completely different text here", 280).unwrap();
    if other_tok.vocab_size() != config.vocab_size {
        assert!(save_gpt_train_checkpoint(&garbage, &model, other_tok.merges(), &state).is_err());
    }

    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&garbage);
}

#[test]
fn gpt_tied_embeddings_smaller_trains_generates_and_round_trips() {
    let tok = corpus_tokenizer();
    let seqs = sequences(&tok);
    let config = GptConfig {
        vocab_size: tok.vocab_size(),
        context: 16,
        d_model: 32,
        n_layer: 2,
        n_head: 4,
    };
    let untied = Gpt::new(config, &mut Rng::new(42)).unwrap();
    let mut tied = Gpt::new_with_tied_embeddings(config, &mut Rng::new(42), true).unwrap();
    assert!(tied.tied_embeddings());
    assert!(!untied.tied_embeddings());
    assert_eq!(
        untied.param_count() - tied.param_count(),
        config.d_model * config.vocab_size,
        "tied saves exactly the head weight"
    );
    assert!(!tied.params().iter().any(|p| p.name == "head.weight"));
    assert!(tied.params().iter().any(|p| p.name == "head.bias"));
    // Same seed: every shared parameter initializes identically.
    for param in tied.params() {
        let other = untied
            .params()
            .iter()
            .find(|p| p.name == param.name)
            .unwrap();
        assert_eq!(param.data, other.data, "{}", param.name);
    }
    // Untied params do not fit a tied model and vice versa.
    assert!(Gpt::from_params_with_tied_embeddings(config, untied.params().to_vec(), true).is_err());
    assert!(Gpt::from_params(config, tied.params().to_vec()).is_err());

    // Trains (loss drops) and generates; cached == uncached greedy.
    let mut losses = Vec::new();
    tied.train_on_masked_sequences(&seqs, 30, 0.005, 7, |_, loss| losses.push(loss))
        .unwrap();
    assert!(losses[losses.len() - 1] < losses[0] * 0.7, "{losses:?}");
    let prompt = tok.encode("the cat");
    let cached = tied
        .generate(&prompt, 12, 0.0, 0, &mut Rng::new(1))
        .unwrap();
    let uncached = tied
        .generate_uncached(&prompt, 12, 0.0, 0, &mut Rng::new(1))
        .unwrap();
    assert_eq!(cached, uncached);
    assert!(!cached.is_empty());

    // Binary / JSON / GGUF model files preserve tied-ness + logits.
    let file = TextModelFile {
        config,
        merges: tok.merges().to_vec(),
        final_loss: *losses.last().unwrap(),
        train_tokens: 100,
        params: tied.params().to_vec(),
    };
    assert!(file.tied_embeddings());
    let want_logits = tied.logits(&prompt).unwrap();
    for ext in ["bin", "json", "gguf"] {
        let path = temp_path("tied-gpt", ext);
        save_text_model_any(&path, &file).unwrap();
        let back = load_text_model_any(&path).unwrap();
        assert!(back.tied_embeddings(), "{ext}");
        let model = back.to_gpt().unwrap();
        assert!(model.tied_embeddings(), "{ext}");
        assert_eq!(model.logits(&prompt).unwrap(), want_logits, "{ext}");
        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn llama_tied_embeddings_smaller_and_gguf_round_trips() {
    let tok = corpus_tokenizer();
    let seqs = sequences(&tok);
    let mut config = LlamaConfig::new(tok.vocab_size(), 16, 32, 2, 4);
    config.n_kv_head = 2;
    let untied = Llama::new(config, &mut Rng::new(42)).unwrap();
    config.tied_embeddings = true;
    let mut tied = Llama::new(config, &mut Rng::new(42)).unwrap();
    assert_eq!(
        untied.param_count() - tied.param_count(),
        config.d_model * config.vocab_size
    );
    assert!(!tied.params().iter().any(|p| p.name == "output.weight"));

    let mut losses = Vec::new();
    tied.train_on_masked_sequences(&seqs, 20, 0.005, 7, |_, loss| losses.push(loss))
        .unwrap();
    assert!(losses[losses.len() - 1] < losses[0], "{losses:?}");
    let prompt = tok.encode("the cat");
    assert!(!tied
        .generate(&prompt, 8, 0.0, 0, &mut Rng::new(1))
        .unwrap()
        .is_empty());

    // GGUF export omits output.weight (llama.cpp tied convention)
    // and loading it back recovers the tied model exactly.
    let file = LlamaModelFile {
        config,
        merges: tok.merges().to_vec(),
        final_loss: Some(*losses.last().unwrap()),
        train_tokens: Some(100),
        params: tied.params().to_vec(),
    };
    let path = temp_path("tied-llama", "gguf");
    file.save_gguf(&path, Quantization::F32).unwrap();
    let back = match load_any_model(&path).unwrap() {
        AnyModelFile::Llama(file) => file,
        _ => panic!("expected llama model file"),
    };
    assert!(back.config.tied_embeddings);
    assert!(!back.params.iter().any(|p| p.name == "output.weight"));
    assert_params_bit_exact(tied.params(), &back.params);
    assert_eq!(
        back.to_llama().unwrap().logits(&prompt).unwrap(),
        tied.logits(&prompt).unwrap()
    );
    let _ = std::fs::remove_file(&path);
}

// ------------------------------------------------------------- CLI

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_mm-ai-train")
}

fn run(args: &[&str]) -> (bool, String) {
    let output = Command::new(bin()).args(args).output().unwrap();
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    (output.status.success(), text)
}

#[test]
fn cli_train_text_resume_checkpoint_out_and_tied() {
    let dir = std::env::temp_dir().join(format!(
        "mm-ai-train-resume-text-cli-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let data = dir.join("qa.jsonl");
    std::fs::write(
        &data,
        "{\"question\": \"What is the biggest city?\", \"answer\": \"Yangon.\"}\n\
         {\"question\": \"What is the capital?\", \"answer\": \"Naypyidaw.\"}\n\
         {\"question\": \"Hello\", \"answer\": \"Hello! How are you?\"}\n",
    )
    .unwrap();
    let data = data.to_str().unwrap().to_string();
    let model = dir.join("m.bin").to_str().unwrap().to_string();
    let ckpt = dir.join("m.ckpt").to_str().unwrap().to_string();

    // Fresh tied GPT run with a resume checkpoint.
    let (ok, out) = run(&[
        "train-text",
        "--data",
        &data,
        "--epochs",
        "3",
        "--d-model",
        "32",
        "--context",
        "32",
        "--vocab",
        "320",
        "--tied-embeddings",
        "--out",
        &model,
        "--checkpoint-out",
        &ckpt,
    ]);
    assert!(ok, "{out}");
    assert!(out.contains("tied_embeddings=true"), "{out}");
    assert!(out.contains("saved resume checkpoint"), "{out}");

    // Resume for 2 more epochs (arch/tied inferred from checkpoint).
    let (ok, out) = run(&[
        "train-text",
        "--data",
        &data,
        "--epochs",
        "2",
        "--vocab",
        "320",
        "--resume",
        &ckpt,
        "--out",
        &model,
        "--checkpoint-out",
        &ckpt,
    ]);
    assert!(ok, "{out}");
    assert!(out.contains("resumed from"), "{out}");
    assert!(out.contains("epoch 5/5"), "{out}");

    // Config mismatch on resume is a clear error.
    let (ok, out) = run(&[
        "train-text",
        "--data",
        &data,
        "--epochs",
        "1",
        "--vocab",
        "320",
        "--layers",
        "3",
        "--resume",
        &ckpt,
        "--out",
        &model,
    ]);
    assert!(!ok, "{out}");
    assert!(out.contains("config mismatch"), "{out}");

    // A finished model file cannot be resumed from.
    let (ok, out) = run(&[
        "train-text",
        "--data",
        &data,
        "--epochs",
        "1",
        "--resume",
        &model,
        "--out",
        &model,
    ]);
    assert!(!ok, "{out}");
    assert!(out.contains("no resume state"), "{out}");

    // Tied llama: GGUF out + checkpoint, then resume.
    let llama_model = dir.join("l.gguf").to_str().unwrap().to_string();
    let llama_ckpt = dir.join("l.ckpt").to_str().unwrap().to_string();
    let (ok, out) = run(&[
        "train-text",
        "--arch",
        "llama",
        "--data",
        &data,
        "--epochs",
        "3",
        "--d-model",
        "32",
        "--context",
        "32",
        "--vocab",
        "320",
        "--tied-embeddings",
        "true",
        "--out",
        &llama_model,
        "--checkpoint-out",
        &llama_ckpt,
    ]);
    assert!(ok, "{out}");
    assert!(out.contains("tied_embeddings=true"), "{out}");
    let (ok, out) = run(&[
        "train-text",
        "--data",
        &data,
        "--epochs",
        "1",
        "--vocab",
        "320",
        "--resume",
        &llama_ckpt,
        "--out",
        &llama_model,
    ]);
    assert!(ok, "{out}");
    assert!(out.contains("epoch 4/4"), "{out}");
    // The tied GGUF generates.
    let (ok, out) = run(&[
        "generate",
        "--model",
        &llama_model,
        "--prompt",
        "Question: Hello\nAnswer:",
        "--tokens",
        "5",
        "--temperature",
        "0",
    ]);
    assert!(ok, "{out}");

    let _ = std::fs::remove_dir_all(&dir);
}
