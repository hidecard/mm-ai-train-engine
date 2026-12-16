//! Text stage tests: byte-BPE tokenizer, tiny GPT training/generation,
//! text model file round-trips (binary + JSON), text JSONL loading.

use mm_ai_train_engine::checkpoint::{
    load_any_model, load_text_model_any, save_text_model_any, AnyModelFile, TextModelFile,
};
use mm_ai_train_engine::formats::{format_qa, qa_prompt, text_documents_from_jsonl_str};
use mm_ai_train_engine::gpt::{Gpt, GptConfig};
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
        }
        let _ = std::fs::remove_file(&path);
    }
}
