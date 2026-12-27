//! Text augmentation tests: determinism, identity at rate 0, op
//! semantics (dropout/swap/duplication), Myanmar token safety,
//! numeric-token protection, Q&A prompt preservation, caps and
//! validation.

use mm_ai_train_engine::formats::{format_qa, qa_prompt, TextDocument};
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::text_augment::{
    augment_document, augment_documents, augment_lines, augment_qa, augment_text, QaAugmentTarget,
    TextAugmentConfig, MAX_TEXT_AUGMENT_CHARS, MAX_TEXT_AUGMENT_COPIES,
};

/// Config with every op off; tests enable one op at a time.
fn off() -> TextAugmentConfig {
    TextAugmentConfig {
        copies: 1,
        dropout_rate: 0.0,
        swap_rate: 0.0,
        duplication_rate: 0.0,
        qa_target: QaAugmentTarget::Question,
        protect_numeric_tokens: true,
        max_chars: 100_000,
        seed: 42,
    }
}

fn sorted_tokens(text: &str) -> Vec<&str> {
    let mut tokens: Vec<&str> = text.split_whitespace().collect();
    tokens.sort_unstable();
    tokens
}

const LONG: &str = "the quick brown fox jumps over the lazy dog near the river \
bank while birds sing softly in the tall green trees above the quiet village \
and children play games beside the old stone bridge every bright morning";

#[test]
fn defaults_are_conservative_and_question_only() {
    let config = TextAugmentConfig::default();
    assert_eq!(config.copies, 1);
    assert!(config.dropout_rate <= 0.1);
    assert!(config.swap_rate <= 0.05);
    assert_eq!(config.duplication_rate, 0.0);
    assert_eq!(config.qa_target, QaAugmentTarget::Question);
    assert!(config.protect_numeric_tokens);
    assert!(config.validate().is_ok());
}

#[test]
fn deterministic_for_same_seed() {
    let config = TextAugmentConfig {
        dropout_rate: 0.3,
        swap_rate: 0.3,
        duplication_rate: 0.2,
        copies: 3,
        ..off()
    };
    let docs = vec![
        TextDocument::Text(LONG.to_string()),
        TextDocument::Qa {
            question: "what is the capital city of this country today".to_string(),
            answer: "the capital is the largest city".to_string(),
        },
    ];
    let a = augment_documents(&docs, &config).unwrap();
    let b = augment_documents(&docs, &config).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.len(), docs.len() * 4);

    // Single-copy helper is deterministic given the same RNG seed.
    let one = augment_text(LONG, &config, &mut Rng::new(7)).unwrap();
    let two = augment_text(LONG, &config, &mut Rng::new(7)).unwrap();
    assert_eq!(one, two);
}

#[test]
fn different_seeds_differ() {
    let config = TextAugmentConfig {
        dropout_rate: 0.5,
        ..off()
    };
    let a = augment_text(LONG, &config, &mut Rng::new(1)).unwrap();
    let b = augment_text(LONG, &config, &mut Rng::new(2)).unwrap();
    assert_ne!(a, b);
}

#[test]
fn appending_documents_keeps_earlier_copies() {
    let config = TextAugmentConfig {
        dropout_rate: 0.4,
        copies: 2,
        ..off()
    };
    let docs = vec![TextDocument::Text(LONG.to_string())];
    let before = augment_documents(&docs, &config).unwrap();
    let mut more = docs.clone();
    more.push(TextDocument::Text("another document entirely".to_string()));
    let after = augment_documents(&more, &config).unwrap();
    assert_eq!(&after[..before.len()], &before[..]);
}

#[test]
fn rate_zero_is_verbatim_identity() {
    let config = off();
    assert!(config.is_identity());
    // Odd whitespace, blank lines and trailing spaces survive.
    let text = "hello   world\n\n  spaced\tout  \nlast line";
    let out = augment_text(text, &config, &mut Rng::new(42)).unwrap();
    assert_eq!(out, text);

    let docs = vec![TextDocument::Qa {
        question: "what  is   this".to_string(),
        answer: "a  test".to_string(),
    }];
    let expanded = augment_documents(&docs, &config).unwrap();
    assert_eq!(expanded.len(), 2);
    assert_eq!(expanded[0], expanded[1]);
}

#[test]
fn dropout_only_removes_words_and_never_empties() {
    let config = TextAugmentConfig {
        dropout_rate: 1.0,
        protect_numeric_tokens: false,
        ..off()
    };
    // Even at rate 1.0 one word remains.
    let out = augment_text("one two three four", &config, &mut Rng::new(3)).unwrap();
    assert_eq!(out, "one");
    let out = augment_text("only", &config, &mut Rng::new(3)).unwrap();
    assert_eq!(out, "only");

    let config = TextAugmentConfig {
        dropout_rate: 0.5,
        ..off()
    };
    let out = augment_text(LONG, &config, &mut Rng::new(9)).unwrap();
    assert!(!out.is_empty());
    assert!(out.split_whitespace().count() < LONG.split_whitespace().count());
    // Every surviving token came from the input, in order.
    let mut input = LONG.split_whitespace();
    for token in out.split_whitespace() {
        assert!(input.any(|t| t == token), "unexpected token {token:?}");
    }
}

#[test]
fn swap_only_permutes_adjacent_pairs() {
    let config = TextAugmentConfig {
        swap_rate: 1.0,
        ..off()
    };
    let out = augment_text("a b c d e", &config, &mut Rng::new(5)).unwrap();
    assert_eq!(out, "b a d c e");

    let config = TextAugmentConfig {
        swap_rate: 0.5,
        ..off()
    };
    let out = augment_text(LONG, &config, &mut Rng::new(5)).unwrap();
    assert_eq!(sorted_tokens(&out), sorted_tokens(LONG));
}

#[test]
fn duplication_repeats_words_in_place() {
    let config = TextAugmentConfig {
        duplication_rate: 1.0,
        ..off()
    };
    let out = augment_text("the cat sat", &config, &mut Rng::new(5)).unwrap();
    assert_eq!(out, "the the cat cat sat sat");
}

#[test]
fn combined_ops_only_reuse_input_tokens() {
    let config = TextAugmentConfig {
        dropout_rate: 0.3,
        swap_rate: 0.4,
        duplication_rate: 0.3,
        ..off()
    };
    let input: Vec<&str> = LONG.split_whitespace().collect();
    for seed in 0..20 {
        let out = augment_text(LONG, &config, &mut Rng::new(seed)).unwrap();
        assert!(!out.trim().is_empty());
        for token in out.split_whitespace() {
            assert!(input.contains(&token), "invented token {token:?}");
        }
    }
}

#[test]
fn myanmar_tokens_survive_whole() {
    // Space-separated Myanmar with combining marks; tokens must
    // never be split into partial graphemes.
    let text = "ကျွန်တော် ကျောင်း သို့ နေ့တိုင်း သွားသည် စာအုပ် များ ဖတ်သည် ဆရာ က သင်ကြားပေးသည်";
    let input: Vec<&str> = text.split_whitespace().collect();
    let config = TextAugmentConfig {
        dropout_rate: 0.4,
        swap_rate: 0.4,
        duplication_rate: 0.3,
        ..off()
    };
    for seed in 0..20 {
        let out = augment_text(text, &config, &mut Rng::new(seed)).unwrap();
        assert!(!out.trim().is_empty());
        for token in out.split_whitespace() {
            assert!(input.contains(&token), "split/invented token {token:?}");
        }
    }
}

#[test]
fn numeric_tokens_are_protected_by_default() {
    let config = TextAugmentConfig {
        dropout_rate: 1.0,
        swap_rate: 1.0,
        duplication_rate: 1.0,
        ..off()
    };
    // ASCII and Myanmar digits: never dropped, duplicated or moved.
    let out = augment_text("in 2026 there were ၅၀ people", &config, &mut Rng::new(1)).unwrap();
    assert!(out.split_whitespace().any(|t| t == "2026"), "{out}");
    assert!(out.split_whitespace().any(|t| t == "၅၀"), "{out}");
    assert_eq!(out.matches("2026").count(), 1);

    // Protection can be switched off explicitly.
    let config = TextAugmentConfig {
        protect_numeric_tokens: false,
        ..config
    };
    let out = augment_text("in 2026 there were people", &config, &mut Rng::new(1)).unwrap();
    assert!(!out.split_whitespace().any(|t| t == "2026"), "{out}");
}

#[test]
fn qa_default_augments_question_and_preserves_answer() {
    let config = TextAugmentConfig {
        dropout_rate: 0.5,
        swap_rate: 0.5,
        copies: 4,
        ..off()
    };
    let question = "what is the name of the largest city in the whole country";
    let answer = "The largest city is Yangon, founded long ago.";
    let docs = vec![TextDocument::Qa {
        question: question.to_string(),
        answer: answer.to_string(),
    }];
    let expanded = augment_documents(&docs, &config).unwrap();
    assert_eq!(expanded.len(), 5);
    assert_eq!(expanded[0], docs[0], "original comes first");
    for doc in &expanded[1..] {
        match doc {
            TextDocument::Qa {
                question: q,
                answer: a,
            } => {
                assert_eq!(a, answer, "answer must be verbatim");
                assert!(!q.trim().is_empty());
                // Prompt-mask boundary intact: the formatted
                // document still starts with its own prompt.
                assert!(format_qa(q, a).starts_with(&qa_prompt(q)));
            }
            other => panic!("expected Qa, got {other:?}"),
        }
    }
}

#[test]
fn qa_answer_and_both_targets() {
    let question = "what is the name of the largest city in the whole country";
    let answer = "the largest city in the country is the old capital city";
    let base = TextAugmentConfig {
        dropout_rate: 0.5,
        ..off()
    };

    let config = TextAugmentConfig {
        qa_target: QaAugmentTarget::Answer,
        ..base
    };
    let (q, a) = augment_qa(question, answer, &config, &mut Rng::new(11)).unwrap();
    assert_eq!(q, question, "question verbatim for Answer target");
    assert!(!a.trim().is_empty());

    let config = TextAugmentConfig {
        qa_target: QaAugmentTarget::Both,
        ..base
    };
    let (q, a) = augment_qa(question, answer, &config, &mut Rng::new(11)).unwrap();
    assert!(!q.trim().is_empty() && !a.trim().is_empty());
}

#[test]
fn batch_counts_originals_first_and_copies_zero() {
    let docs = vec![
        TextDocument::Text(LONG.to_string()),
        TextDocument::Text("short one".to_string()),
    ];
    let config = TextAugmentConfig {
        dropout_rate: 0.2,
        copies: 2,
        ..off()
    };
    let expanded = augment_documents(&docs, &config).unwrap();
    assert_eq!(expanded.len(), 6);
    assert_eq!(expanded[0], docs[0]);
    assert_eq!(expanded[3], docs[1]);

    let config = TextAugmentConfig {
        copies: 0,
        ..config
    };
    assert_eq!(augment_documents(&docs, &config).unwrap(), docs);

    // augment_document with an explicit RNG matches the same shape.
    let one = augment_document(&docs[0], &config, &mut Rng::new(1)).unwrap();
    assert_eq!(one, vec![docs[0].clone()]);
}

#[test]
fn lines_preserve_blank_lines_and_structure() {
    let lines = vec![
        "first line of the document here".to_string(),
        String::new(),
        "third line follows the blank one".to_string(),
    ];
    let config = TextAugmentConfig {
        dropout_rate: 0.3,
        copies: 1,
        ..off()
    };
    let expanded = augment_lines(&lines, &config).unwrap();
    // Blank line contributes only itself.
    assert_eq!(expanded.len(), 5);
    assert_eq!(expanded[0], lines[0]);
    assert_eq!(expanded[2], "");
    assert_eq!(expanded[3], lines[2]);

    // Multi-line text keeps its line count and blank lines.
    let text = "alpha beta gamma delta\n\nepsilon zeta eta theta";
    let out = augment_text(text, &config, &mut Rng::new(4)).unwrap();
    let out_lines: Vec<&str> = out.split('\n').collect();
    assert_eq!(out_lines.len(), 3);
    assert_eq!(out_lines[1], "");
}

#[test]
fn caps_and_validation() {
    // Over max_chars: single-copy helpers error…
    let config = TextAugmentConfig {
        dropout_rate: 0.5,
        max_chars: 10,
        ..off()
    };
    assert!(augment_text(LONG, &config, &mut Rng::new(1)).is_err());
    assert!(augment_qa(LONG, "short", &config, &mut Rng::new(1)).is_err());

    // …but batch helpers pass the document through unaugmented.
    let docs = vec![TextDocument::Text(LONG.to_string())];
    let expanded = augment_documents(&docs, &config).unwrap();
    assert_eq!(expanded, docs);
    let lines = vec![LONG.to_string()];
    assert_eq!(augment_lines(&lines, &config).unwrap(), lines);

    // Whitespace-only documents yield only the original.
    let docs = vec![TextDocument::Text("   \n  ".to_string())];
    let config = TextAugmentConfig {
        dropout_rate: 0.5,
        copies: 3,
        ..off()
    };
    assert_eq!(augment_documents(&docs, &config).unwrap(), docs);
    assert_eq!(
        augment_text("   ", &config, &mut Rng::new(1)).unwrap(),
        "   "
    );

    // Invalid configs are rejected everywhere.
    for bad in [
        TextAugmentConfig {
            dropout_rate: 1.5,
            ..off()
        },
        TextAugmentConfig {
            swap_rate: f32::NAN,
            ..off()
        },
        TextAugmentConfig {
            duplication_rate: -0.1,
            ..off()
        },
        TextAugmentConfig {
            copies: MAX_TEXT_AUGMENT_COPIES + 1,
            ..off()
        },
        TextAugmentConfig {
            max_chars: 0,
            ..off()
        },
        TextAugmentConfig {
            max_chars: MAX_TEXT_AUGMENT_CHARS + 1,
            ..off()
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
        assert!(augment_text("hello world", &bad, &mut Rng::new(1)).is_err());
        assert!(augment_documents(&[], &bad).is_err());
    }
}
