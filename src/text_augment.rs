//! Text data augmentation for `train-text`: deterministic seeded word
//! dropout (deletion), adjacent word swap and word duplication over
//! plain-text lines and Q&A pairs ([`crate::formats::TextDocument`]).
//! This mirrors the image augmentation in [`crate::augment`] and the
//! audio augmentation in [`crate::audio_augment`]: same seed, same
//! output, on every platform, std-only.
//!
//! A "word" is a whitespace-delimited token. Tokens are only ever
//! dropped, duplicated or moved whole — never split — so multi-byte
//! scripts (Myanmar combining marks, emoji, …) always survive as
//! valid UTF-8 tokens exactly as written. The flip side: text that
//! does not separate words with spaces (much Myanmar prose, or
//! zero-width-space U+200B separated text, which Rust does not count
//! as whitespace) augments at phrase granularity, not word
//! granularity. Space-separated text gets the intended effect.
//!
//! Q&A semantics: by default only the **question** is augmented and
//! the answer is copied verbatim ([`QaAugmentTarget::Question`]).
//! The prompt is masked out of the training loss, so a noised
//! question teaches robustness to how users phrase things while the
//! supervised target — the facts — stays exact. Augmenting the
//! answer instead corrupts the very text the model is trained to
//! produce (dropped negations, swapped names), so it is opt-in via
//! [`QaAugmentTarget::Answer`] / [`QaAugmentTarget::Both`] and best
//! kept at very low rates. Either way the augmented copy is still a
//! `TextDocument::Qa`, so prompt masking keeps working unchanged.
//!
//! Apply augmentation to the training split only, never to
//! validation data (same rule as image/audio augmentation).
//!
//! Honest quality limits: these are surface perturbations, not
//! paraphrases. They regularise small datasets against memorising
//! exact phrasing; they do not create new facts or new sentence
//! structures, and at high rates they mostly teach the model that
//! word order and function words do not matter. Defaults are
//! deliberately conservative.

use crate::error::{shape_err, Result};
use crate::formats::TextDocument;
use crate::rng::Rng;

/// Hard cap on augmented copies per document, so a stray config
/// cannot multiply a dataset without bound.
pub const MAX_TEXT_AUGMENT_COPIES: usize = 16;

/// Hard ceiling for [`TextAugmentConfig::max_chars`]: one million
/// characters per document/field is far beyond a training record.
pub const MAX_TEXT_AUGMENT_CHARS: usize = 1_000_000;

/// Which side(s) of a Q&A pair augmentation may touch. See the
/// module docs for why the default is the question only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QaAugmentTarget {
    /// Augment the question, copy the answer verbatim. Fact-safe:
    /// the supervised target is never corrupted.
    #[default]
    Question,
    /// Augment the answer, copy the question verbatim. Corrupts the
    /// supervised target; use only at very low rates, if at all.
    Answer,
    /// Augment both sides independently.
    Both,
}

/// Augmentation settings. Rates are per-word probabilities in
/// `0.0..=1.0`; `0.0` disables that op, and all three at `0.0`
/// makes every copy identical to its original.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextAugmentConfig {
    /// Augmented copies produced per document, in addition to the
    /// original. `0` disables augmentation. Must be
    /// `<= MAX_TEXT_AUGMENT_COPIES`.
    pub copies: usize,
    /// Word dropout: probability that each word is deleted from a
    /// copy. (Dropout and deletion are the same op here — there is
    /// no mask token to substitute in LM training.) A copy never
    /// loses its last remaining word.
    pub dropout_rate: f32,
    /// Probability that each adjacent word pair is swapped.
    /// Non-overlapping: after a swap the next pair starts after the
    /// swapped words.
    pub swap_rate: f32,
    /// Probability that each word is duplicated in place
    /// (`"the the cat"`). Off by default: it mostly teaches
    /// stutter unless the deployment text really contains repeats.
    pub duplication_rate: f32,
    /// Which side(s) of a Q&A pair to augment.
    pub qa_target: QaAugmentTarget,
    /// Exempt tokens containing a digit (ASCII or Myanmar
    /// U+1040..=U+1049) from every op, so dates, amounts and counts
    /// are never dropped, duplicated or moved. On by default.
    pub protect_numeric_tokens: bool,
    /// Per-document (plain text) / per-field (Q&A) character cap.
    /// [`augment_text`] / [`augment_qa`] error above it; the batch
    /// helpers pass such documents through unaugmented instead of
    /// failing the whole run. Must be in
    /// `1..=MAX_TEXT_AUGMENT_CHARS`.
    pub max_chars: usize,
    /// Default seed for the augmentation RNG. The batch helpers
    /// derive a per-document seed from it, so the same config and
    /// document order always produce the same dataset. Single-copy
    /// helpers take an explicit `&mut Rng` instead.
    pub seed: u64,
}

impl Default for TextAugmentConfig {
    /// Conservative defaults for small text/Q&A datasets: one extra
    /// copy per document, 5% word dropout, 2% adjacent swaps, no
    /// duplication, question-only for Q&A, numeric tokens protected.
    fn default() -> Self {
        Self {
            copies: 1,
            dropout_rate: 0.05,
            swap_rate: 0.02,
            duplication_rate: 0.0,
            qa_target: QaAugmentTarget::Question,
            protect_numeric_tokens: true,
            max_chars: 100_000,
            seed: 42,
        }
    }
}

impl TextAugmentConfig {
    /// Reject out-of-range settings instead of silently producing a
    /// degenerate or unbounded dataset.
    pub fn validate(&self) -> Result<()> {
        if self.copies > MAX_TEXT_AUGMENT_COPIES {
            return shape_err(format!(
                "text augment copies {} out of range 0..={MAX_TEXT_AUGMENT_COPIES}",
                self.copies
            ));
        }
        for (name, rate) in [
            ("dropout_rate", self.dropout_rate),
            ("swap_rate", self.swap_rate),
            ("duplication_rate", self.duplication_rate),
        ] {
            if !rate.is_finite() || !(0.0..=1.0).contains(&rate) {
                return shape_err(format!("text augment {name} {rate} out of range 0.0..=1.0"));
            }
        }
        if self.max_chars == 0 || self.max_chars > MAX_TEXT_AUGMENT_CHARS {
            return shape_err(format!(
                "text augment max_chars {} out of range 1..={MAX_TEXT_AUGMENT_CHARS}",
                self.max_chars
            ));
        }
        Ok(())
    }

    /// True when every op is disabled: copies equal their originals.
    pub fn is_identity(&self) -> bool {
        self.dropout_rate == 0.0 && self.swap_rate == 0.0 && self.duplication_rate == 0.0
    }
}

/// A token is protected when it contains a digit and the config asks
/// for numeric protection. Myanmar digits are U+1040..=U+1049.
fn is_protected(token: &str, config: &TextAugmentConfig) -> bool {
    config.protect_numeric_tokens
        && token
            .chars()
            .any(|c| c.is_ascii_digit() || ('\u{1040}'..='\u{1049}').contains(&c))
}

/// One augmented copy of a single line's tokens. Ops run in order:
/// dropout, then duplication, then adjacent swaps. An RNG draw is
/// consumed for every word/pair whether or not it is protected, so
/// toggling protection does not reshuffle unrelated decisions.
fn augment_tokens(tokens: &[&str], config: &TextAugmentConfig, rng: &mut Rng) -> Vec<String> {
    // Dropout (deletion). Never delete the last remaining word: a
    // copy that became empty would train on a bare prompt/<eos>.
    let mut words: Vec<&str> = Vec::with_capacity(tokens.len());
    for token in tokens {
        let draw = rng.next_f32();
        if draw < config.dropout_rate && !is_protected(token, config) {
            continue;
        }
        words.push(token);
    }
    if words.is_empty() {
        if let Some(first) = tokens.first() {
            words.push(first);
        }
    }

    // Duplication, in place.
    let mut duplicated: Vec<String> = Vec::with_capacity(words.len());
    for word in &words {
        duplicated.push((*word).to_string());
        let draw = rng.next_f32();
        if draw < config.duplication_rate && !is_protected(word, config) {
            duplicated.push((*word).to_string());
        }
    }

    // Adjacent swaps, non-overlapping.
    let mut i = 0;
    while i + 1 < duplicated.len() {
        let draw = rng.next_f32();
        if draw < config.swap_rate
            && !is_protected(&duplicated[i], config)
            && !is_protected(&duplicated[i + 1], config)
        {
            duplicated.swap(i, i + 1);
            i += 2;
        } else {
            i += 1;
        }
    }
    duplicated
}

/// Augment one text (a line, or a whole document) once, drawing from
/// `rng`. Line structure is preserved: each line's words are
/// augmented independently and rejoined with single spaces, lines
/// rejoined with `\n`, blank lines kept. Intra-line whitespace runs
/// therefore normalise to single spaces whenever any op is enabled;
/// with all rates at `0.0` (or no words at all) the input is
/// returned verbatim.
///
/// Errors if the config is invalid or `text` exceeds
/// `config.max_chars` characters.
pub fn augment_text(text: &str, config: &TextAugmentConfig, rng: &mut Rng) -> Result<String> {
    config.validate()?;
    augment_text_unchecked(text, config, rng)
}

fn augment_text_unchecked(text: &str, config: &TextAugmentConfig, rng: &mut Rng) -> Result<String> {
    let chars = text.chars().count();
    if chars > config.max_chars {
        return shape_err(format!(
            "text augment input of {chars} chars exceeds max_chars {}",
            config.max_chars
        ));
    }
    if config.is_identity() || !text.chars().any(|c| !c.is_whitespace()) {
        return Ok(text.to_string());
    }
    let lines: Vec<String> = text
        .split('\n')
        .map(|line| {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            augment_tokens(&tokens, config, rng).join(" ")
        })
        .collect();
    Ok(lines.join("\n"))
}

/// Augment one Q&A pair once, drawing from `rng`. The side(s) named
/// by `config.qa_target` are augmented with [`augment_text`]; the
/// other side is returned verbatim, so with the default target the
/// answer — the supervised, fact-bearing text — is never touched
/// and the prompt-mask boundary is preserved.
pub fn augment_qa(
    question: &str,
    answer: &str,
    config: &TextAugmentConfig,
    rng: &mut Rng,
) -> Result<(String, String)> {
    config.validate()?;
    augment_qa_unchecked(question, answer, config, rng)
}

fn augment_qa_unchecked(
    question: &str,
    answer: &str,
    config: &TextAugmentConfig,
    rng: &mut Rng,
) -> Result<(String, String)> {
    let (augment_question, augment_answer) = match config.qa_target {
        QaAugmentTarget::Question => (true, false),
        QaAugmentTarget::Answer => (false, true),
        QaAugmentTarget::Both => (true, true),
    };
    let question = if augment_question {
        augment_text_unchecked(question, config, rng)?
    } else {
        question.to_string()
    };
    let answer = if augment_answer {
        augment_text_unchecked(answer, config, rng)?
    } else {
        answer.to_string()
    };
    Ok((question, answer))
}

/// True when a document can produce augmented copies under `config`:
/// it has words to perturb on the targeted side(s) and they fit
/// within `max_chars`. Batch helpers pass other documents through
/// with only their original, rather than failing the whole run or
/// padding the dataset with identical empty copies.
fn augmentable(document: &TextDocument, config: &TextAugmentConfig) -> bool {
    fn field_ok(text: &str, config: &TextAugmentConfig) -> bool {
        text.chars().count() <= config.max_chars && text.chars().any(|c| !c.is_whitespace())
    }
    match document {
        TextDocument::Text(text) => field_ok(text, config),
        TextDocument::Qa { question, answer } => match config.qa_target {
            QaAugmentTarget::Question => field_ok(question, config),
            QaAugmentTarget::Answer => field_ok(answer, config),
            QaAugmentTarget::Both => field_ok(question, config) && field_ok(answer, config),
        },
    }
}

/// The original document followed by `config.copies` augmented
/// copies, drawing from `rng`. Documents with nothing to augment
/// (whitespace-only, or over `config.max_chars` on a targeted side)
/// yield only the original — see [`augment_documents`].
pub fn augment_document(
    document: &TextDocument,
    config: &TextAugmentConfig,
    rng: &mut Rng,
) -> Result<Vec<TextDocument>> {
    config.validate()?;
    augment_document_unchecked(document, config, rng)
}

fn augment_document_unchecked(
    document: &TextDocument,
    config: &TextAugmentConfig,
    rng: &mut Rng,
) -> Result<Vec<TextDocument>> {
    let mut out = vec![document.clone()];
    if config.copies == 0 || !augmentable(document, config) {
        return Ok(out);
    }
    for _ in 0..config.copies {
        out.push(match document {
            TextDocument::Text(text) => {
                TextDocument::Text(augment_text_unchecked(text, config, rng)?)
            }
            TextDocument::Qa { question, answer } => {
                let (question, answer) = augment_qa_unchecked(question, answer, config, rng)?;
                TextDocument::Qa { question, answer }
            }
        });
    }
    Ok(out)
}

/// Per-document seed derived from the config seed and the document
/// index, so batch output is deterministic for a given document
/// order and appending documents does not change earlier copies.
fn document_rng(config: &TextAugmentConfig, index: usize) -> Rng {
    Rng::new(
        config
            .seed
            .wrapping_add((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    )
}

/// Expand a training set: each document followed by its augmented
/// copies, in input order. With `copies = n` the result is normally
/// `(1 + n)` times the input; whitespace-only or over-`max_chars`
/// documents contribute only their original, so check the output
/// length rather than assuming the multiplier. Copies of very short
/// documents may coincidentally equal the original (no op fired) —
/// they are kept, so counts stay predictable.
pub fn augment_documents(
    documents: &[TextDocument],
    config: &TextAugmentConfig,
) -> Result<Vec<TextDocument>> {
    config.validate()?;
    let mut out = Vec::with_capacity(documents.len() * (1 + config.copies));
    for (index, document) in documents.iter().enumerate() {
        let mut rng = document_rng(config, index);
        out.extend(augment_document_unchecked(document, config, &mut rng)?);
    }
    Ok(out)
}

/// Expand plain-text lines the same way as [`augment_documents`]:
/// each line followed by its augmented copies. Blank and
/// over-`max_chars` lines contribute only themselves, so line-based
/// corpora keep their blank-line structure.
pub fn augment_lines(lines: &[String], config: &TextAugmentConfig) -> Result<Vec<String>> {
    config.validate()?;
    let mut out = Vec::with_capacity(lines.len() * (1 + config.copies));
    for (index, line) in lines.iter().enumerate() {
        out.push(line.clone());
        if config.copies == 0
            || line.chars().count() > config.max_chars
            || !line.chars().any(|c| !c.is_whitespace())
        {
            continue;
        }
        let mut rng = document_rng(config, index);
        for _ in 0..config.copies {
            out.push(augment_text_unchecked(line, config, &mut rng)?);
        }
    }
    Ok(out)
}
