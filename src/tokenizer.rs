//! Byte-level BPE tokenizer, trained from scratch on the user's own text.
//!
//! Vocabulary layout:
//! - ids `0..=255`: the 256 raw bytes. Any UTF-8 text (English, Myanmar,
//!   emoji, ...) encodes losslessly, with no unknown-token problem.
//! - id `256`: `<eos>` special token (end of a text / Q&A answer). It is
//!   never produced by encoding plain text; training data appends it
//!   explicitly and generation stops on it.
//! - ids `257..`: BPE merges learned by [`Tokenizer::train`], in order.
//!   Merge `i` creates token `257 + i` from a pair of earlier tokens.
//!
//! Training is the classic BPE loop: start from the corpus as bytes,
//! repeatedly merge the most frequent adjacent pair. Ties break toward
//! the lexicographically smallest pair, so training is deterministic.
//! Encoding applies merges in learned rank order (lowest rank first).
//!
//! Like GPT-2, text is pre-tokenized into word chunks (leading whitespace
//! + following non-whitespace, capped at 32 bytes) and merges never cross
//! a chunk boundary — otherwise repeated text would merge into giant
//! whole-sentence tokens instead of reusable word pieces.
//!
//! The tokenizer is fully described by its merge list, which is stored
//! inside the text model file — a saved model always carries its own
//! tokenizer.

use std::collections::HashMap;

use crate::error::{shape_err, Error, Result};

/// Id of the `<eos>` special token.
pub const EOS_ID: usize = 256;
/// First id created by a BPE merge.
pub const FIRST_MERGE_ID: usize = 257;
/// Vocabulary size with no merges at all (256 bytes + `<eos>`).
pub const BASE_VOCAB: usize = FIRST_MERGE_ID;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tokenizer {
    /// Learned merges in rank order: `merges[i]` creates token
    /// `FIRST_MERGE_ID + i` from the pair.
    merges: Vec<(usize, usize)>,
    /// Byte expansion of every token id (empty for `<eos>`).
    token_bytes: Vec<Vec<u8>>,
}

impl Tokenizer {
    /// A tokenizer with no merges (pure bytes + `<eos>`).
    pub fn byte_level() -> Self {
        Self::from_merges(Vec::new()).expect("empty merges are valid")
    }

    /// Build from a merge list (e.g. loaded from a model file). Validates
    /// that every merge only references earlier token ids.
    pub fn from_merges(merges: Vec<(usize, usize)>) -> Result<Self> {
        // Merge lists come from model files. A chain of
        // (prev, prev) merges doubles the token byte length each
        // step, so without caps a few dozen merges demand
        // terabytes. Trained merges never cross the 32-byte
        // pre-tokenize chunk cap, so these limits are generous.
        const MAX_MERGES: usize = 1_000_000;
        const MAX_TOKEN_BYTES: usize = 8192;
        const MAX_TOTAL_TOKEN_BYTES: usize = 64 * 1024 * 1024;
        if merges.len() > MAX_MERGES {
            return Err(Error::Checkpoint(format!(
                "tokenizer has {} merges (limit {MAX_MERGES})",
                merges.len()
            )));
        }
        let mut token_bytes: Vec<Vec<u8>> = (0..256).map(|b| vec![b as u8]).collect();
        token_bytes.push(Vec::new()); // <eos>
        let mut total_bytes = 256usize;
        for (i, &(a, b)) in merges.iter().enumerate() {
            let new_id = FIRST_MERGE_ID + i;
            if a >= new_id || b >= new_id {
                return Err(Error::Checkpoint(format!(
                    "tokenizer merge {i} references token ({a}, {b}) \
                     which is not defined before id {new_id}"
                )));
            }
            let len = token_bytes[a].len() + token_bytes[b].len();
            total_bytes += len;
            if len > MAX_TOKEN_BYTES || total_bytes > MAX_TOTAL_TOKEN_BYTES {
                return Err(Error::Checkpoint(format!(
                    "tokenizer merge {i} expands to {len} bytes (limit {MAX_TOKEN_BYTES} per token)"
                )));
            }
            let mut bytes = token_bytes[a].clone();
            bytes.extend_from_slice(&token_bytes[b]);
            token_bytes.push(bytes);
        }
        Ok(Self {
            merges,
            token_bytes,
        })
    }

    /// Train byte-level BPE on `corpus` up to `vocab_size` tokens
    /// (including the 256 bytes + `<eos>`). Stops early when no adjacent
    /// pair occurs at least twice. Deterministic.
    ///
    /// Cost is roughly `merges * corpus_tokens`; fine for the small
    /// corpora a tiny CPU model trains on.
    pub fn train(corpus: &str, vocab_size: usize) -> Result<Self> {
        if vocab_size < BASE_VOCAB {
            return shape_err(format!(
                "vocab_size must be at least {BASE_VOCAB} (256 bytes + <eos>), got {vocab_size}"
            ));
        }
        let mut chunks: Vec<Vec<usize>> = pre_tokenize(corpus)
            .iter()
            .map(|chunk| chunk.bytes().map(|b| b as usize).collect())
            .collect();
        let mut merges: Vec<(usize, usize)> = Vec::new();
        while BASE_VOCAB + merges.len() < vocab_size {
            // Count adjacent pairs within chunks (never across boundaries).
            let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
            for chunk in &chunks {
                for pair in chunk.windows(2) {
                    *counts.entry((pair[0], pair[1])).or_insert(0) += 1;
                }
            }
            // Most frequent pair; tie-break smallest pair for determinism.
            let best = counts.into_iter().filter(|(_, count)| *count >= 2).max_by(
                |(pair_a, count_a), (pair_b, count_b)| {
                    count_a.cmp(count_b).then_with(|| pair_b.cmp(pair_a))
                },
            );
            let Some((pair, _)) = best else { break };
            let new_id = FIRST_MERGE_ID + merges.len();
            merges.push(pair);
            // Apply the merge in every chunk (left to right, non-overlapping).
            for chunk in &mut chunks {
                *chunk = apply_merge(chunk, pair, new_id);
            }
        }
        Self::from_merges(merges)
    }

    pub fn vocab_size(&self) -> usize {
        BASE_VOCAB + self.merges.len()
    }

    pub fn merges(&self) -> &[(usize, usize)] {
        &self.merges
    }

    /// Encode text to token ids (never emits `<eos>`).
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let rank: HashMap<(usize, usize), usize> = self
            .merges
            .iter()
            .enumerate()
            .map(|(i, &pair)| (pair, i))
            .collect();
        let mut out = Vec::new();
        for chunk in pre_tokenize(text) {
            let mut tokens: Vec<usize> = chunk.bytes().map(|b| b as usize).collect();
            while tokens.len() >= 2 {
                // Find the lowest-rank merge present in this chunk.
                let mut best: Option<(usize, (usize, usize))> = None;
                for pair in tokens.windows(2) {
                    if let Some(&r) = rank.get(&(pair[0], pair[1])) {
                        if best.map_or(true, |(best_rank, _)| r < best_rank) {
                            best = Some((r, (pair[0], pair[1])));
                        }
                    }
                }
                let Some((r, pair)) = best else { break };
                tokens = apply_merge(&tokens, pair, FIRST_MERGE_ID + r);
            }
            out.extend(tokens);
        }
        out
    }

    /// Decode token ids back to raw bytes. `<eos>` contributes nothing;
    /// unknown ids are an error.
    pub fn decode_bytes(&self, tokens: &[usize]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for &token in tokens {
            match self.token_bytes.get(token) {
                Some(bytes) => out.extend_from_slice(bytes),
                None => {
                    return Err(Error::InvalidLabel {
                        label: token,
                        num_classes: self.vocab_size(),
                    })
                }
            }
        }
        Ok(out)
    }

    /// Decode token ids to text. Generated tokens can split a multi-byte
    /// UTF-8 character, so invalid sequences become U+FFFD rather than
    /// failing; encoding then decoding real text is always exact.
    pub fn decode(&self, tokens: &[usize]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(tokens)?).into_owned())
    }
}

/// Split text into word chunks: leading whitespace + following
/// non-whitespace run, capped at 32 bytes (split on char boundaries).
/// Merges never cross chunk boundaries.
fn pre_tokenize(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut i = 0;
    while i < text.len() {
        // Consume leading whitespace, then the non-whitespace run.
        let chunk_start = i;
        while i < text.len() {
            let ch = text[i..].chars().next().unwrap();
            if !ch.is_whitespace() {
                break;
            }
            i += ch.len_utf8();
        }
        while i < text.len() {
            let ch = text[i..].chars().next().unwrap();
            if ch.is_whitespace() {
                break;
            }
            i += ch.len_utf8();
        }
        // Emit in <=32-byte pieces on char boundaries.
        let mut piece_start = chunk_start;
        while i - piece_start > 32 {
            let mut cut = piece_start + 32;
            while !text.is_char_boundary(cut) {
                cut -= 1;
            }
            chunks.push(&text[piece_start..cut]);
            piece_start = cut;
        }
        if i > piece_start {
            chunks.push(&text[piece_start..i]);
        }
    }
    chunks
}

/// Replace every non-overlapping occurrence of `pair` with `new_id`.
fn apply_merge(tokens: &[usize], pair: (usize, usize), new_id: usize) -> Vec<usize> {
    let mut merged = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        if i + 1 < tokens.len() && tokens[i] == pair.0 && tokens[i + 1] == pair.1 {
            merged.push(new_id);
            i += 2;
        } else {
            merged.push(tokens[i]);
            i += 1;
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_level_round_trip_myanmar_and_english() {
        let tok = Tokenizer::byte_level();
        let text = "မင်္ဂလာပါ! Hello, Mm AI Train Engine. ၁၂၃";
        let ids = tok.encode(text);
        assert_eq!(tok.decode(&ids).unwrap(), text);
        assert!(!ids.contains(&EOS_ID));
    }

    #[test]
    fn bpe_training_merges_frequent_pairs_and_round_trips() {
        let corpus = "the cat sat on the mat. the cat ate the fish. ".repeat(20);
        let tok = Tokenizer::train(&corpus, 320).unwrap();
        assert!(tok.vocab_size() > BASE_VOCAB);
        assert!(tok.vocab_size() <= 320);
        let ids = tok.encode(&corpus);
        // Merges must actually compress.
        assert!(
            ids.len() < corpus.len() / 2,
            "{} vs {}",
            ids.len(),
            corpus.len()
        );
        assert_eq!(tok.decode(&ids).unwrap(), corpus);
        // Unseen text still encodes losslessly via bytes.
        let other = "မြန်မာ text with unseen words xyzzy";
        assert_eq!(tok.decode(&tok.encode(other)).unwrap(), other);
    }

    #[test]
    fn bpe_training_is_deterministic() {
        let corpus = "abcabcabc နေကောင်းလား နေကောင်းလား ".repeat(10);
        let a = Tokenizer::train(&corpus, 300).unwrap();
        let b = Tokenizer::train(&corpus, 300).unwrap();
        assert_eq!(a.merges(), b.merges());
    }

    #[test]
    fn merges_round_trip_through_from_merges() {
        let corpus = "hello hello hello world world ".repeat(10);
        let tok = Tokenizer::train(&corpus, 290).unwrap();
        let restored = Tokenizer::from_merges(tok.merges().to_vec()).unwrap();
        assert_eq!(tok, restored);
        assert_eq!(restored.encode("hello world"), tok.encode("hello world"));
    }

    #[test]
    fn invalid_merges_and_vocab_are_errors() {
        assert!(Tokenizer::train("abc", 100).is_err());
        assert!(Tokenizer::from_merges(vec![(999, 0)]).is_err());
        let tok = Tokenizer::byte_level();
        assert!(tok.decode(&[9999]).is_err());
    }
}
