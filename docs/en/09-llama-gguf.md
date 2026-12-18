# llama.cpp GGUF compatibility: spike verdict and roadmap

[Docs index](../README.md) · [မြန်မာ](../my/09-llama-gguf.md) ·
[Model formats](05-model-formats.md)

## Verdict (read this first)

**A model trained by this engine cannot be converted losslessly into a
llama.cpp `llama`-architecture GGUF today, and we do not ship an export
that pretends otherwise.**

Our `.gguf` files are real GGUF v3 containers (header, typed metadata,
tensor infos, 32-byte alignment, F32/Q8_0/Q4_0 tensor data — the same
container llama.cpp reads), but the architecture inside is our own
`mmte-gpt`. llama.cpp refuses it with an unknown-architecture error,
which is the honest outcome. The tempting shortcut — rename the tensors
to llama names and set `general.architecture = "llama"` — would produce
a file that can *load* in llama.cpp while computing a **different
function** from the one that was trained. Several tensor shapes
coincide between the two architectures, which is exactly what makes
that shortcut dangerous: nothing would crash, the output would just be
garbage. We will not ship that.

What this spike did ship:

- `gguf::llama_compat_report(&model)` — a measured, per-model report of
  what would copy exactly and what blocks conversion (with real values
  from your model: position table shape, largest trained biases, merge
  count).
- `gguf::check_llama_exportable(&model)` — a guard a future
  `export --llama` CLI flag can call so it fails with those reasons
  instead of writing a misleading file.
- `MetaValue::ArrayI32` — the GGUF signed-32-bit array type llama.cpp
  expects for `tokenizer.ggml.token_type` (writing that key as a
  `uint32` array is not equivalent). Byte layout is test-proven against
  the GGUF spec in `tests/gguf_llama.rs`.
- This document: the exact mapping, why each piece does or does not
  convert, and the roadmap to genuine compatibility.

llama.cpp was **not installed** in the development environment for this
spike, so nothing here is claimed as verified against a real llama.cpp
binary. The requirements below are the documented GGUF/llama.cpp
conventions; re-verify them against a pinned llama.cpp version when
the roadmap is implemented (architecture requirements do evolve).

## What a `llama`-architecture GGUF requires

### Metadata

| Key | Type | Meaning |
|---|---|---|
| `general.architecture` | string | `"llama"` — selects llama.cpp's llama graph |
| `general.name` | string | display name |
| `general.file_type` | u32 | tensor storage type summary (0 = all F32, 2 = Q4_0, 7 = Q8_0, …) |
| `llama.context_length` | u32 | max sequence length |
| `llama.embedding_length` | u32 | model width `d` |
| `llama.block_count` | u32 | number of layers |
| `llama.feed_forward_length` | u32 | SwiGLU hidden width |
| `llama.attention.head_count` | u32 | query heads |
| `llama.attention.head_count_kv` | u32 | key/value heads (≤ query heads; GQA) |
| `llama.attention.layer_norm_rms_epsilon` | f32 | RMSNorm epsilon |
| `llama.rope.freq_base` | f32 | RoPE theta (10000 for Llama 1/2, 500000 for Llama 3) |
| `llama.rope.dimension_count` | u32 | rotated dims per head (usually head_dim) |
| `tokenizer.ggml.model` | string | `"llama"` (SentencePiece) or `"gpt2"` (BPE) |
| `tokenizer.ggml.pre` | string | for BPE: which built-in pre-tokenizer regex (`"gpt-2"`, `"llama-bpe"`, …) |
| `tokenizer.ggml.tokens` | string array | token string per id |
| `tokenizer.ggml.token_type` | **i32 array** | per id: 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte |
| `tokenizer.ggml.merges` | string array | BPE merges `"A B"` in rank order (BPE only) |
| `tokenizer.ggml.scores` | f32 array | unigram scores (SentencePiece only) |
| `tokenizer.ggml.bos_token_id` / `eos_token_id` | u32 | special token ids |
| `tokenizer.ggml.add_bos_token` / `add_eos_token` | bool | whether the runner inserts them |

Optional: `llama.vocab_size`, `llama.attention.key_length` /
`value_length` (head_dim overrides), `llama.rope.scaling.*`,
`tokenizer.chat_template` (absent = base model, no chat format).

### Tensors (per layer `N`, width `d`, FFN width `f`)

| Tensor | ggml dims `ne` | Notes |
|---|---|---|
| `token_embd.weight` | `[d, vocab]` | token embedding |
| `blk.N.attn_norm.weight` | `[d]` | RMSNorm weight, **no bias** |
| `blk.N.attn_q.weight` | `[d, heads·head_dim]` | no bias |
| `blk.N.attn_k.weight` | `[d, kv_heads·head_dim]` | no bias |
| `blk.N.attn_v.weight` | `[d, kv_heads·head_dim]` | no bias |
| `blk.N.attn_output.weight` | `[heads·head_dim, d]` | no bias |
| `blk.N.ffn_norm.weight` | `[d]` | RMSNorm weight, no bias |
| `blk.N.ffn_gate.weight` | `[d, f]` | SwiGLU gate |
| `blk.N.ffn_up.weight` | `[d, f]` | SwiGLU up |
| `blk.N.ffn_down.weight` | `[f, d]` | SwiGLU down |
| `output_norm.weight` | `[d]` | final RMSNorm, no bias |
| `output.weight` | `[d, vocab]` | LM head; **optional** — if absent, llama.cpp reuses `token_embd.weight` (tied embeddings) |

There is no position-embedding tensor and there are no bias tensors
anywhere in this architecture.

### The function llama.cpp computes

```text
x = token_embd[tokens]                            (no position added)
per block:
    h = rms_norm(x)                               (no mean subtraction)
    q,k,v = h@Wq, h@Wk, h@Wv                     (no biases)
    q,k = rope(q), rope(k)                        (rotate pairs per head)
    x = x + attention(q,k,v) @ Wo                 (GQA: kv heads repeat)
    h = rms_norm(x)
    x = x + (silu(h@Wgate) * (h@Wup)) @ Wdown    (SwiGLU)
logits = rms_norm(x) @ output.weight              (no head bias)
```

RoPE detail that bites converters: llama.cpp's `llama` graph uses the
ggml "NORM" rope convention (adjacent dimension pairs rotate), while
Hugging Face Llama uses rotate-half pairing — HF converters therefore
*permute* Q/K weight rows. A model trained natively with adjacent-pair
RoPE needs no permutation; one trained rotate-half does. Decide this
before training, not at export time.

## What our GPT computes

```text
x = tok_emb[tokens] + pos_emb[0..T]               (learned positions)
per block:
    x = x + attention(layer_norm(x))              (mean + weight + bias)
    x = x + gelu(layer_norm(x) @ fc + b) @ proj + b   (2-matrix GELU MLP)
logits = layer_norm(x) @ head.weight + head.bias  (untied head + bias)
```

Pre-LN placement matches llama (norm inside the residual branch) —
that part is genuinely the same. Almost everything else differs:
learned absolute positions, LayerNorm with mean subtraction and bias
(eps 1e-5), multi-head attention **with biases** on q/k/v/proj
(`n_head` query heads = `n_head` kv heads, i.e. plain MHA), a
two-matrix GELU (tanh approximation) MLP with hidden width `4d` and
biases, and an untied output head with bias. The tokenizer is
byte-level BPE trained on your text: ids 0–255 are raw bytes, 256 is
`<eos>`, 257+ are merges; text is pre-tokenized into
leading-whitespace + non-whitespace chunks capped at 32 bytes, and
merges never cross a chunk boundary. There is no BOS token; generation
stops on `<eos>`.

One layout fact works in our favour: our `[in, out]` row-major weight
storage is byte-identical to ggml's `ne = [out, in]` layout, so linear
weights and embeddings copy into ggml tensors with **no transpose**.
Our Q8_0/Q4_0 block formats are already ggml's. The container was
never the problem; the architecture is.

## Mapping: what converts, what does not

| Component | Ours | llama | Verdict |
|---|---|---|---|
| Token embedding | `tok_emb [vocab, d]` | `token_embd.weight` | **Exact copy** |
| Attention weights | `blockN.attn.q/k/v/proj.weight` | `blk.N.attn_q/k/v/output.weight` | **Exact copy** (MHA = GQA with kv = query heads) |
| Output head weight | `head.weight [d, vocab]` | `output.weight` | **Exact copy** (untied is supported) |
| Config dims | context / d_model / n_layer / n_head | `llama.context_length` / `embedding_length` / `block_count` / `attention.head_count` + `head_count_kv` | **Exact** |
| Quantization | Q8_0 / Q4_0 blocks | same ggml types | **Exact** |
| Positions | learned `pos_emb [context, d]` | RoPE on Q/K, no tensor | **No equivalent** — dropping `pos_emb` changes every hidden state; no RoPE theta reproduces an arbitrary learned table |
| Normalization | LayerNorm (mean, weight+bias) | RMSNorm (no mean, weight only) | **Different function** — weight shape matches, copying it into `attn_norm` etc. silently changes the math; the bias has nowhere to go |
| FFN | 2 matrices, GELU, width `4d` | 3 matrices, SwiGLU `silu(gate)·up` | **No exact mapping** — no gate/up/down weights compute `GELU(fc(x))` exactly, and the third matrix has no source. (GELU ≈ `x·σ(1.702x)` looks SwiGLU-like, but SwiGLU needs a second *input-dependent* factor, not a constant.) |
| Biases | on q/k/v/proj, fc/proj, head, norms | none exist | **No slot** — dropping trained biases changes the function. Even a model whose biases happened to be all zero would still be blocked by positions/norm/FFN |
| Tokenizer | byte-BPE merges over byte ids, own chunking, `<eos>`=256, no BOS | SPM unigram scores, or BPE with a built-in pre-tokenizer regex | **Not equivalent** — see below |
| `llama.rope.*`, `llama.attention.layer_norm_rms_epsilon`, `llama.feed_forward_length` | no source values exist | required | Writing invented values would be claiming a different architecture |

### Tokenizer, in detail

Architecture and tokenizer are independent in GGUF (Llama 3 is
`llama` architecture with a `"gpt2"` BPE tokenizer), so byte-BPE is not
disqualified by itself. Three concrete problems remain:

1. **Pre-tokenizer.** llama.cpp BPE encoding first splits text with one
   of its built-in regexes (`gpt-2`, `llama-bpe`, `qwen2`, … — a fixed
   list, no custom pattern). Our chunking (leading whitespace +
   non-whitespace run, 32-byte cap) matches none of them: e.g.
   `hello,world` is one chunk for us but three pieces under the GPT-2
   regex, and `don't` splits differently. Where chunking differs, the
   same text encodes to different token ids than training used — the
   weights would be correct, the inputs wrong.
2. **Token strings.** Merged tokens are raw byte strings and can be
   invalid UTF-8 fragments (half of a Myanmar character). GGUF strings
   are byte strings, but our writer stores Rust `String`s. The GPT-2
   byte-to-unicode alphabet exists precisely to solve this and would
   have to be applied to every token and merge string.
3. **Specials.** We have `<eos>` and no BOS. Export would need
   `bos_token_id`/`eos_token_id`, `token_type` marking `<eos>` as
   control (3), and `add_bos_token = false` / `add_eos_token = false`
   to match how this engine encodes prompts and stops generation.

SentencePiece (`"llama"` tokenizer) is a worse fit: it encodes by
unigram score, and BPE merge ranks are not unigram scores.

### What about llama.cpp's `gpt2` architecture?

It is much closer — learned `position_embd.weight`, LayerNorm with
bias, GELU FFN, biases — and is the only existing llama.cpp
architecture our weights could plausibly map onto (fused
`attn_qkv.weight`, `ffn_up`/`ffn_down`, …). We still do not ship it:
the tensor/metadata details would be from memory with no llama.cpp
binary here to verify against, untied-head-with-bias support in that
graph is uncertain, the tokenizer pre-tokenizer mismatch above remains
in full, and `gpt2` support in llama.cpp is legacy. It stays a roadmap
option (below), not a claim.

## Roadmap to genuine compatibility

### Option A — train a llama-shaped model natively (recommended)

Add a second text architecture that *is* llama-shaped from the first
training step, then export is a pure rename/copy. Engine work:

1. **Model**: RMSNorm (weight only), RoPE (adjacent-pair convention,
   applied to Q/K per head, configurable theta), SwiGLU FFN with
   configurable hidden width, no biases anywhere, optional GQA
   (`n_kv_head ≤ n_head`), tied or untied output head. Either a new
   `llama.rs` model beside `gpt.rs` or a variant flag — a separate
   struct is cleaner, the parameter sets genuinely differ.
2. **Tape ops**: `rms_norm` and `silu` as dedicated ops (silu can be
   composed from existing `sigmoid`+`mul`; RMSNorm and RoPE rotation
   are composable from slice/concat/mul with constant cos/sin, but
   dedicated ops are faster and easier to gradcheck). Every new op
   needs a gradient check like the existing ones.
3. **Config**: `ffn_dim`, `n_kv_head`, `rope_theta`, `rms_eps` beside
   the existing fields; checkpoint/GGUF metadata to match.
4. **Tokenizer decision** (pick before training): adopt a
   pre-tokenizer that llama.cpp already has (GPT-2 regex is the
   natural one for byte-BPE) so exported BPE encodes identically, or
   accept that llama.cpp tokenizes some inputs differently from
   training. Export then writes GPT-2 byte-unicode token/merge
   strings, `token_type` as i32 (groundwork done), bos/eos ids and
   `add_bos_token=false`.
5. **Exporter**: rename/copy tensors per the table above, write the
   `llama.*` + `tokenizer.ggml.*` metadata, reuse Q8_0/Q4_0.
6. **Verification** (the step that makes it a claim, see below):
   greedy continuation in llama.cpp must match this engine token for
   token on the same prompt.

Existing `mmte-gpt` models stay as they are; a llama-shaped model is
trained fresh (or distilled from a GPT model — that is training, not
conversion, and should be labelled as such).

### Option B — converter for existing GPT models

There is no lossless version of this; the mapping table is the proof.
Any "converter" would silently drop positions/biases and reinterpret
norms/FFN. The honest forms of B are distillation/retraining into
Option A's shape. Do not build a relabeller.

### Option C — experimental `gpt2`-architecture export

Only with a real llama.cpp binary in the loop: implement, run, compare
greedy output token-for-token, and label experimental until that
passes — including deciding what to do about the tokenizer chunking
difference (document it, or change our pre-tokenizer to the GPT-2
regex and retrain). Lower value than A: legacy architecture, still not
`llama`.

## How to verify (once Option A or C exists)

```sh
# 1. This engine, greedy:
mm-ai-train generate --model my-model.bin --prompt "The cat" --temperature 0

# 2. llama.cpp, greedy, same prompt (build llama.cpp, then):
llama-cli -m my-model-llama.gguf -p "The cat" --temp 0 -n 64 --no-warmup

# The generated continuations must match token for token (small float
# differences are fine; different tokens are not). Also inspect the
# file structure:
llama-gguf my-model-llama.gguf r        # or gguf-py: gguf_dump.py
```

And today, for contrast: `llama-cli -m my-model.gguf` on a current
export fails with an unknown `mmte-gpt` architecture — expected, and
preferable to a file that loads and answers nonsense.

## Honest limits of this spike

- llama.cpp is not installed here; no file was run through it. Metadata
  keys, tensor names and token-type values above are the documented
  conventions, to be re-verified against a pinned llama.cpp release
  during implementation.
- The compat report measures blockers; it does not approximate,
  distill, or partially convert anything.
- Nothing in this spike changes existing `.gguf` files: `mmte-gpt`
  exports are byte-for-byte what they were, plus the new `ArrayI32`
  metadata type is available for future writers.
