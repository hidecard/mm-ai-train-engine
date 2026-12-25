# llama.cpp GGUF: llama-architecture training mode and conversion limits

[Docs index](../README.md) · [မြန်မာ](../my/09-llama-gguf.md) ·
[Model formats](05-model-formats.md)

## New: train a llama-architecture model (`--arch llama`)

`train-text` can now train a second text architecture that is
llama-shaped from the first training step — RMSNorm (weight only, no
bias), RoPE position rotation on Q/K, SwiGLU feed-forward, no biases
anywhere, optional grouped-query attention — and save it directly as a
`general.architecture = "llama"` GGUF, the format llama.cpp runs. This
is the "Option A" roadmap from the spike below, implemented as a
separate architecture; the default `--arch mmte` tiny GPT is unchanged.

```sh
# Train (llama models are GGUF-native: --out must end in .gguf)
mm-ai-train train-text --arch llama --data examples/qa.jsonl \
    --epochs 60 --out qa-llama.gguf

# Use it with this engine, exactly like an mmte text model
mm-ai-train generate --model qa-llama.gguf --prompt "Question: Hello? Answer:" --temperature 0
mm-ai-train chat --model qa-llama.gguf
mm-ai-train inspect --model qa-llama.gguf
mm-ai-train serve --model qa-llama.gguf --port 8080

# Optional: a smaller quantized file for llama.cpp
mm-ai-train export --model qa-llama.gguf --out qa-llama-q8.gguf --quantize q8_0

# Run it in llama.cpp (build llama.cpp first; binary name may be
# llama-cli or ./build/bin/llama-cli depending on your build)
llama-cli -m qa-llama.gguf -p "Question: Hello? Answer:" --temp 0 -n 64 --no-warmup
```

Llama-only options (using them without `--arch llama` is an error, so
nothing is silently ignored): `--ffn-dim` (SwiGLU hidden width; default
is `8 × d-model / 3` rounded up to a multiple of 8), `--kv-heads`
(key/value heads for grouped-query attention; default equals
`--heads`), `--rope-theta` (default `10000`), `--rms-eps` (default
`0.00001`). All shared options (`--data`, `--epochs`, `--layers`,
`--heads`, `--d-model`, `--context`, `--vocab`, `--lr`, `--seed`,
`--mask-prompt`, schedules, `--config`) work the same for both
architectures, and `arch = llama` can be set in a `[train-text]`
config-file section. The Flutter app's Train → Text Q&A page has the
same choice as an MMTE GPT / Llama GGUF toggle (MMTE is the default).

Model-file rules for the llama architecture:

- The checkpoint **is** the `.gguf` file. There is no `.bin`/`.json`
  twin: `train-text --arch llama --out model.bin` and
  `export --model qa-llama.gguf --out model.bin` are clear errors.
  `export` between `.gguf` files (including `--quantize q8_0|q4_0`)
  works, and `--format gguf-llama` succeeds for a llama model.
- This engine loads its own tiny llama GGUFs in
  `generate`/`chat`/`serve`/`inspect`/`export`, the Telegram bot and
  the app. It does **not** load other people's llama GGUFs (a real
  Llama download, for example): those use a different tokenizer and
  far larger dimensions, and loading one here is a clear error
  pointing you at llama.cpp instead.
- A llama model is trained fresh. An existing `mmte-gpt` model still
  cannot be converted into one (see the verdict below); retraining the
  same data with `--arch llama` is the way across.

### Tokenizer mapping

Training uses the same byte-level BPE as the mmte architecture (ids
0–255 are raw bytes, 256 is `<eos>`, 257+ are learned merges; there is
no BOS token and generation stops on `<eos>`). In the GGUF it is
written as a GPT-2-style BPE tokenizer, which is what llama.cpp
expects beside the `llama` architecture:

| GGUF key | Value |
|---|---|
| `tokenizer.ggml.model` | `"gpt2"` |
| `tokenizer.ggml.pre` | `"gpt-2"` |
| `tokenizer.ggml.tokens` | one string per id, in the GPT-2 byte-to-unicode alphabet (so merge fragments that are not valid UTF-8, e.g. half a Myanmar character, survive) |
| `tokenizer.ggml.merges` | `"A B"` merge pairs in rank order, same alphabet |
| `tokenizer.ggml.token_type` | i32 array: `1` normal, `3` control for `<eos>` |
| `tokenizer.ggml.eos_token_id` / `unknown_token_id` | `256` (byte BPE has no unknown token) |
| `tokenizer.ggml.bos_token_id` | `256` (no BOS exists; the key points at `<eos>`) |
| `tokenizer.ggml.add_bos_token` / `add_eos_token` | `false` / `false`, matching how this engine encodes prompts |

One honest mismatch remains: training pre-tokenizes text into
leading-whitespace + non-whitespace chunks (capped at 32 bytes), while
llama.cpp's `"gpt-2"` pre-tokenizer splits punctuation and contractions
by its own regex (for example `hello,world` is one chunk in training
but three pieces under the GPT-2 regex). For plain words and spaces
the two agree, but for some inputs llama.cpp may feed the model
different token ids than training used. Treat punctuation-heavy
prompts in llama.cpp as approximate: CI verification (below) runs
plain prompts, it does not prove token-for-token identity on
punctuation-heavy input.

### Status: verified in CI against real llama.cpp

Since v1.4 this is a tested claim, not a design goal: the
`llama-cpp-verify` CI job builds llama.cpp (master, CPU) from source,
trains a tiny `--arch llama` model with this engine, and runs the
resulting GGUF in the real `llama-cli`. It first passed on the v1.3
tree (CI run #102, job 3m57s) and the job is now a required gate
(no `continue-on-error`). This engine also round-trips its own llama
files (train → generate/chat/serve/inspect/export, quantized export,
tied embeddings omitting `output.weight`).

Honest caveats that remain:

- Models are **tiny** (CPU, ~hundreds of thousands of parameters) —
  llama.cpp running the file does not make it an LLM.
- **Tokenizer chunking** differs from llama.cpp's GPT-2 pre-tokenizer
  regex (above): plain words/spaces agree, punctuation-heavy prompts
  may tokenize differently in llama.cpp than in training.
- Importing **foreign** llama GGUFs is refused by design (tiny caps +
  our gpt2 byte-unicode tokenizer); this mode is for models trained
  here, not for running downloaded LLMs.

Everything below this section is the original spike record: why the
default `mmte-gpt` architecture cannot be converted, the exact
metadata/tensor requirements the llama mode was built against, and the
verification procedure (now automated in CI).

## Verdict for `mmte-gpt` models (read this first)

**A model trained with the default `--arch mmte` cannot be converted
losslessly into a llama.cpp `llama`-architecture GGUF, and we do not
ship an export that pretends otherwise.** Train with `--arch llama`
instead (above).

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

One layout fact to get right: ggml stores a linear weight as
`ne = [in, out]` with the `in` index contiguous, while our engine
storage is `[in, out]` row-major with `out` contiguous — so linear
weights must be **transposed** on export (and transposed back on
import); the embedding table and 1-D norm weights copy verbatim.
The `gguf_llama` exporter does exactly this. Our Q8_0/Q4_0 block
formats are already ggml's. The container was never the problem;
the architecture is.

## Mapping: what converts, what does not

| Component | Ours | llama | Verdict |
|---|---|---|---|
| Token embedding | `tok_emb [vocab, d]` | `token_embd.weight` | **Exact copy** |
| Attention weights | `blockN.attn.q/k/v/proj.weight` | `blk.N.attn_q/k/v/output.weight` | **Exact after transpose** (MHA = GQA with kv = query heads) |
| Output head weight | `head.weight [d, vocab]` | `output.weight` | **Exact after transpose** (untied is supported) |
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

### Option A — train a llama-shaped model natively (implemented: `--arch llama`)

This is the mode documented at the top of this page. The original
roadmap text is kept below as the design record; item 6 (verification
against a real llama.cpp binary) is now done in CI (`llama-cpp-verify`). Add a second
text architecture that *is* llama-shaped from the first training step,
then export is a pure rename/copy. Engine work:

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

## How to verify in llama.cpp (now automated in CI)

```sh
# 1. This engine, greedy, on the llama GGUF itself:
mm-ai-train generate --model qa-llama.gguf --prompt "The cat" --temperature 0

# 2. llama.cpp, greedy, same prompt (build llama.cpp, then):
llama-cli -m qa-llama.gguf -p "The cat" --temp 0 -n 64 --no-warmup

# The generated continuations must match token for token (small float
# differences are fine; different tokens are not). Also inspect the
# file structure:
llama-gguf qa-llama.gguf r        # or gguf-py: gguf_dump.py
```

For contrast, `llama-cli -m qa-model.gguf` on an `mmte-gpt` export
still fails with an unknown `mmte-gpt` architecture — expected, and
preferable to a file that loads and answers nonsense.

## Honest limits

- Llama-mode files are verified in CI against a llama.cpp master CPU
  build (first green on the v1.3 tree, run #102; required gate since
  v1.4). That proves load + run on plain prompts, not token-for-token
  identity on punctuation-heavy prompts (tokenizer chunking caveat),
  and not compatibility with every llama.cpp version.
- The compat report measures blockers for `mmte-gpt` models; it does
  not approximate, distill, or partially convert anything.
- Existing `.gguf` files are unchanged: `mmte-gpt` exports are
  byte-for-byte what they were. `--arch llama` is opt-in; the default
  architecture, file formats and defaults did not move.
