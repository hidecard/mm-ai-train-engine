# Rust API and FFI

[Docs index](../README.md) · [မြန်မာ](../my/08-rust-api-ffi.md)

The engine is a Rust library first; the CLI and the Flutter app are
built on it. Zero external crates — adding it to a project pulls in
nothing else.

## Use it as a Rust library

```toml
[dependencies]
mm-ai-train-engine = { path = "../mm-ai-train-engine" }
```

Train an MLP directly (this is the crate's own doc example, XOR):

```rust
use mm_ai_train_engine::data::{DataLoader, Dataset};
use mm_ai_train_engine::nn::{Activation, Mlp};
use mm_ai_train_engine::optim::AdamW;
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::train::train_epoch_regression;

let dataset = Dataset::regression(
    vec![vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0], vec![1.0, 1.0]],
    vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]],
)
.unwrap();
let mut loader = DataLoader::new(dataset, 4, false, 42).unwrap();
let mut model = Mlp::new(&[2, 16, 1], Activation::Tanh, &mut Rng::new(42)).unwrap();
let mut optimizer = AdamW::new(0.05);

let mut loss = f64::MAX;
for _ in 0..300 {
    loss = train_epoch_regression(&mut model, &mut loader, &mut optimizer).unwrap();
}
assert!(loss < 0.05);
```

Errors are values: fallible operations return `error::Result` with a
descriptive `error::Error` instead of panicking on bad input. The RNG
is deterministic — same seed, same run.

## Module map

| Module | What it does |
|---|---|
| `tape` | Tensor core + reverse-mode autodiff (arena tape, backprop sweep): add/sub with bias-row broadcasting, mul, matmul, transpose, relu/tanh/sigmoid/gelu, sum/mean, scale, MSE, softmax cross-entropy, embedding, layer norm, row softmax, column slice/concat, conv2d, max-pool, reshape |
| `nn` | `Param`, `Linear` (`y = x@W + b`), `Mlp` builder, He/Xavier init |
| `tokenizer` | Byte-level BPE trained on your text (any UTF-8, `<eos>` special token) |
| `gpt` | Tiny GPT: causal multi-head attention, pre-LN, GELU MLP, AdamW training, KV-cache generation with temperature/top-k |
| `cnn` | Small CNN: conv3x3 → relu → maxpool ×2 + linear head |
| `image` / `png` / `jpeg` | Image loading and own decoders (PNG filters/Adam7; JPEG baseline + progressive; EXIF orientation) |
| `optim` | SGD with momentum, AdamW |
| `data` | `Dataset` + `DataLoader` (mini-batches, seeded shuffle) |
| `formats` | CSV + JSONL loaders, own std-only parsers |
| `sqlite` | SQLite database reader (b-tree, records, overflow pages) |
| `inflate` / `pdf` | DEFLATE/zlib decoder; PDF text extraction |
| `checkpoint` | Binary + JSON model files with metadata, validated load |
| `gguf` | GGUF v3 container read/write, Q8_0/Q4_0 quantization (custom `mmte-*` architectures) |
| `onnx` | ONNX export for MLP (own protobuf writer/reader, ir 7, opset 13) |
| `schedule` | LR schedules (cosine/warmup/step), gradient clipping, early stopping |
| `serve` / `telegram` | Web chat server (own HTTP/1.1); Telegram bot via system curl |
| `diag` | `doctor` self-checks + `bench` speed measurements |
| `ffi` | C ABI (`mmte_*`) for embedding in other programs |
| `rng` | Deterministic xorshift64* RNG |

## C ABI (FFI)

The library builds as `rlib`, `cdylib` and `staticlib`
(`libmm_ai_train_engine.so` / `.dylib` / `.dll`). The Flutter app
uses this ABI through `dart:ffi`; any C-ABI consumer can do the same.

| Function | Purpose |
|---|---|
| `mmte_version()` | engine version string, e.g. `"1.0.0"` |
| `mmte_last_error()` | last error message on this thread |
| `mmte_predict_json(model_json, input_json)` | MLP prediction, JSON in/out |
| `mmte_model_info_json(model_bytes, model_len)` | model metadata as JSON |
| `mmte_chat_json(model_bytes, model_len, ...)` | text-model chat answer, JSON out |
| `mmte_train_text_json(input_json)` | train a tiny GPT from Q&A/text, JSON in/out |
| `mmte_export_gguf(model_json, out_len)` | model JSON → GGUF bytes |
| `mmte_free_string(ptr)` / `mmte_free_bytes(ptr, len)` | free caller-owned results |

Ownership rules (also documented at the top of `src/ffi.rs`):

- `mmte_version` and `mmte_last_error` return library-owned pointers —
  do **not** free them. The `mmte_last_error` pointer is valid until
  the next `mmte_*` call on the same thread.
- The JSON functions return heap-allocated C strings owned by the
  caller; free each exactly once with `mmte_free_string`.
- `mmte_export_gguf` returns a heap byte buffer owned by the caller;
  free it exactly once with `mmte_free_bytes`, passing back the length
  reported through `out_len`.
- Input strings and model byte buffers are borrowed for the call only.
- Every function is null-safe and panic-safe (`catch_unwind`): bad
  input yields a `{"error": "..."}` JSON string (or null from
  `mmte_export_gguf`) and sets `mmte_last_error` — never a crash
  across the FFI boundary.
