# WASM demo, text resume, tied embeddings, iOS (v1.4)

Engine 1.4.0 · App 1.11.0.

## llama.cpp verification is now a required CI gate

The `llama-cpp-verify` job builds llama.cpp (master, CPU) and runs a
tiny `--arch llama` GGUF trained by this engine in the real
`llama-cli`. First green on the v1.3 tree (CI run #102); since v1.4
it has no `continue-on-error`. Caveats remain in
[09-llama-gguf.md](09-llama-gguf.md): tiny models, tokenizer
chunking vs the GPT-2 regex, foreign llama GGUF import refused.

## Browser WASM demo (`web/`)

`web/index.html` is a static page (no CDN, no upload) that loads the
engine compiled to `wasm32-unknown-unknown` with hand-written JS
glue (`src/wasm.rs`, no wasm-bindgen, no dependencies):

- Paste CSV (header row, last column = label/target), train a tiny
  MLP in the tab, see loss + predictions.
- Paste text, train a tiny GPT (d_model 32, 2 layers, context 32,
  ~47k parameters), then generate from a prompt.

Build and serve:

```sh
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128,+bulk-memory" \
  cargo build --target wasm32-unknown-unknown --release --lib
cp target/wasm32-unknown-unknown/release/mm_ai_train_engine.wasm web/
python3 -m http.server -d web 8000   # then open http://localhost:8000
```

Honest limits: caps are enforced with errors (CSV ≤256 KB / 5,000
rows / 32 features; text ≤64 KB; work budgets), training is
synchronous and blocks the tab, accuracy is on training rows (no
held-out split), the GPT memorizes phrases — it is not a chatbot,
nothing persists across reload, and the demo was verified in Node
against the compiled module, not in a real browser yet. CI builds
the wasm and checks size + exports (`wasm` job).

## Resume GPT / llama training

```sh
mm-ai-train train-text --data qa.jsonl --epochs 10 --out qa.bin \
    --checkpoint-out qa.ckpt
mm-ai-train train-text --data qa.jsonl --epochs 10 --out qa.bin \
    --resume qa.ckpt        # 10 *additional* epochs
```

The checkpoint (own `MMTC` format; GGUF cannot carry resume state)
stores params, tokenizer merges, AdamW state, RNG state, epoch,
schedule and the epoch shuffle order. Resume is **bit-exact**:
tests prove train N + checkpoint + resume M equals train N+M
uninterrupted, for both GPT and llama. Exact resume needs the same
data; arch/config come from the checkpoint and conflicting flags
error. Epoch-boundary only (no mid-epoch resume). Explicit
`--lr`/schedule/`--clip` on resume override stored options and
intentionally break bit-exactness, as with MLP `train --resume`.

## Tied embeddings

```sh
mm-ai-train train-text --data qa.jsonl --tied-embeddings --out qa.bin
mm-ai-train train-text --arch llama --data qa.jsonl \
    --tied-embeddings --out qa-llama.gguf
```

Shares the token embedding with the output head: exactly
`d_model × vocab` fewer parameters. Default off. Llama GGUF export
omits `output.weight` (llama.cpp reuses `token_embd.weight`);
reload recovers the tied config. GPT tied-ness round-trips through
`.bin`/`.json`/mmte-gpt GGUF with no format change.

## Bot forecast predict (app)

The Bot page now predicts with a forecast model: pick a
`mmte-forecast` GGUF (or Train → Forecast → "Use in Bot", or the
model library), paste recent values comma-separated, and get the
horizon values as a numbered list. FFI `mmte_predict_forecast_json`
(base64 GGUF + values in, horizon values out; caps and clear
errors). No fake Dart math: without the Rust engine the app says so
in Myanmar + English. Real-device FFI call still needs a phone
check.

## iOS scaffold (honest status)

`app/ios/` now exists (Flutter-generated, bundle id
`com.hidecard.mm_ai_train_engine_app`, deployment target iOS 13)
and CI gains an `ios` job (`flutter build ios --no-codesign`,
`continue-on-error` until first green). **Unverified**: no iOS
device/simulator run yet, default Flutter icon, no signing/App
Store setup, and the Rust FFI library is not yet bundled for iOS
(the app would fall back to the Dart engine / honest unavailable
messages). Do not claim an iOS release yet.

## ONNX validation CI

CI gains an `onnx-verify` job (`continue-on-error` until first
green): exports an MLP to ONNX, then Python `onnx` checker +
`onnxruntime` inference assert output shape, finite values and
softmax sum ≈ 1. Shape/finite validation only — feature
normalization is not embedded in the graph (see
[05-model-formats.md](05-model-formats.md)).
