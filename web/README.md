# WASM browser demo

Train a tiny MLP on pasted CSV (with an in-sample Evaluate
block), a tiny GPT on pasted text, and a forecast model on pasted
values (with optional 80/90/95% prediction intervals), entirely
in the browser. The demo is the real Mm AI Train Engine — pure Rust, std
only, zero crates — compiled to `wasm32-unknown-unknown`, with
hand-written JS glue (no wasm-bindgen, no CDN, no server side).

- `index.html` — static page, inline CSS/JS, light + dark via
  `prefers-color-scheme`, phone-readable, EN / မြန်မာ language toggle
  (all UI strings in both; engine error messages stay English).
  Training and generation run in an inline Blob Web Worker that owns
  the wasm instance, so the tab never blocks: there is an elapsed-time
  status, a Cancel button, and a 120-second timeout per call.
  Cancelling or timing out terminates and respawns the worker, which
  discards any trained GPT (the page says so). If Workers are
  unavailable the page falls back to main-thread execution (blocking,
  no cancel) and says that too.
- `src/wasm.rs` — the browser exports: a thin shell over the same
  `formats` / `nn` / `train` / `gpt` / `tokenizer` / `forecast`
  modules the CLI uses. Nothing is re-implemented or faked for the
  browser. The forecast section calls `mmte_wasm_forecast` (contract
  below); a `.wasm` built before that export exists leaves the
  forecast button disabled with an "engine updating" note (EN/MY) —
  the page probes the instance's exports at load and never computes
  a forecast in JavaScript.

## Build

```sh
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128,+bulk-memory" \
  cargo build --target wasm32-unknown-unknown --release --lib
cp target/wasm32-unknown-unknown/release/mm_ai_train_engine.wasm web/
```

The `simd128`/`bulk-memory` flags are optional (the plain build works
too) but measurably faster; they need a browser from ~2021 or later
(Chrome 91+, Firefox 89+, Safari 16.4+ for SIMD). No `Cargo.toml`
change is needed: the lib already builds as `cdylib`, which is what
produces the `.wasm`.

The `.wasm` is the whole engine crate (~1.4 MB before gzip) because
the crate's other `mmte_*` FFI exports are also in the lib; the demo
only calls the `mmte_wasm_*` exports below.

## Run

Serve the folder over HTTP (module/`fetch` loading does not work from
`file://` in most browsers):

```sh
cd web && python3 -m http.server 8000
# open http://localhost:8000/
```

Any static host works (GitHub Pages, Hostinger, …): upload
`index.html` + `mm_ai_train_engine.wasm`. Make sure the host serves
`.wasm` as `application/wasm` for streaming instantiation; the page
falls back to buffered instantiation if it does not.

GitHub Pages is wired up in `.github/workflows/pages.yml`: on push to
`main` touching `web/**`, `src/**`, or `Cargo.toml`/`Cargo.lock` (or
manual dispatch) it builds the wasm, stages `index.html` + `.wasm`,
and deploys via `upload-pages-artifact` + `deploy-pages`.
**Owner step, once:** repo Settings → Pages → Build and deployment →
Source: **GitHub Actions**. Until that is set the deploy job fails;
after it, deploys are automatic.

## Memory protocol (JS ↔ Rust)

Implemented in `src/wasm.rs`, used by the glue in `index.html`:

1. `mmte_wasm_alloc(len) -> ptr` — allocate a writable input buffer;
   JS copies UTF-8 bytes in.
2. Call one operation with `(ptr, len, …params)`. It returns `0` on
   success, `1` on error, and always writes a UTF-8 JSON document to
   a single static output buffer (`{"ok":true,…}` or
   `{"ok":false,"error":"…"}`).
3. `mmte_wasm_output_ptr()` / `mmte_wasm_output_len()` — read the
   JSON. Copy it out before the next operation call; the buffer is
   reused. Re-read `memory.buffer` each time (growth detaches it).
4. `mmte_wasm_free(ptr, len)` — release the input buffer (same `len`
   as allocated).

Exports:

| Export | Params | Result JSON |
|---|---|---|
| `mmte_wasm_version` | — | engine version, caps, GPT shape |
| `mmte_wasm_train_csv` | CSV text, epochs, lr, mode (0 auto / 1 classify / 2 regress), hidden | task, loss history, training accuracy or RMSE, `evaluate` block (in-sample metrics, see below), predictions |
| `mmte_wasm_train_gpt` | text, epochs, lr | tokens, vocab, params, loss history |
| `mmte_wasm_generate` | prompt, max tokens, temperature | prompt + completion |
| `mmte_wasm_gpt_status` | — | whether a GPT is trained in this page session |
| `mmte_wasm_forecast` | series text, window, horizon, epochs, interval_level (0 / 80 / 90 / 95) | points, window, horizon, validation/naive MAE, forecast values, `interval` bounds or `null` |
| `mmte_wasm_evaluate_csv` | eval CSV text, calibration_bins (0 = 10) | full `evaluate` report on the pasted rows + drift vs training paste, `basis:"pasted_eval_rows"` |

`mmte_wasm_forecast(ptr, len, window, horizon, epochs,
interval_level) -> i32` follows the same memory protocol. Input
text is one numeric column: numbers separated by commas, spaces
or new lines, with an optional header line. `interval_level` is
0 (none) or 80/90/95; any other value is a clear error, never
clamped. Success JSON: `{"ok":true,"points":N,"window":W,
"horizon":H,"epochs":E,"val_mae":f,"naive_val_mae":f,
"forecast":[...],"interval":{"level":90,"calibration_windows":K,
"lower":[...],"upper":[...]} | null}` (exactly `horizon` finite
values, original units; `lower[i] <= forecast[i] <= upper[i]`);
errors use the usual `{"ok":false,"error":"..."}` shape. Caps,
enforced with errors like the others: input ≤ 256 KB, window
1..=512, horizon 1..=128, epochs 1..=1000, plus a work budget so
a run stays in the seconds range. Compatibility: a page calling
without `interval_level` gets 0 from the JS wasm ABI and
`interval: null`; this page against an older `.wasm` sees no
`interval` key and shows an "engine updating" note instead of
faking bounds in JavaScript. The interval is the engine's
split-conformal calibration (held-out validation windows at train
time) — coverage is approximate, not guaranteed.

The trained GPT + tokenizer stay in module state between train and
generate calls (train once, generate many times; retraining replaces
the model). Nothing persists across page reloads, and nothing is
uploaded anywhere.

## What the demos actually do

- **CSV → MLP:** header row, all but the last column are numeric
  features, last column is the label/target. Auto mode classifies
  when the target is non-numeric or integer-valued with few distinct
  values, else regresses. String class labels are supported. Features
  are z-score standardized (regression target too; predictions and
  RMSE are reported in original units, loss history is standardized
  MSE). One hidden layer, tanh, AdamW — the engine's real
  `Mlp` + `train_epoch_*` path.
- **Values → forecast:** one pasted numeric column trains the
  engine's window forecast model (`forecast` module, same as CLI
  `train-forecast`); the page shows the next `horizon` values with
  held-out validation MAE next to the naive repeat-last baseline,
  plus an optional 80/90/95% prediction-interval table
  (step/forecast/lower/upper, calibration window count shown).
- **Evaluate block:** CSV results include `evaluate` metrics from
  the engine's `evaluate` module over all training rows —
  classification: accuracy, log loss, Brier, macro/weighted F1,
  ROC/PR AUC (macro, `null`/`n/a` when undefined), calibration
  ECE, per-class precision/recall/F1/support, confusion matrix;
  regression: MAE/RMSE/R². `evaluate.scope` is `"training"`:
  in-sample and optimistic, labelled so on the page.
- **Evaluate on separate rows:** the trained MLP stays in page
  state; `mmte_wasm_evaluate_csv` scores a second pasted CSV
  (same column names, order may differ, extra columns ignored,
  unknown class = clear error, ≤5,000 rows) with the full
  evaluate report plus drift (PSI) against the training paste.
  Basis is `"pasted_eval_rows"`: held-out only if those rows were
  not in the training paste — the engine cannot check, and the
  page says so. Cancelling/timing out discards the MLP and GPT.
- **Text → tiny GPT:** a byte-level BPE tokenizer (64 merges) is
  trained on the pasted text, then the real decoder-only Transformer
  (d_model 32, 2 layers, 4 heads, context 32, ~50k parameters)
  trains on blank-line-separated paragraphs. Generation samples with
  temperature + top-k 40. This shape is deliberately smaller than the
  FFI text trainer's phone defaults (d_model 64 / context 64): tape
  autodiff in wasm is several times slower than native, and the
  smaller shape keeps a demo run in the seconds range.

## Honest limits

- Caps, enforced with clear errors (never silent truncation): CSV
  ≤ 256 KB, ≤ 5,000 rows, ≤ 32 features, ≤ 64 classes; text ≤ 64 KB;
  prompt ≤ 4 KB; plus work budgets (rows×epochs, tokens×epochs) so a
  run cannot wedge the tab for minutes.
- Training/generation run in a **Web Worker** (tab stays responsive)
  with a 120-second timeout and Cancel; cancelling or timing out
  restarts the worker and discards the trained GPT. Without Worker
  support the page falls back to blocking main-thread execution.
  Larger/faster training belongs to the native CLI and app.
- Accuracy/RMSE and the Evaluate block are measured on the
  training rows themselves (no held-out split) — they show fit,
  not generalization. Forecast validation MAE and interval
  calibration are the exception: measured on held-out later
  values/windows, against the naive baseline shown beside it.
  Interval coverage is approximate (overlapping validation
  windows + dependent series), never a guarantee.
- `node web/test-wasm.mjs` smoke-tests the compiled module in
  Node (exports, intervals, evaluate) through the same protocol
  the page uses; CI's `wasm` job builds the module and runs it.
- The GPT memorizes phrases and style from a small paste; it does not
  understand and will produce broken words, especially early. That is
  the honest behavior of a ~50k-parameter model, not a bug.
