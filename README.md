# Mm AI Train Engine

Free, offline AI **training** engine written from scratch in pure Rust —
tensor core, reverse-mode autodiff, layers, optimizers, tokenizers, file
parsers and checkpoint formats are all implemented in this repo.
**Std only, zero external crates. No framework, no API key, no account.**

Train small models on your own data, on your own machine:

- **Tabular MLP** from CSV / JSONL / SQLite — classification or regression,
  your own class names (`--classes "cat,dog,bird"`), output names
  (`--output-name price`) and save path (`--out my-model.json`)
- **Tiny GPT or tiny llama** (Transformer) from text or Q&A pairs,
  byte-level BPE tokenizer — any UTF-8, including Myanmar. The
  `--arch llama` mode trains natively in the llama.cpp `llama` GGUF
  architecture (RMSNorm, RoPE, SwiGLU) — verified against a real
  llama.cpp (master, CPU) build, which loads and runs our llama
  GGUF (run on the v1.3 tree; not a live CI gate today — see
  `docs/en/22-community-ios-wasm-intervals.md`). Tiny models; see
  the tokenizer caveat in `docs/en/09-llama-gguf.md`
- **Hyperparameter search** — `tune` grid/random over lr × hidden width ×
  epochs with held-out validation, best retrained on all rows
- **Cross-validation + ensembles** — `cv` k-fold mean ± std (stratified),
  `train --ensemble N` bagged members averaged in one GGUF bundle
- **Evaluate + prune** — `evaluate` accuracy / per-class precision-recall-F1 /
  confusion matrix / log loss / ROC + PR AUC / Brier / calibration ECE
  (regression MAE/RMSE/R²), data drift vs a reference CSV; `prune`
  magnitude pruning (MLP + ensemble) with optional fine-tune recovery
- **Distill + active learning** — `distill` compresses an ensemble into one
  student MLP (soft targets, temperature/alpha); `active` ranks unlabeled
  rows by uncertainty (entropy/margin/disagreement) to label next, and
  `predict --uncertainty` prints per-row uncertainty
- **Small CNN** from image folders — PNG / JPEG / PGM / PPM, folder-per-class,
  optional `--augment` training-split augmentation
- **Audio classifier** from WAV/FLAC folders — own WAV + FLAC decoders, FFT/log-mel
  features + MLP (`train-audio` / `predict-audio` / `demo-audio`), optional
  `--augment` (noise/gain/stretch/pitch/shift, train split only)
- **Time-series forecast** from a CSV series — window MLP or GRU (`--model gru`),
  univariate or multivariate (`--columns a,b,c --target a`, target-only
  horizon), optional future exogenous inputs (`--future-exog`, MLP + GRU),
  split-conformal prediction intervals (`--interval 80|90|95`), honest
  naive-baseline metrics (`train-forecast` / `predict-forecast`)
- **Flutter app** (Android / Windows / macOS / Linux; iOS simulator
  build verified in CI — first green run #316, v2.9 — with Rust
  static-link wiring; physical device still unverified) with a Train
  page and a Bot page; models move freely between app and CLI
- **Browser WASM demo** (`web/`) — train a tiny MLP / GPT / forecast model
  in the browser, forecast prediction intervals (80/90/95%) and an
  in-sample Evaluate block included, own JS glue, nothing uploaded

Engine **v3.3.0** · App **1.30.0** · MIT license

## မြန်မာ အကျဉ်းချုပ်

**Mm AI Train Engine** ဆိုတာ Rust နဲ့ အစကနေ ကိုယ်တိုင်ရေးထားတဲ့ AI training
engine + CLI tool + Flutter app ပါ။ Framework တစ်ခုမှ မသုံးပါဘူး၊ API key
မလိုပါဘူး၊ offline အလုပ်လုပ်ပါတယ်။

- **CLI tool `mm-ai-train`** — CSV/JSONL/SQLite ကနေ model train, predict,
  inspect, export (bin ↔ json ↔ gguf ↔ onnx), bot အနေနဲ့ စမ်းလို့ရပါတယ်။
  Model output ကို ကိုယ်တိုင် သတ်မှတ်လို့ရတယ် — class နာမည်တွေ
  (`--classes "cat,dog,bird"`)၊ regression output နာမည် (`--output-name price`)၊
  save လုပ်မယ့် file နာမည်/နေရာ (`--out my-model.json`) အကုန် ကိုယ်တိုင်
  ရွေးလို့ရပါတယ်။
- **Text / Q&A** — `train-text` နဲ့ .txt (မြန်မာ+English), Q&A JSONL, PDF
  ကနေ tiny GPT train ပြီး `chat` / `generate` နဲ့ စမ်းလို့ရပါတယ်။
  Tiny CPU model ပါ — LLM မဟုတ်ပါဘူး။
- **Tune** — `tune` grid/random search နဲ့ lr/hidden/epochs အကောင်းဆုံး
  setting ရှာပြီး best model ကို data အကုန်နဲ့ ပြန် train ပေးပါတယ်။
- **CV + Ensemble** — `cv` k-fold mean ± std၊ `train --ensemble N` bagged
  member တွေ ပျမ်းမျှတဲ့ GGUF bundle တစ်ဖိုင်။
- **Evaluate + Prune** — `evaluate` accuracy / class တစ်ခုချင်း
  precision-recall-F1 / confusion matrix / log loss / ROC + PR AUC /
  Brier / calibration ECE (regression MAE/RMSE/R²)၊ reference CSV နဲ့
  data drift စစ်ခြင်း၊ `prune` magnitude pruning + fine-tune recovery။
- **Distill + Active** — `distill` ensemble ကို student MLP တစ်ခုတည်း
  ဖြစ်အောင် ချုံ့ခြင်း၊ `active` label တပ်ဖို့ မသေချာဆုံး row ရွေးခြင်း၊
  `predict --uncertainty`။
- **Image** — `train-image` folder-per-class image (`.png`/`.jpg`/`.pgm`/`.ppm`)
  small CNN train, `--augment` နဲ့ training split ကိုပဲ ချဲ့လို့ရပြီး
  `predict-image` predict လို့ရပါတယ်။
- **Audio** — `train-audio` WAV/FLAC folder-per-class log-mel classifier,
  `predict-audio` / `demo-audio` ပါပါတယ်။
- **Forecast** — `train-forecast` CSV time-series MLP/GRU၊ multivariate
  (`--columns a,b,c --target a`)၊ future exogenous input
  (`--future-exog`, MLP + GRU)၊ prediction interval (`--interval 80|90|95`)
  လည်း ရပြီး naive baseline နဲ့
  နှိုင်းယှဉ်ပြပေးပါတယ်။
- **Flutter app** — Train page နဲ့ Bot page ပါပါတယ်။ Device ပေါ်မှာပဲ တကယ်
  train လို့ရပြီး train ပြီးသား model ကို chat bot အနေနဲ့ စမ်းလို့ရပါတယ်။
- **Cross-platform** — Windows / macOS / Linux မှာ CLI၊ Android / Windows /
  macOS / Linux မှာ app ရပါတယ်။

အသေးစိတ်လမ်းညွှန်ကို [docs/](docs/README.md) မှာ English + မြန်မာ
နှစ်ဘာသာနဲ့ ဖတ်နိုင်ပါတယ်။

## Download

From GitHub Releases (7 assets + `SHA256SUMS` covering all of them):

- **Desktop app bundles** (Flutter app + Rust engine inside):
  `mm-ai-train-app-linux-x64.tar.gz`,
  `mm-ai-train-app-windows-x64.zip`,
  `mm-ai-train-app-macos-universal.zip` (arm64 + Intel; unsigned, so
  Gatekeeper warns on first open — right-click → Open).
- **CLI archives**: `mm-ai-train-windows-x64.zip`,
  `mm-ai-train-macos-arm64.tar.gz`, `mm-ai-train-linux-x64.tar.gz`.
  Unpack and run `mm-ai-train` (`mm-ai-train.exe` on Windows).
- **Android**: `mm-ai-train-android.apk`.

Or build from source (Rust 1.70+, same on Windows/macOS/Linux):

```sh
cargo build --release   # target/release/mm-ai-train
cargo test
```

## Quickstart

```sh
# Tabular: train, inspect, predict, bot
mm-ai-train train --data examples/sample.csv --label label \
  --classes "alpha,beta,gamma" --epochs 60 --hidden 16,8 --out my-model.bin
mm-ai-train inspect --model my-model.bin
mm-ai-train predict --model my-model.bin --input "-2,-2"
# input [-2,-2] -> prediction: alpha (probabilities: alpha=0.9999, ...)
mm-ai-train bot --model my-model.bin

# Regression with a named output; SQLite and JSONL work too
mm-ai-train train --data houses.csv --target price --output-name price --out price.json
mm-ai-train tables --data data.db
mm-ai-train train --data data.db --table samples --label label --out model.bin

# Text: tiny GPT from Q&A pairs, then chat
mm-ai-train train-text --data examples/qa.jsonl --epochs 60 --out qa-model.bin
mm-ai-train chat --model qa-model.bin
mm-ai-train generate --model qa-model.bin --prompt "The engine" --temperature 0

# Audio + forecast
mm-ai-train demo-audio
mm-ai-train train-audio --data sounds --out sounds.gguf
mm-ai-train predict-audio --model sounds.gguf --input test.wav
mm-ai-train train-forecast --data sales.csv --column sales --out sales.gguf
mm-ai-train predict-forecast --model sales.gguf --data sales.csv --column sales

# Images: synthetic-shapes demo, or your own folder-per-class data
mm-ai-train demo-image
mm-ai-train train-image --data data --epochs 30 --out shapes.bin
mm-ai-train predict-image --model shapes.bin --input test.png

# Formats and bots
mm-ai-train export --model qa-model.bin --out qa-model-q8.gguf --quantize q8_0
mm-ai-train export --model my-model.bin --out my-model.onnx
mm-ai-train serve --model qa-model.gguf --port 8080        # web chat
TELEGRAM_BOT_TOKEN=123:abc mm-ai-train telegram --model qa-model.gguf

# Health and speed
mm-ai-train doctor
mm-ai-train bench --quick
```

`mm-ai-train --help` and `mm-ai-train <command> --help` document every
flag (English + Myanmar).

## Features

- MLP classification/regression with AdamW, LR schedules
  (constant/cosine/warmup-cosine/step), gradient clipping, early stopping,
  checkpoint `--resume`
- Tiny GPT: causal multi-head attention, pre-LN, GELU, byte-level BPE,
  Q&A loss masking (`--mask-prompt`), KV-cache generation,
  temperature/top-k/top-p/repetition-penalty sampling
- Small CNN: conv3x3 → relu → maxpool ×2 + linear head, held-out accuracy
- Audio: own WAV decoder (PCM/float), FFT + 40-bin log-mel mean/std
  features, MLP classifier; forecast: window MLP, MAE/RMSE vs naive
- Own parsers/decoders, all std-only: CSV, JSONL, SQLite, PDF text
  extraction, PNG (filters/Adam7), JPEG (baseline + progressive), EXIF
  orientation, DEFLATE
- Model formats: own binary, human-readable JSON (shared with the app),
  GGUF v3 with Q8_0/Q4_0 quantization, ONNX export for MLP
- Bots: terminal `bot`/`chat`, web `serve` (own HTTP/1.1 server), `telegram`
- Flutter app: on-device CSV training (pure Dart), text Q&A training and
  GGUF save/chat via the Rust core FFI with Dart fallback, model library
- Rust library + C ABI (`mmte_*`) for embedding; deterministic seeded RNG;
  errors are values, not panics

## Documentation

Full guide in English and Myanmar: **[docs/](docs/README.md)**

1. [Getting started](docs/en/01-getting-started.md) · [စတင်အသုံးပြုခြင်း](docs/my/01-getting-started.md)
2. [Tabular: CSV/JSONL/SQLite](docs/en/02-tabular.md) · [ဇယားဒေတာ](docs/my/02-tabular.md)
3. [Text: tiny GPT](docs/en/03-text-gpt.md) · [Text model](docs/my/03-text-gpt.md)
4. [Images: small CNN](docs/en/04-image-cnn.md) · [Image model](docs/my/04-image-cnn.md)
5. [GGUF / quantization / ONNX](docs/en/05-model-formats.md) · [Model format](docs/my/05-model-formats.md)
6. [Bots: terminal/web/Telegram](docs/en/06-bots.md) · [Bot များ](docs/my/06-bots.md)
7. [Flutter app](docs/en/07-flutter-app.md) · [Flutter app](docs/my/07-flutter-app.md)
8. [Rust API + FFI](docs/en/08-rust-api-ffi.md) · [Rust API နှင့် FFI](docs/my/08-rust-api-ffi.md)
9. [GGUF + llama.cpp](docs/en/09-llama-gguf.md) · [GGUF + llama.cpp](docs/my/09-llama-gguf.md)
10. [Android release signing](docs/en/10-signing.md) · [Android release signing](docs/my/10-signing.md)
11. [Audio: log-mel classifier](docs/en/11-audio.md) · [Audio model](docs/my/11-audio.md)
12. [Forecast: time series](docs/en/12-forecast.md) · [Forecast model](docs/my/12-forecast.md)
13. [WASM demo, resume, iOS](docs/en/13-wasm-resume-ios.md) · [WASM demo](docs/my/13-wasm-resume-ios.md)
14. [GRU forecast, FLAC, Pages](docs/en/14-gru-flac-pages.md) · [GRU forecast](docs/my/14-gru-flac-pages.md)
15. [Tune, multivariate forecast, augmentation](docs/en/15-tune-multivariate-augment.md) · [Tune](docs/my/15-tune-multivariate-augment.md)
16. [Audio augmentation, CV, ensembles](docs/en/16-audio-augment-cv-ensemble.md) · [Audio augmentation](docs/my/16-audio-augment-cv-ensemble.md)
17. [Ensembles everywhere, explain](docs/en/17-ensemble-everywhere-explain.md) · [Ensemble](docs/my/17-ensemble-everywhere-explain.md)
18. [Evaluate, prune](docs/en/18-evaluate-prune.md) · [Evaluate](docs/my/18-evaluate-prune.md)
19. [Calibration, distill, active](docs/en/19-calibration-distill-active.md) · [Calibration](docs/my/19-calibration-distill-active.md)
20. [Forecast intervals, future exogenous, app Evaluate](docs/en/20-forecast-intervals-exog-evaluate.md) · [Forecast interval](docs/my/20-forecast-intervals-exog-evaluate.md)
21. [GRU future exogenous, held-out Evaluate, sampling controls, UI polish](docs/en/21-gru-exog-heldout-sampling-ui.md) · [GRU exog, held-out Evaluate](docs/my/21-gru-exog-heldout-sampling-ui.md)
22. [Community files, iOS FFI linking, WASM intervals + evaluate](docs/en/22-community-ios-wasm-intervals.md) · [Community, iOS, WASM](docs/my/22-community-ios-wasm-intervals.md)
23. [iOS CI hardening, community launch prep, crates.io readiness](docs/en/23-ios-ci-community-crates.md) · [iOS CI, community, crates.io](docs/my/23-ios-ci-community-crates.md)
24. [iOS CI default-Xcode fix, post-ready community pack, version sweep](docs/en/24-ios-default-xcode-community-post-ready.md) · [iOS CI default Xcode, community post-ready](docs/my/24-ios-default-xcode-community-post-ready.md)
25. [iOS arm64-simulator target fix, missing-labels prep, version sweep](docs/en/25-ios-arm64-simulator-labels.md) · [iOS arm64-simulator, labels](docs/my/25-ios-arm64-simulator-labels.md)
26. [iOS CI script invocation fix, version sweep](docs/en/26-ios-ci-script-invocation.md) · [iOS CI script invocation](docs/my/26-ios-ci-script-invocation.md)
27. [iOS CI late-failure hardening, version sweep](docs/en/27-ios-ci-late-failure-hardening.md) · [iOS CI late-failure hardening](docs/my/27-ios-ci-late-failure-hardening.md)
28. [iOS CI first green, continue-on-error removed, version sweep](docs/en/28-ios-ci-first-green.md) · [iOS CI first green](docs/my/28-ios-ci-first-green.md)
29. [Apple Podfile + release audit, macOS CI, version sweep](docs/en/29-apple-podfile-release-audit.md) · [Apple Podfile + release audit](docs/my/29-apple-podfile-release-audit.md)
30. [Desktop release bundles, macOS CI first green, version sweep](docs/en/30-desktop-release-bundles.md) · [Desktop release bundle များ](docs/my/30-desktop-release-bundles.md)
31. [Release listing SIGPIPE fix, version sweep](docs/en/31-release-sigpipe-fix.md) · [Release listing SIGPIPE ပြင်ဆင်မှု](docs/my/31-release-sigpipe-fix.md)
32. [Windows desktop runner pin, version sweep](docs/en/32-windows-runner-pin.md) · [Windows desktop runner pin](docs/my/32-windows-runner-pin.md)

Release history: [CHANGELOG.md](CHANGELOG.md)

## Honest limits

- **GGUF is a container, our architecture is custom** (`mmte-mlp` /
  `mmte-gpt` / `mmte-cnn` / `mmte-audio` / `mmte-forecast`): llama.cpp and other GGUF runners will **not**
  run these files — this engine reads and writes them, and we do not
  claim llama.cpp compatibility for them. Only models trained with
  `--arch llama` are llama-architecture GGUF; those were verified
  against a real llama.cpp build on the v1.3 tree (not a live CI
  gate today — chapter 22). Why mmte-gpt conversion is not
  possible: `docs/en/09-llama-gguf.md`.
- **The GPT is tiny** (default ~170k parameters, CPU): it memorizes /
  pattern-matches your data for learning and small personal datasets.
  It is not an LLM.
- **CPU only, single-threaded, f32.** Kernels are correctness-first, not
  BLAS-class. No mixed precision or distributed training.
- **Image model input is small grayscale** (no color channels, no
  augmentation, fixed two-conv architecture). Arithmetic/12-bit/CMYK
  JPEGs give a clear error.
- **Android APK is debug-signed** until the owner creates a keystore
  (signing wiring + guide: `docs/en/10-signing.md`), so Android shows
  the "install from unknown source" prompt; verify downloads against
  `SHA256SUMS`.
- **SQLite**: main file only (no WAL), UTF-8 only, no WITHOUT ROWID.
  **PDF**: no OCR, no ToUnicode CMap/custom font encodings, no decryption.
  **ONNX**: MLP-only export, normalization not in the graph, not yet
  validated with onnxruntime in CI.
- Training and prediction are fully offline with no API key. The one
  network exception is the optional `telegram` bot, which by definition
  talks to Telegram's servers (via system `curl` for HTTPS). `serve`
  binds localhost by default; `--host 0.0.0.0` has no auth/TLS.

## Repo layout

```text
src/            Rust engine library (incl. ffi.rs C ABI, gguf.rs) + CLI
docs/           Guide in English (docs/en/) and Myanmar (docs/my/)
examples/       sample.csv / sample.jsonl / sample.txt / qa.jsonl
app/            Flutter app (Train page + Bot page, model library)
scripts/        build-ffi.sh — native library for the Flutter app
tests/          gradient checks, training, formats, CLI end-to-end
.github/        CI (Rust matrix + Flutter + Android + WASM + iOS + macOS), releases,
                issue/PR/discussion templates
```

## Community

English and Myanmar are both welcome.

- Questions: GitHub Discussions → Q&A; ideas and show-and-tell there too
- Bugs: issue templates (bug / feature / docs-translation)
- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md) (project rules:
  std-only core, offline, honest limits, docs in both languages)
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) ·
  [SECURITY.md](SECURITY.md) (private reports only) ·
  [SUPPORT.md](SUPPORT.md)

## License

MIT — Copyright (c) 2026 Arkar Yan. See [LICENSE](LICENSE).
