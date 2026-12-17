# Mm AI Train Engine

Mm AI Train Engine — free offline AI training engine & CLI tool written from scratch in pure Rust. Train models from CSV/JSONL/SQLite/text/PDF/images with custom output — no framework, no API key. Tensor + autodiff + MLP + tiny GPT (Transformer) + small CNN (conv2d) + AdamW, cross-platform.

**Std only, zero external crates** for the engine and CLI: tensor core,
reverse-mode autodiff (backpropagation), layers, losses, optimizers,
dataloader, RNG, CSV/JSONL parsers and checkpoint format are all implemented
in this repo. Plus a Flutter app with a **Train page** and a **Bot page**.

## မြန်မာ အကျဉ်းချုပ်

**Mm AI Train Engine** ဆိုတာ Rust နဲ့ အစကနေ ကိုယ်တိုင်ရေးထားတဲ့ AI training
engine + CLI tool + Flutter app ပါ။ Framework တစ်ခုမှ မသုံးပါဘူး၊ API key
မလိုပါဘူး၊ offline အလုပ်လုပ်ပါတယ်။

- **CLI tool `mm-ai-train`** — CSV/JSONL data ထည့်ပြီး model train, predict,
  inspect, export (bin ↔ json), bot အနေနဲ့ terminal မှာ စမ်းလို့ရပါတယ်။
  Model output ကို ကိုယ်တိုင် သတ်မှတ်လို့ရတယ် — class နာမည်တွေ
  (`--classes "cat,dog,bird"`)၊ regression output နာမည် (`--output-name price`)၊
  save လုပ်မယ့် file နာမည်/နေရာ (`--out my-model.json`) အကုန် ကိုယ်တိုင် ရွေးလို့ရပါတယ်။
- **Flutter app** — Train page နဲ့ Bot page နှစ်ခုပါပါတယ်။ Train page မှာ CSV
  ထည့်ပြီး device ပေါ်မှာပဲ တကယ် train လို့ရပြီး၊ Bot page မှာ train ပြီးသား
  model ကို chat bot အနေနဲ့ စမ်းလို့ရပါတယ်။
- **Cross-platform** — Windows / macOS / Linux မှာ CLI run လို့ရပြီး၊ app က
  Android / Windows / macOS / Linux ရပါတယ်။
- **Text / Q&A training (v0.2)** — `train-text` နဲ့ .txt (မြန်မာ+English) သို့မဟုတ်
  `{"question": .., "answer": ..}` JSONL ကနေ tiny GPT train ပြီး `chat` /
  `generate` နဲ့ စမ်းလို့ရပါတယ်။ Byte-level BPE tokenizer ကိုယ်တိုင်ရေးထားတာမို့
  မြန်မာစာ အပါအဝင် UTF-8 အကုန် ရပါတယ်။ Tiny CPU model ပါ — LLM မဟုတ်ပါဘူး။
- **Image training (v0.3, PNG v0.5, JPEG v0.7)** — `train-image` folder-per-class
  image (`.png`/`.jpg`/`.pgm`/`.ppm`) small CNN train, `predict-image` predict.
  Dataset `demo-image` synthetic shapes (circle/square/triangle).
  Baseline + progressive JPEG နဲ့ EXIF orientation ရပါပြီ (v0.8)။
- **App model save (v0.5)** — Train page **Save model JSON file**
  train model file device storage save (copy လည်း ရတုန်းပါ)။
- **v0.9** — App Train page မှာ Text Q&A train လို့ရပြီ (Rust FFI, GGUF save,
  Bot မှာ တန်းသုံး)၊ CLI `doctor`/`bench`၊ LR schedule + gradient clipping +
  early stopping + checkpoint `--resume`၊ MLP ကို ONNX export လုပ်လို့ရပြီ။
- **SQLite + PDF (v0.4)** — SQLite `.db` file ကို တိုက်ရိုက် train လို့ရပြီး
  (`tables` နဲ့ table/column ကြည့်လို့ရ)၊ PDF ကနေ text extract လုပ်ပြီး
  `train-text` နဲ့ တန်း� train လို့ရပါတယ်။ App မှာလည်း CSV/model JSON file
  ကို device storage ကနေ ရွေးထည့်လို့ရပါပြီ။

## CLI tool: `mm-ai-train`

Build it (Windows / macOS / Linux, same commands):

```sh
cargo build --release
# binary: target/release/mm-ai-train   (mm-ai-train.exe on Windows)
```

Train from the bundled sample, with your own class names and save path:

```sh
mm-ai-train train --data examples/sample.csv --label label \
  --classes "alpha,beta,gamma" --epochs 60 --hidden 16,8 \
  --out my-model.bin
```

```text
data: examples/sample.csv (90 samples)
features: x1, x2
task: classification (label: label, classes: alpha, beta, gamma)
model: MLP [2, 16, 8, 3] activation=relu
parameters: 211
epoch 1/60  loss 1.530443
...
epoch 60/60  loss 0.002825
final train accuracy: 100.0%
saved model to my-model.bin
```

Inspect, predict, export, and chat with it as a bot:

```sh
mm-ai-train inspect --model my-model.bin
mm-ai-train predict --model my-model.bin --input "-2,-2"
# input [-2,-2] -> prediction: alpha (probabilities: alpha=0.9999, beta=0.0000, gamma=0.0001)

mm-ai-train export --model my-model.bin --out my-model.json
mm-ai-train predict --model my-model.json --input "-2,-2" --format json --predict-out preds.json
mm-ai-train bot --model my-model.json
```

```text
Mm AI Train Engine bot
မင်္ဂလာပါ! Train ပြီးသား model ကို bot အနေနဲ့ စမ်းနိုင်ပါပြီ။
model: my-model.json
task: classification, classes: alpha, beta, gamma
features: x1, x2
Type each feature value when asked, or all values comma-separated. Type quit to exit.
x1: -2
x2: -2
prediction: alpha (probabilities: alpha=0.9999, beta=0.0000, gamma=0.0001)
x1: quit
bye!
```

Regression with a named output:

```sh
mm-ai-train train --data houses.csv --target price --output-name price \
  --epochs 80 --hidden 16 --out price-model.json
mm-ai-train predict --model price-model.json --input "100,3"
# input [100,3] -> prediction: price=293.4783
```

Other commands: `mm-ai-train demo` (XOR end-to-end),
`mm-ai-train <command> --help` for every command.

### Training quality + diagnostics (v0.9)

```sh
# LR schedule + gradient clipping + early stopping on a validation split
mm-ai-train train --data examples/sample.csv --label label --epochs 100   --schedule warmup-cosine --warmup 20 --clip 1.0 --patience 8 --out model.bin
# Continue later from the checkpoint (weights + AdamW + schedule + RNG
# restored; --epochs counts additional epochs, same data/batch)
mm-ai-train train --data examples/sample.csv --label label --epochs 50   --resume model.bin --out model.bin
# train-text accepts --schedule/--warmup/--min-lr-ratio/--clip too
# (clip default 1.0 there, 0 disables)

mm-ai-train doctor       # version, features, 5 real self-checks PASS/FAIL
mm-ai-train bench --quick  # measured train/predict/generate/export rates
```

Schedules: `constant | cosine | warmup-cosine | step` (`--warmup > 0`
implies warmup-cosine; `--min-lr-ratio` floors the rate). `--patience`
early-stops on held-out validation loss (`--val-split`, default 0.2 when
patience is set) and restores the best-epoch weights. Every `train`
checkpoint (.bin/.json) now carries resume state; GGUF cannot, and the
CLI says so. Resume is MLP-only and exact only with the same data,
batch size and standardization.

### ONNX export (v0.9, MLP)

```sh
mm-ai-train export --model model.bin --out model.onnx
mm-ai-train export --model model.bin --out model.onnx --softmax true
```

Own protobuf writer, ONNX ir 7 / opset 13, `Gemm` + activation nodes
(+ `Softmax` with `--softmax true`; default output is raw
logits/regression values). Input is the raw feature vector in training
order — feature normalization/names are **not** in the graph, so apply
the model's mean/std (see `inspect`) before feeding it. MLP only
(no GPT/CNN), f32 only. Validated by parsing the graph back with our
own reader and matching `predict` outputs; not yet checked with
onnxruntime in CI.

### Text training: tiny GPT (v0.2)

Train a small decoder-only Transformer (causal multi-head attention,
pre-LN, GELU MLP) on raw text or Q&A pairs, with a byte-level BPE
tokenizer trained on your own data (any UTF-8 — English, Myanmar, emoji;
no unknown tokens). The tokenizer is stored inside the model file.

```sh
# Q&A chat model from the bundled sample
mm-ai-train train-text --data examples/qa.jsonl --epochs 60 --out qa-model.bin
mm-ai-train chat --model qa-model.bin
```

```text
data: examples/qa.jsonl (16 document(s), 1294 characters)
tokenizer: byte-level BPE, vocab 487 (230 merges)
tokens: 281
model: tiny GPT layers=2 heads=4 d_model=64 context=64
parameters: 167015
epoch 1/60  loss 5.671952
...
epoch 60/60  loss 0.203082
final train loss: 0.203082
saved model to qa-model.bin

you: What is the capital of Myanmar?
bot: The capital of Myanmar is Naypyidaw.
you: မြန်မာနိုင်ငံ၏ အကြီးဆုံးမြို့က ဘာလဲ?
bot: မြန်မာနိုင်ငံ၏ အကြီးဆုံးမြို့သည် ရန်ကုန်မြို့ ဖြစ်သည်။
```

```sh
# Raw-text model + generation
mm-ai-train train-text --data examples/sample.txt --epochs 40 --out text-model.bin
mm-ai-train generate --model text-model.bin --prompt "The engine" --temperature 0
# The engine trains a model.
# A model learns patterns from examples. A model predicts new answers. ...
```

Options: `--layers --heads --d-model --context --vocab --lr --seed`;
generation: `--tokens --temperature --top-k --seed` (temperature 0 =
greedy). `inspect` and `export` (bin ↔ JSON) work for text models too.
Honest limit: this is a **tiny** CPU model (default ~170k parameters)
for learning and small personal datasets. It memorizes/pattern-matches
your data; it is not an LLM and more epochs on a laptop will not make
it one. Bigger `--d-model/--layers` and more data help, at CPU cost.

### Image training: small CNN (v0.3, PNG in v0.5)

A convolutional network (conv3x3 → relu → maxpool, twice, + linear head)
for grayscale image classification, trained from scratch on the same
autodiff tape (conv2d/maxpool gradient-checked). Data is
**folder-per-class** with `.png`/`.pgm`/`.ppm` images (formats may be
mixed in one dataset; color is converted to grayscale, alpha composited
onto white); images are resized (bilinear) to a fixed square size.
Class names come from folder names, or your own via `--classes`.
A stratified held-out split reports validation accuracy.

```sh
mm-ai-train demo-image          # no dataset needed: synthetic shapes
```

```text
mm-ai-train demo-image: synthetic shapes (circle, square, triangle), 16x16 grayscale
data: 300 train / 150 held-out test images (generated, seed 42)
model: CNN conv3x3(8) -> relu -> pool -> conv3x3(16) -> relu -> pool -> linear(3)
parameters: 2019
epoch 1/25  loss 0.947820  train accuracy 56.0%
...
epoch 25/25  loss 0.001702  train accuracy 100.0%
final train loss: 0.001702
train accuracy: 100.0%
held-out test accuracy: 100.0% (150 images)
```

```sh
# data/circle/*.png  data/square/*.png  data/triangle/*.png
mm-ai-train train-image --data data --epochs 30 --out shapes.bin
mm-ai-train predict-image --model shapes.bin --input test.png
# input test.png -> prediction: circle (probabilities: circle=0.9320, ...)
```

Options: `--size --channels 8,16 --classes --val-split --lr --batch
--seed`. `inspect` and `export` (bin ↔ JSON) work for image models too.
PNG decoding is our own std-only parser (`src/png.rs`, reusing the
DEFLATE decoder): grayscale/RGB/RGBA/palette/gray+alpha, 1-16 bit,
all scanline filters, Adam7 interlace, CRC verified, alpha composited
onto white. Honest limits: the model input is still small grayscale
(no color channels, no augmentation), CPU single-threaded, fixed
two-conv architecture. JPEG decoding is also our own (`src/jpeg.rs`):
baseline DCT/Huffman, grayscale + YCbCr color, 4:4:4/4:2:2/4:2:0/4:1:1
sampling, restart markers, progressive (SOF2 spectral selection +
successive approximation, v0.8); arithmetic/12-bit/CMYK JPEGs give a
clear error. EXIF orientation (JPEG APP1 / PNG eXIf, all 8 values) is
applied on load so phone photos train upright (v0.8).

### You define the output, you choose the save target

- `--task classification|regression` — softmax + cross-entropy, or linear + MSE.
- `--classes "cat,dog,bird"` — custom class names; output dimension is derived
  from them and validated against the data labels (mismatches are clear
  errors). String labels in CSV are supported directly too.
- `--output-name price` — regression output name(s), stored in the model and
  shown by `predict` / `inspect` / `bot`. Multi-output regression works via
  multiple `--target` columns.
- `--out <any path>` — any filename/folder (parent folders are created).
  `.json` writes human-readable JSON (weights + metadata), `.gguf`
  writes a GGUF v3 container (see below); anything else writes the
  binary format. All load in `predict` / `inspect` / `bot` / `chat`.
- `export` converts bin ↔ JSON ↔ GGUF; the exported file is self-contained
  (weights + architecture + feature names + normalization + output spec).
- `predict --format text|json|csv` and `--predict-out <file>` save
  predictions to a file you choose.

Feature (and regression target) standardization stats are stored inside the
model file and applied automatically at predict/bot time.

### Web chat + Telegram bot (v0.7)

```sh
mm-ai-train serve --model qa-model.gguf --port 8080   # http://127.0.0.1:8080
TELEGRAM_BOT_TOKEN=123:abc mm-ai-train telegram --model qa-model.gguf
mm-ai-train export --model qa-model.bin --out qa-model-q8.gguf --quantize q8_0
```

`serve` is our own HTTP/1.1 server (std TcpListener): self-contained
chat page (Myanmar+English, phone-friendly, light/dark), `GET /api/info`,
`POST /api/chat` (text models), `POST /api/predict` (MLP models).
It binds localhost by default; `--host 0.0.0.0` exposes it with **no
auth/TLS** — put a reverse proxy in front for public use.
`telegram` long-polls the Bot API (token from @BotFather, `--token` or
`TELEGRAM_BOT_TOKEN`, never logged) through the system `curl` for HTTPS
(std Rust has no TLS client); `/start`/`/help` supported, text models
answer questions, MLP models predict from comma-separated values.
`--quantize q8_0` writes real GGUF Q8_0 blocks (32 values, f16 scale +
i8 quants, ~3.8x smaller weights, small loss); `--quantize q4_0`
(v0.8) writes Q4_0 blocks (f16 scale + packed nibbles, smaller still,
lossier — Q8_0 is the safer default). This engine reads both back
transparently. F32 stays the default.

## Flutter app (Train page + Bot page)

In [`app/`](app/) — one codebase for Android / Windows / macOS / Linux,
two pub dependencies (`file_picker` for picking CSV/model files, `ffi`
for the optional Rust engine).

- **Train page** — pick a CSV file from device storage, load the bundled
  sample CSV, or paste your own CSV,
  preview rows/columns, pick the label column, task
  (classification/regression), custom class names / output name, hidden
  units, epochs, learning rate. Training really runs on-device (pure Dart
  MLP + Adam) with live epoch loss/accuracy and a loss sparkline, Stop
  button, then **Use in Bot**, **Export model JSON** (copy to clipboard),
  or **Save model JSON file** / **Save GGUF file** (v0.7, via the Rust
  FFI engine when bundled; clear message + JSON fallback otherwise).
  **Text Q&A mode (v0.9)** — paste or pick `.jsonl`/`.txt`, load the
  bundled sample Q&A, train a tiny GPT on-device through the Rust FFI
  engine (`mmte_train_text_json`, in an isolate so the UI stays live;
  data ≤ 256 KB, epochs ≤ 200, small model clamps), then **Save GGUF
  file** or **Use in Bot** to chat with it. Without the Rust library
  the mode shows a clear Myanmar+English fallback — no fake Dart GPT.
- **Bot page** — chat bubbles; the bot greets in Myanmar + English, shows
  the active model/task/classes, asks each feature by name one by one
  (validates numbers, re-asks on bad input), answers with the class name +
  probability bars or the named regression value, then offers the next
  round. Import your own exported model JSON by picking the file or pasting it.
- Light/dark follows the system; phone uses a bottom navigation bar,
  desktop/wide uses a navigation rail; switching pages keeps state.

- **Rust engine (v0.6, optional)** — the Bot page predicts through the
  Rust core via `dart:ffi` when the native library
  (`libmm_ai_train_engine.so`/`.dylib`/`.dll`) is bundled, and shows a
  **Rust engine** chip; if the library is missing or fails to load, it
  shows **Dart engine** and everything keeps working on the pure-Dart
  engine. FFI is an enhancement, never a single point of failure.
  Build the library with `scripts/build-ffi.sh android|desktop`
  (Android needs `cargo-ndk` + NDK; the `.so` files land in
  `app/android/app/src/main/jniLibs/<abi>/` and are packaged into the
  APK). The library is pure Rust — its `NEEDED` entries are only
  libc/libdl/libm, never `libc++_shared.so`.

Flow: **Train → Export → Bot**. The exported JSON is the same format as the
Rust CLI, so a model trained in the app loads with
`mm-ai-train bot --model app-model.json`, and a CLI-trained model imports
into the app. (Verified both ways — see Verification.)

```sh
cd app
flutter pub get
flutter run            # or: flutter build apk / windows / macos / linux
```

## Data formats

### CSV — supported now

Header row required; choose feature columns and a label/target column by
name. Quoted fields and CRLF (Windows) line endings are supported; bad rows
fail with line + column in the error. String class labels work.

```sh
mm-ai-train train --data data.csv --label label --out model.bin
mm-ai-train train --data data.csv --target price --output-name price --out model.json
```

### JSONL — supported now (numeric records)

One JSON object per line: `{"features": [..], "label": n}` for
classification, `{"features": [..], "target": [..]}` for regression.

```sh
mm-ai-train train --data examples/sample.jsonl --epochs 60 --out model.bin
```

### Text / Q&A JSONL — supported now (v0.2, tiny GPT)

One record per line: `{"text": "..."}` for raw text documents, or
`{"question": "...", "answer": "..."}` for Q&A chat training (formatted
as `Question: ...\nAnswer: ...` + `<eos>`). Train with `train-text`,
not the numeric `train` (which rejects text records with a pointer to
`train-text`). Raw `.txt` files work too.

### Images — supported now (v0.3 CNN, v0.5 PNG, v0.7 JPEG)

Folder-per-class `.png` / `.jpg` / `.jpeg` / `.pgm` (P2/P5) / `.ppm` (P3/P6) images, mixed
formats allowed. PNG: own decoder (gray/RGB/RGBA/palette/gray+alpha,
1-16 bit, filters, Adam7, CRC checked). Color becomes grayscale
(BT.601 luma), alpha is composited onto white, pixels normalized to
0..1, bilinear-resized to `--size`. Train with `train-image`, predict
with `predict-image`. JPEG: own decoder (Huffman/DCT,
4:4:4/4:2:2/4:2:0/4:1:1, restart markers, progressive SOF2);
arithmetic/12-bit/CMYK JPEGs give a clear error — we don't pretend
otherwise. EXIF orientation is applied for JPEG and PNG.

### SQLite — supported now (v0.4, direct reader)

Train directly from a SQLite database file with our own std-only parser
(b-tree pages, records, overflow pages — no SQLite library). Feature
columns must be numeric (integer/real, or numeric text); the label column
can be text or numeric. NULL/blob feature values are clear errors.

```sh
mm-ai-train tables --data data.db
# data.db: 2 table(s)
#   samples (120 rows): x1, x2, label
#   prices (60 rows): size, rooms, price
mm-ai-train train --data data.db --table samples --label label --out model.bin
mm-ai-train train --data data.db --table prices --target price --out price.bin
```

`--table` is optional when the database has exactly one table. Other SQL
databases (MySQL/Postgres/...): `SELECT` the feature/label columns and
export CSV/JSONL, then train with the loaders above. WAL sidecar files
are not read — checkpoint/close the database first so data is in the
main file. UTF-16 databases and WITHOUT ROWID tables give clear errors.

### PDF — supported now (v0.4, text extraction)

Extract text from simple PDFs with our own parser + DEFLATE decoder
(FlateDecode streams, Tj/TJ text operators), then train on it:

```sh
mm-ai-train extract-pdf --input notes.pdf --out notes.txt
# extracted 82 characters from notes.pdf -> notes.txt
mm-ai-train train-text --data notes.pdf --out text-model.bin
```

Honest limits: no OCR (scanned/image PDFs error clearly), no ToUnicode
CMap or custom font encodings (subsetted-font glyphs can garble), no
decryption, layout is approximate. For Q&A behaviour, turn extracted text
into `{"question": .., "answer": ..}` JSONL pairs — a raw PDF alone does
not teach question answering.

### GGUF model files — supported now (v0.6, own container implementation)

Save any model as `.gguf` (format by extension) or convert with
`export`:

```sh
mm-ai-train train-text --data examples/qa.jsonl --epochs 60 --out qa.gguf
mm-ai-train export --model qa-model.bin --out qa-model.gguf
mm-ai-train chat --model qa-model.gguf
mm-ai-train inspect --model qa-model.gguf
```

The writer/reader is our own std-only GGUF v3 implementation: header,
typed metadata (`general.architecture`, `general.name`,
`mmte-gpt.context_length` / `embedding_length` / `block_count` /
`attention.head_count`, `tokenizer.ggml.merges`, class/feature names,
standardization stats), tensor infos (F32), 32-byte alignment, tensor
data. Round-trips produce identical predictions/answers (tested).

**Honest limit:** GGUF is the container format; our architecture is
custom (`mmte-mlp` / `mmte-gpt` / `mmte-cnn`), so llama.cpp and other
GGUF runners will **not** run these files yet — this engine reads and
writes them. We do not claim llama.cpp compatibility.

## Engine architecture (Rust library)

| Module | What it does |
|---|---|
| `src/tape.rs` | Tensor core + reverse-mode autodiff (arena tape, backprop sweep). Ops: add/sub with bias-row broadcasting, mul, matmul, transpose, relu/tanh/sigmoid/gelu, sum/mean, scale, MSE, softmax cross-entropy, embedding, layer norm, row softmax, column slice/concat, conv2d, max-pool, reshape. |
| `src/nn.rs` | `Param`, `Linear` (`y = x@W + b`), `Mlp` builder, He/Xavier init. |
| `src/tokenizer.rs` | Byte-level BPE tokenizer trained on your text (word pre-tokenization, `<eos>` special token). |
| `src/gpt.rs` | Tiny GPT: causal multi-head attention, pre-LN blocks, GELU MLP, AdamW training, temperature/top-k generation. |
| `src/cnn.rs` | Small CNN: conv3x3 → relu → maxpool ×2 + linear head, AdamW training, accuracy evaluation. |
| `src/image.rs` | PNG/PGM/PPM loading, grayscale + bilinear resize, folder-per-class datasets, synthetic shapes generator. |
| `src/png.rs` | PNG decoder: chunks + CRC, gray/RGB/RGBA/palette/gray+alpha, 1-16 bit, scanline filters, Adam7. |
| `src/optim.rs` | SGD with momentum, AdamW. |
| `src/data.rs` | `Dataset` + `DataLoader` (mini-batches, seeded shuffle). |
| `src/formats.rs` | CSV + JSONL loaders, own std-only parsers. |
| `src/sqlite.rs` | SQLite database reader: header, table b-tree, records, overflow pages, schema parsing. |
| `src/inflate.rs` | DEFLATE/zlib decoder (stored + fixed/dynamic Huffman), own implementation. |
| `src/pdf.rs` | PDF text extraction: FlateDecode streams, Tj/TJ operators, literal/hex strings. |
| `src/checkpoint.rs` | Binary (MMT1 MLP / MMG1 text / MMI1 image) + JSON model files with metadata; platform-independent little-endian layout. |
| `src/train.rs` | Epoch helpers: forward → loss → backward → optimizer step. |
| `src/schedule.rs` | LR schedules (cosine/warmup/step), gradient clipping, early stopping. |
| `src/onnx.rs` | ONNX export for MLP (own protobuf writer/reader, ir 7, opset 13). |
| `src/diag.rs` | `doctor` self-checks + `bench` measured speed rates. |
| `src/rng.rs` | Deterministic xorshift64* RNG. Same seed ⇒ same run. |
| `src/bin/mm-ai-train.rs` | The CLI tool: train / train-text / generate / chat / train-image / predict-image / demo-image / tables / extract-pdf / predict / inspect / export / bot / demo. |
| `app/lib/` | Flutter app: pure-Dart model inference + trainer + two-page UI. |

Errors are values: fallible operations return `Result` with clear messages
instead of panicking on bad input. Cross-platform by construction: std-only,
`std::path`, CRLF-tolerant parsers, little-endian checkpoint format. CI
builds and tests on Windows, macOS and Linux, plus Flutter analyze/test and
an Android APK build; tagging `v*` publishes release archives
(`mm-ai-train-windows-x64.zip`, `mm-ai-train-macos-arm64.tar.gz`,
`mm-ai-train-linux-x64.tar.gz` + `SHA256SUMS`).

## Verification

```sh
cargo test             # unit + gradient checks + training + CLI end-to-end
cargo run --release    # library demo: XOR + 3-class blobs + CSV training
cd app && flutter analyze && flutter test
```

- **Gradient checks**: analytic vs numerical (finite-difference) gradients
  for matmul, add-broadcast, sub/scale, mul, relu, tanh/sigmoid/transpose,
  MSE, softmax cross-entropy, a full MLP graph, and the Transformer ops:
  embedding (scatter-add), layer norm, row softmax, GELU, column
  slice/concat, a full causal-attention head, conv2d (input + kernel +
  bias grads, stride/padding), and max-pool + reshape.
- **Text tests**: BPE round-trip on Myanmar/English/emoji, text JSONL +
  Q&A template loading, tiny GPT learns Q&A (loss drops, correct greedy
  answers), text model binary/JSON round-trip with identical answers,
  CLI train-text → inspect → chat → export → chat end-to-end.
- **Image tests**: PGM/PPM parsing (ASCII/binary, maxval scaling, luma),
  PNG decoding (in-test encoder: all filters incl. Paeth, RGB/RGBA
  alpha-on-white, palette + tRNS, gray+alpha, 16-bit, 1/2/4-bit,
  Adam7, CRC/truncation errors), mixed PNG/PGM/PPM folder loading,
  CLI train-image/predict-image on PNGs, CNN held-out accuracy
  (≥90% required, 100% in the demo), image model binary/JSON round-trip
  with identical probabilities, CLI train-image → inspect →
  predict-image → export end-to-end, wrong-kind model pointers.
- **CLI end-to-end tests**: train with custom classes to a custom path →
  inspect shows the output spec → export JSON → predict/bot from JSON gives
  the same prediction as binary; regression output name; mismatch errors.
- **SQLite/PDF tests**: real SQLite fixture (interior b-tree pages,
  overflow text, NULL/blob/unicode values, generated columns, defaults)
  parsed and trained end-to-end via CLI (`tables` → `train` → `predict`);
  DEFLATE vectors from zlib (stored/fixed/dynamic Huffman, corrupt-data
  errors); PDF extraction (uncompressed + FlateDecode streams, escapes,
  hex strings, Myanmar UTF-8, no-text/encrypted errors) and
  `extract-pdf` / `train-text --data file.pdf` CLI end-to-end.
- **App tests**: Dart trainer loss/accuracy, CSV errors, widget navigation
  (phone + desktop), file-picker and save-to-file flows with fakes
  (phone light + dark, cancel/error paths), and inference test vectors — Dart probabilities for the
  bundled sample model match the Rust CLI outputs to 1e-5. A Dart-trained
  exported model was also loaded by the Rust CLI (`inspect`/`predict`/`bot`)
  to prove format compatibility the other way.

## Honest limitations (v0.9)

- CPU only, single-threaded, `f32`; bias-row broadcasting only;
  MLP + tiny GPT + small CNN models. Image model input is small
  grayscale (PNG/JPEG/PGM/PPM in; no color channels, no
  augmentation; PNG gamma/color profiles ignored). The GPT is
  tiny by design — a learning/small-data model, not an LLM. Generation
  uses a KV cache (v0.8); sliding past the context re-prefills.
- App regression training is single-output (CLI supports multi-output).
- LR schedules, gradient clipping, early stopping and MLP checkpoint
  resume landed in v0.9; still no mixed precision or distributed
  training. Kernels are correctness-first, not BLAS-class.
- Android is via the Flutter app. Since v0.6 the Bot page can predict
  through the Rust core via FFI when the native library is bundled,
  with automatic pure-Dart fallback; app CSV training is pure Dart,
  app text Q&A training (v0.9) runs in the Rust core via FFI and
  needs the bundled library. ONNX export is MLP-only and not yet
  validated with onnxruntime in CI.
  GGUF files use our custom `mmte-*` architectures — llama.cpp will
  not run them yet (container is real GGUF v3).
- SQLite reader: main database file only (no WAL/journal), UTF-8 only,
  WITHOUT ROWID tables unsupported. PDF extraction: no OCR, no ToUnicode
  CMap/custom font encodings, no decryption, approximate layout.

## Roadmap (in order)

1. ~~Embedding + attention / Transformer block~~ — done in v0.2
   (byte-BPE tokenizer + tiny GPT, `train-text` / `generate` / `chat`)
2. ~~Conv2d for image models~~ — done in v0.3
   (small CNN, PGM/PPM folder-per-class, `train-image` / `predict-image` /
   `demo-image`)
3. ~~File picker; SQL direct reader; PDF import pipeline~~ — done in v0.4
   (app CSV/model file picking, SQLite `train`/`tables`, PDF
   `extract-pdf` + `train-text --data file.pdf`).
   ~~PNG image support; app save-model-to-file~~ — done in v0.5.
   ~~Rust core FFI inside the Flutter app (Bot predict, Dart fallback);
   GGUF model files~~ — done in v0.6. Text model in app is next.
4. ~~Telegram/web bot wrapper~~ — done in v0.7 (`serve` web chat +
   `telegram` bot; also JPEG decoder, GGUF Q8_0 quantization, app
   Save-GGUF via FFI).
   ~~KV cache; Q&A loss masking; progressive JPEG + EXIF; GGUF Q4_0;
   text Q&A in app Bot page via FFI~~ — done in v0.8
   (`train-text --mask-prompt` default true for Q&A JSONL: loss on
   answer tokens only; Bot page picks a .gguf text model and chats
   when the Rust library is bundled, clear fallback otherwise).
5. ~~App text Q&A training; doctor/bench; LR schedules + clipping +
   early stopping + resume; ONNX export (MLP)~~ — done in v0.9
6. GPU backend, f16/mixed precision, safetensors export,
   onnxruntime CI validation
7. GUI wrapper for the CLI; iOS app

## Repo layout

```text
src/            Rust engine library (incl. ffi.rs C ABI, gguf.rs) + CLI
scripts/        build-ffi.sh — native library for the Flutter app
tests/          gradient checks, training, formats, CLI end-to-end
examples/       sample.csv / sample.jsonl / sample.txt / qa.jsonl — try the CLI immediately
app/            Flutter app (Train page + Bot page), assets/sample_model.json
.github/        CI matrix (Windows/macOS/Linux + Flutter + Android), releases
```

## License

MIT — Copyright (c) 2026 Arkar Yan. See [LICENSE](LICENSE).
