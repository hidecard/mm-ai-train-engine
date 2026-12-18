# Flutter app

[Docs index](../README.md) · [မြန်မာ](../my/07-flutter-app.md)

One Flutter codebase for Android / Windows / macOS / Linux, in `app/`.
Light/dark follows the system; phones get a bottom navigation bar,
desktop/wide windows a navigation rail; switching pages keeps state.
Training really runs on-device — no account, no API key, offline.

## Train page

Three modes:

- **Tabular (CSV)** — pick a CSV file from device storage, load the
  bundled sample, or paste CSV text. Preview rows/columns, pick the
  label column, task (classification/regression), custom class names
  or output name, hidden units, epochs and learning rate. Training
  runs on-device (pure Dart MLP + Adam) with live epoch loss/accuracy
  and a loss sparkline, plus a Stop button. App regression training is
  single-output (the CLI supports multi-output).
- **Text Q&A** — paste or pick a `.jsonl`/`.txt` file, or load the
  bundled sample Q&A, and train a tiny GPT on-device through the Rust
  FFI engine (in an isolate, so the UI stays live; data ≤ 256 KB,
  epochs ≤ 200, small-model clamps). This mode needs the bundled Rust
  library; without it the page shows a clear Myanmar + English
  fallback instead of pretending — there is no fake Dart GPT.
- **Image** — name 2+ classes, pick multiple PNG/JPEG/PGM/PPM images
  per class, and train a tiny CNN on-device through the Rust FFI
  engine (isolate; caps: ≤ 500 images, ≤ 16 MB decoded, input
  16/24/32× grayscale squares — colour and aspect ratio are not
  kept). Needs the bundled Rust library; without it the page
  explains in Myanmar + English — there is no fake Dart CNN.

After training: **Use in Bot**, **Export model JSON** (copy to
clipboard), **Save model JSON file**, or **Save GGUF file** (via the
Rust FFI engine when bundled, with a clear message and JSON fallback
otherwise).

## Bot page

Chat bubbles; the bot greets in Myanmar + English and shows the active
model, task and classes.

- For a tabular model it asks each feature by name, one by one
  (validates numbers, re-asks on bad input), then answers with the
  class name + probability bars, or the named regression value.
- For a text model, pick a `.gguf` text model file and chat with it
  through the Rust engine when the native library is bundled (clear
  fallback otherwise).
- For an image model, pick a `.gguf` image model (or Use in Bot from
  Train / the library), then pick an image to predict — the answer
  shows per-class probability bars.
- Import your own model by picking a file or pasting model JSON.

## Model library and settings

Trained and imported models are kept in the app's model library, so a
model you trained earlier can be reopened in the Bot page, exported or
saved to a file again without retraining. Settings cover the app's
own preferences (for example which engine is active and how models
are stored); they never change a model's weights — a model file
exported from the app behaves identically in the CLI.

## Rust engine inside the app (optional)

The Bot page predicts through the Rust core via `dart:ffi` when the
native library (`libmm_ai_train_engine.so` / `.dylib` / `.dll`) is
bundled, and shows a **Rust engine** chip with its version. If the
library is missing or fails to load, it shows **Dart engine** and
everything keeps working on the pure-Dart engine. FFI is an
enhancement, never a single point of failure. App CSV training is
pure Dart; app text Q&A training runs in the Rust core and needs the
library.

## Models move between app and CLI

The exported JSON is the same format as the Rust CLI, both ways: a
model trained in the app loads with `mm-ai-train bot --model
app-model.json`, and a CLI-trained model imports into the app.

## Build it yourself

```sh
cd app
flutter pub get
flutter run            # or: flutter build apk / windows / macos / linux
flutter analyze && flutter test
```

The native library is built with `scripts/build-ffi.sh android|desktop`
(Android needs `cargo-ndk` + the NDK; the `.so` files land in
`app/android/app/src/main/jniLibs/<abi>/` and are packaged into the
APK). The library is pure Rust — its `NEEDED` entries are only
libc/libdl/libm, never `libc++_shared.so`.

Release APKs are debug-signed until the owner creates a keystore —
the signing wiring is ready (`app/android/key.properties`, see
[10-signing.md](10-signing.md)) and falls back to debug signing when
absent. Android shows the usual "install from unknown source"
prompt; verify the download against `SHA256SUMS` on the release
page. Desktop builds bundle the Rust library when it is staged in
`app/native/<platform>/` (CI/release do this); without it the app
still runs on the Dart engine.
