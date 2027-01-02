# Mm AI Train Engine — Flutter app

Two pages, one codebase (Android / Windows / macOS / Linux; iOS
simulator build verified in CI, first green run #316;
physical device still unverified). Pub
dependencies: `file_picker` and `ffi` (pinned in `pubspec.yaml`).

- **Train page** — paste CSV (or load the bundled sample), pick label
  column / task / custom class names or output name / hidden units /
  epochs / learning rate, and really train on-device (pure Dart MLP + Adam
  in `lib/trainer.dart`) with live loss/accuracy. Then **Use in Bot** or
  **Export model JSON**.
- **Bot page** — chat with the active model (bundled sample, imported JSON,
  or just-trained): it asks each feature by name and replies with the class
  name + probability bars, or the named regression value.

Exported JSON is the same format as the Rust CLI (`mm-ai-train`), so models
move freely between app and CLI. Flow: Train → Export → Bot.

App version 1.29.0+33 (engine 3.2.0). The app bar also opens:

- **Model library** — models saved on this device (name, kind,
  format, size, date) with search (name/kind/format), kind filter
  chips, sort (newest / name / largest), rename, delete and
  **Use in Bot** (search/filter/sort since v3.2, docs ch. 33). "Save to
  library" on the Train page adds a trained model, and saving a JSON/GGUF
  file from Train adds it too. Storage is the app documents directory
  (first-party MethodChannel on Android/macOS, environment fallback on
  Windows/Linux — see `lib/library.dart`); no `path_provider` dependency.
- **Settings** — theme System/Light/Dark (persisted on device) and About
  with the app version and the Rust engine version when the native
  library is present in the install.

```sh
flutter pub get
flutter run
flutter analyze && flutter test
```

Rust core FFI, file picker, and SQL/PDF import are in. iOS: the
Rust engine static-links via the Runner "Stage Rust engine (iOS)"
script phase + `-force_load`, and Dart looks symbols up in the
process image (`DynamicLibrary.process()`); without a staged
library a stub links instead and the pure-Dart fallback runs.
iOS simulator-verified in CI (first green run #316, required
since v2.9); physical device still unverified. macOS: Podfile
committed in v3.0, debug CI job first green on CI run #348
(mask removed in v3.1, now required). Desktop app bundles
(Linux / Windows / macOS universal, Rust engine inside) ship
in every GitHub Release since v3.1 — see
`docs/en/30-desktop-release-bundles.md` (v3.1.1 release
listing SIGPIPE fix: `docs/en/31-release-sigpipe-fix.md`;
v3.1.2 Windows runner pin: `docs/en/32-windows-runner-pin.md`;
v3.2 library search + Podfile.lock freshness gate:
`docs/en/33-library-search-podfile-lock.md`).
