# Mm AI Train Engine — Flutter app

Two pages, one codebase (Android / Windows / macOS / Linux), zero external
pub dependencies:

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

```sh
flutter pub get
flutter run
flutter analyze && flutter test
```

Roadmap: Rust core FFI in-app, file picker, SQL/PDF import, iOS.
