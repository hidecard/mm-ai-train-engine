# Mm AI Train Engine — Documentation

Free, offline AI training engine written from scratch in pure Rust
(std only, zero external crates), plus a Flutter app. No API key, no
account, no network needed for training or prediction.

**Engine v1.0.0 · App 1.7.0**

## English

1. [Getting started](en/01-getting-started.md) — download, build, first model, `doctor` / `bench`
2. [Tabular models: CSV / JSONL / SQLite](en/02-tabular.md) — `train`, `predict`, `inspect`, schedules, resume
3. [Text models: tiny GPT](en/03-text-gpt.md) — `train-text`, `chat`, `generate`, PDF input
4. [Image models: small CNN](en/04-image-cnn.md) — `train-image`, `predict-image`, PNG/JPEG/PGM/PPM
5. [Model formats: GGUF, quantization, ONNX](en/05-model-formats.md) — `export`, Q8_0 / Q4_0, honest limits
6. [Bots: terminal, web, Telegram](en/06-bots.md) — `bot`, `serve`, `telegram`
7. [Flutter app](en/07-flutter-app.md) — Train page, Bot page, model library, settings
8. [Rust API and FFI](en/08-rust-api-ffi.md) — use the engine as a library, C ABI `mmte_*`

## မြန်မာ

1. [စတင်အသုံးပြုခြင်း](my/01-getting-started.md) — download, build, ပထမဆုံး model, `doctor` / `bench`
2. [ဇယားဒေတာ model များ — CSV / JSONL / SQLite](my/02-tabular.md) — `train`, `predict`, `inspect`, schedule, resume
3. [Text model များ — tiny GPT](my/03-text-gpt.md) — `train-text`, `chat`, `generate`, PDF ထည့်ခြင်း
4. [Image model များ — small CNN](my/04-image-cnn.md) — `train-image`, `predict-image`, PNG/JPEG/PGM/PPM
5. [Model format များ — GGUF, quantization, ONNX](my/05-model-formats.md) — `export`, Q8_0 / Q4_0, ကန့်သတ်ချက်များ
6. [Bot များ — terminal, web, Telegram](my/06-bots.md) — `bot`, `serve`, `telegram`
7. [Flutter app](my/07-flutter-app.md) — Train page, Bot page, model library, settings
8. [Rust API နှင့် FFI](my/08-rust-api-ffi.md) — engine ကို library အနေနဲ့ သုံးခြင်း, C ABI `mmte_*`

## Other

- [README](../README.md) — overview and quickstart
- [CHANGELOG](../CHANGELOG.md) — release history v0.1.0 → v1.0.0
- `mm-ai-train --help` and `mm-ai-train <command> --help` — the CLI's own
  help (English + Myanmar) is always the most exact flag reference.
