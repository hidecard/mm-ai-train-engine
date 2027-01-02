# Mm AI Train Engine — Documentation

Free, offline AI training engine written from scratch in pure Rust
(std only, zero external crates), plus a Flutter app. No API key, no
account, no network needed for training or prediction.

**Engine v3.3.0 · App 1.30.0**

## English

1. [Getting started](en/01-getting-started.md) — download, build, first model, `doctor` / `bench`
2. [Tabular models: CSV / JSONL / SQLite](en/02-tabular.md) — `train`, `predict`, `inspect`, schedules, resume
3. [Text models: tiny GPT](en/03-text-gpt.md) — `train-text`, `chat`, `generate`, PDF input
4. [Image models: small CNN](en/04-image-cnn.md) — `train-image`, `predict-image`, PNG/JPEG/PGM/PPM
5. [Model formats: GGUF, quantization, ONNX](en/05-model-formats.md) — `export`, Q8_0 / Q4_0, honest limits
6. [Bots: terminal, web, Telegram](en/06-bots.md) — `bot`, `serve`, `telegram`
7. [Flutter app](en/07-flutter-app.md) — Train page, Bot page, model library, settings
8. [Rust API and FFI](en/08-rust-api-ffi.md) — use the engine as a library, C ABI `mmte_*`
9. [GGUF and llama.cpp compatibility](en/09-llama-gguf.md) — train a native `llama`-architecture model (`--arch llama`), and why mmte-gpt models cannot convert
10. [Android release signing](en/10-signing.md) — keystore, `key.properties`, signed APK/AAB, backup, Play + CI notes
11. [Audio models: log-mel classifier](en/11-audio.md) — `train-audio`, `predict-audio`, WAV/FLAC folder-per-class
12. [Forecast models: time series](en/12-forecast.md) — `train-forecast` (MLP/GRU), `predict-forecast`, naive baseline
13. [WASM demo, resume, tied embeddings, iOS](en/13-wasm-resume-ios.md) — browser demo, `--resume`/`--checkpoint-out`, `--tied-embeddings`, iOS scaffold status
14. [GRU forecast, FLAC, Pages, icons, crates.io](en/14-gru-flac-pages.md) — `--model gru`, `.flac` audio, GitHub Pages demo, app icon, publish readiness
15. [Tune search, multivariate forecast, image augmentation](en/15-tune-multivariate-augment.md) — `tune` grid/random, `--columns/--target` forecast, `train-image --augment`
16. [Audio augmentation, cross-validation, ensembles](en/16-audio-augment-cv-ensemble.md) — `train-audio --augment`, `cv`, `train --ensemble`
17. [Ensembles everywhere, text augmentation, explain](en/17-ensemble-everywhere-explain.md) — ensemble bot/serve/telegram/app, export quantize, ONNX first-member warning, `train-text --augment`, `explain`
18. [Evaluate, prune, ensemble library routing](en/18-evaluate-prune.md) — `evaluate` metrics + drift vs reference, `prune` magnitude pruning + fine-tune, library ensemble kind/Bot/explain
19. [Calibration, distillation, active learning](en/19-calibration-distill-active.md) — Brier/PR AUC/calibration ECE, `distill` ensemble→MLP, `active` + `predict --uncertainty`
20. [Forecast intervals, future exogenous inputs, app Evaluate](en/20-forecast-intervals-exog-evaluate.md) — `--interval 80|90|95` split-conformal ranges, `--future-exog`/`--future-data`, Train-page Evaluate button
21. [GRU future exogenous, held-out Evaluate, sampling controls, UI polish](en/21-gru-exog-heldout-sampling-ui.md) — GRU `--future-exog`, held-out CSV evaluate + drift view, `--top-p`/`--repetition-penalty`, Train/Bot polish
22. [Community files, iOS FFI linking, WASM intervals + evaluate](en/22-community-ios-wasm-intervals.md) — CONTRIBUTING/CoC/SECURITY/templates/Discussions prep, iOS static-link wiring, WASM forecast intervals + Evaluate block, CI `wasm`/`ios` jobs
23. [iOS CI hardening, community launch prep, crates.io readiness](en/23-ios-ci-community-crates.md) — debug-dylib-proof symbol check, committed Podfile + full-symbol stub, good-first-issue/Discussions drafts, `cargo publish --dry-run` verified (not published), app About Docs row
24. [iOS CI default-Xcode fix, post-ready community pack, version sweep](en/24-ios-default-xcode-community-post-ready.md) — non-fatal diagnostics, no Xcode-select script, Discussions welcome + good-first-issues refreshed to v2.5.0/24 chapters (files only, nothing posted), app About 24 chapters
25. [iOS arm64-simulator target fix, missing-labels prep, version sweep](en/25-ios-arm64-simulator-labels.md) — rust-std `aarch64-apple-ios` + `aarch64-apple-ios-sim` only (no x86_64 simulator slice), canonical labels list + label-sweep gate (files only, nothing created), app About 25 chapters
26. [iOS CI script invocation fix, version sweep](en/26-ios-ci-script-invocation.md) — `bash scripts/build-ios-ffi.sh` everywhere (CI/release/docs), gate forbids `./scripts` + bare `scripts/*.sh` in workflows, app About 26 chapters
27. [iOS CI late-failure hardening, version sweep](en/27-ios-ci-late-failure-hardening.md) — EXCLUDED_ARCHS x86_64 simulator excluded everywhere, explicit verbose pod install + Podfile.lock handling, split named steps + failure summary, app About 27 chapters
28. [iOS CI first green, continue-on-error removed, version sweep](en/28-ios-ci-first-green.md) — first green CI run #316 (arm64 simulator build + nm check), job-level continue-on-error removed so iOS now gates CI, simulator-verified only (device not), app About 28 chapters
29. [Apple Podfile + release audit, macOS CI, version sweep](en/29-apple-podfile-release-audit.md) — committed macOS Podfile (10.15) + Pods xcconfig includes, Podfile.lock handling prep for iOS+macOS (generate/upload, then --deployment), macOS debug CI job (masked until first green), release macOS runner pinned macos-26 (CLI only, no Apple app yet), app About 29 chapters
30. [Desktop release bundles, macOS CI first green, version sweep](en/30-desktop-release-bundles.md) — Linux/Windows/macOS-universal app bundles in every release (fat Rust dylib, exact 7-asset gate, SHA256SUMS over all), macOS CI mask removed after first green CI run #348, app About 30 chapters
31. [Release listing SIGPIPE fix, version sweep](en/31-release-sigpipe-fix.md) — tar/zip bundle listings redirect to a temp file before head (no SIGPIPE/BrokenPipe false failure under pipefail), gate forbids listing|head, app About 31 chapters
32. [Windows desktop runner pin, version sweep](en/32-windows-runner-pin.md) — desktop-windows pinned to windows-2022 (windows-latest Visual Studio broke the pinned Flutter build), gate requires the pin in that job, app About 32 chapters
33. [Library search/filter/sort, Podfile.lock freshness gate, version sweep](en/33-library-search-podfile-lock.md) — library search (name/kind/format) + kind chips + sort (newest/name/largest), committed Podfile.lock must match its Podfile SHA-1 (stale/hand-written lock fails on Linux; real locks still come from the CI artifact), app About 34 chapters
34. [Library duplicate](en/34-library-duplicate.md) — duplicate a saved model (independent copy, companion included), app About 34 chapters
34. [Library duplicate နှင့် version sweep](my/34-library-duplicate.md) — သိမ်းထားသော model ကို ပွားပါ (သီးခြား copy, companion ပါ), app About 34 chapters

## မြန်မာ

1. [စတင်အသုံးပြုခြင်း](my/01-getting-started.md) — download, build, ပထမဆုံး model, `doctor` / `bench`
2. [ဇယားဒေတာ model များ — CSV / JSONL / SQLite](my/02-tabular.md) — `train`, `predict`, `inspect`, schedule, resume
3. [Text model များ — tiny GPT](my/03-text-gpt.md) — `train-text`, `chat`, `generate`, PDF ထည့်ခြင်း
4. [Image model များ — small CNN](my/04-image-cnn.md) — `train-image`, `predict-image`, PNG/JPEG/PGM/PPM
5. [Model format များ — GGUF, quantization, ONNX](my/05-model-formats.md) — `export`, Q8_0 / Q4_0, ကန့်သတ်ချက်များ
6. [Bot များ — terminal, web, Telegram](my/06-bots.md) — `bot`, `serve`, `telegram`
7. [Flutter app](my/07-flutter-app.md) — Train page, Bot page, model library, settings
8. [Rust API နှင့် FFI](my/08-rust-api-ffi.md) — engine ကို library အနေနဲ့ သုံးခြင်း, C ABI `mmte_*`
9. [GGUF နှင့် llama.cpp ကိုက်ညီမှု](my/09-llama-gguf.md) — native `llama`-architecture model train လုပ်နည်း (`--arch llama`) နှင့် mmte-gpt model များ ဘာကြောင့် ပြောင်း၍မရသနည်း
10. [Android release signing](my/10-signing.md) — keystore, `key.properties`, signed APK/AAB, backup, Play + CI မှတ်ချက်
11. [Audio model များ — log-mel classifier](my/11-audio.md) — `train-audio`, `predict-audio`, WAV folder-per-class
12. [Forecast model များ — time series](my/12-forecast.md) — `train-forecast`, `predict-forecast`, naive baseline
13. [WASM demo, resume, tied embeddings, iOS](my/13-wasm-resume-ios.md) — browser demo, `--resume`, iOS အခြေအနေ
14. [GRU forecast, FLAC, Pages, icon, crates.io](my/14-gru-flac-pages.md) — `--model gru`, `.flac`, Pages demo
15. [Tune search, multivariate forecast, image augmentation](my/15-tune-multivariate-augment.md) — `tune` grid/random, `--columns/--target` forecast, `train-image --augment`
16. [Audio augmentation, cross-validation, ensemble](my/16-audio-augment-cv-ensemble.md) — `train-audio --augment`, `cv`, `train --ensemble`
17. [Ensemble နေရာတိုင်းမှာ၊ text augmentation နှင့် explain](my/17-ensemble-everywhere-explain.md) — ensemble bot/serve/telegram/app, export quantize, ONNX first-member သတိ, `train-text --augment`, `explain`
18. [Evaluate, prune နှင့် ensemble library routing](my/18-evaluate-prune.md) — `evaluate` metric + reference နဲ့ drift, `prune` magnitude pruning + fine-tune, library ensemble kind/Bot/explain
19. [Calibration, distillation နှင့် active learning](my/19-calibration-distill-active.md) — Brier/PR AUC/calibration ECE, `distill`, `active` + `predict --uncertainty`
20. [Forecast interval, future exogenous input နှင့် app Evaluate](my/20-forecast-intervals-exog-evaluate.md) — `--interval 80|90|95` split-conformal အပိုင်းအခြား၊ `--future-exog`/`--future-data`၊ Train page Evaluate ခလုတ်
21. [GRU future exogenous, held-out Evaluate, sampling control နှင့် UI polish](my/21-gru-exog-heldout-sampling-ui.md) — GRU `--future-exog`, held-out CSV evaluate + drift view, `--top-p`/`--repetition-penalty`, Train/Bot polish
22. [Community file များ၊ iOS FFI linking နှင့် WASM interval + Evaluate](my/22-community-ios-wasm-intervals.md) — CONTRIBUTING/CoC/SECURITY/template/Discussions ပြင်ဆင်မှု, iOS static-link wiring, WASM forecast interval + Evaluate block, CI `wasm`/`ios` job များ
23. [iOS CI ပြင်ဆင်မှု၊ community launch နှင့် crates.io](my/23-ios-ci-community-crates.md) — debug-dylib-proof symbol check, Podfile commit + full-symbol stub, good-first-issue/Discussions draft များ, `cargo publish --dry-run` စစ်ပြီး (publish မလုပ်ရသေး), app About Docs row
24. [iOS CI default-Xcode ပြင်ဆင်မှု၊ post-ready community pack နှင့် version sweep](my/24-ios-default-xcode-community-post-ready.md) — non-fatal diagnostics, Xcode-select script မရှိ, Discussions welcome + good-first-issues ကို v2.5.0/24 chapters သို့ refresh (file များသာ, ဘာမှ post မလုပ်ရသေး), app About 24 chapters
25. [iOS arm64-simulator target ပြင်ဆင်မှု၊ missing-labels ပြင်ဆင်မှုနှင့် version sweep](my/25-ios-arm64-simulator-labels.md) — rust-std `aarch64-apple-ios` + `aarch64-apple-ios-sim` သာ (x86_64 simulator slice မရှိ), canonical labels စာရင်း + label-sweep gate (file များသာ, ဘာမှ မဆောက်ရသေး), app About 25 chapters
26. [iOS CI script invocation ပြင်ဆင်မှုနှင့် version sweep](my/26-ios-ci-script-invocation.md) — နေရာတိုင်းမှာ `bash scripts/build-ios-ffi.sh` (CI/release/docs), workflow များထဲမှာ `./scripts` နဲ့ bare `scripts/*.sh` ကို gate က တားတယ်, app About 26 chapters
27. [iOS CI late-failure hardening နှင့် version sweep](my/27-ios-ci-late-failure-hardening.md) — EXCLUDED_ARCHS ဖြင့် x86_64 simulator slice ကို နေရာတိုင်း ဖယ်ထားတယ်, explicit verbose pod install + Podfile.lock handling, split named step များနှင့် failure summary, app About 27 chapters
28. [iOS CI first green, continue-on-error ဖြုတ်ပြီး version sweep](my/28-ios-ci-first-green.md) — ပထမဆုံး green CI run #316 (arm64 simulator build + nm check), job-level continue-on-error ဖြုတ်လိုက်လို့ iOS က CI ကို gate လုပ်ပြီ, simulator သာ verified (device မဟုတ်), app About 28 chapters
29. [Apple Podfile + release audit, macOS CI, version sweep](my/29-apple-podfile-release-audit.md) — macOS Podfile (10.15) commit + Pods xcconfig include များ, iOS+macOS အတွက် Podfile.lock handling prep (generate/upload, ပြီးရင် --deployment), macOS debug CI job (ပထမဆုံး green မရမချင်း masked), release macOS runner ကို macos-26 pin (CLI သာ, Apple app မပါသေး), app About 29 chapters
30. [Desktop release bundle များ, macOS CI first green, version sweep](my/30-desktop-release-bundles.md) — release တိုင်းမှာ Linux/Windows/macOS-universal app bundle များ (fat Rust dylib, exact 7-asset gate, SHA256SUMS အကုန်ပါ), macOS CI first green run #348 ပြီးနောက် mask ဖြုတ်, app About 30 chapters
31. [Release listing SIGPIPE ပြင်ဆင်မှုနှင့် version sweep](my/31-release-sigpipe-fix.md) — tar/zip bundle listing များကို head မလုပ်ခင် temp file သို့ redirect (pipefail အောက်မှာ SIGPIPE/BrokenPipe false failure မရှိ), gate က listing|head ကို တား, app About 31 chapters
32. [Windows desktop runner pin နှင့် version sweep](my/32-windows-runner-pin.md) — desktop-windows ကို windows-2022 သို့ pin (windows-latest ရဲ့ Visual Studio က pinned Flutter build ကို ဖျက်ခဲ့တယ်), gate က အဲဒီ job ထဲမှာ pin ကို လိုအပ်, app About 32 chapters
33. [Library search/filter/sort, Podfile.lock freshness gate နှင့် version sweep](my/33-library-search-podfile-lock.md) — library search (နာမည်/kind/format) + kind chips + sort (newest/name/largest), committed Podfile.lock က Podfile SHA-1 နဲ့ ကိုက်ရမယ် (stale/လက်ရေး lock က Linux မှာတင် fail; တကယ့် lock က CI artifact ကပဲ လာရမယ်), app About 34 chapters
34. [Library duplicate](en/34-library-duplicate.md) — duplicate a saved model (independent copy, companion included), app About 34 chapters
34. [Library duplicate နှင့် version sweep](my/34-library-duplicate.md) — သိမ်းထားသော model ကို ပွားပါ (သီးခြား copy, companion ပါ), app About 34 chapters

## Other

- [README](../README.md) — overview and quickstart
- [CHANGELOG](../CHANGELOG.md) — release history v0.1.0 → v3.3.0
- `mm-ai-train --help` and `mm-ai-train <command> --help` — the CLI's own
  help (English + Myanmar) is always the most exact flag reference.
