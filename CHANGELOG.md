# Changelog

All notable changes to Mm AI Train Engine. Engine versions are the CLI /
Rust library (`mm-ai-train`); the Flutter app has its own version number,
noted where it changed.

## v3.1.2 — 2027-01-02

Windows desktop runner pin, full version sweep.
Engine 3.1.2, app 1.28.2.

- `release.yml` `desktop-windows` job pinned to
  `windows-2022` instead of floating on `windows-latest`.
  The floating image's Visual Studio no longer matches what
  the pinned Flutter 3.35.7 Windows/CMake build expects
  (VS16 failure on the v3.1.1 release run), so the Windows
  app bundle job failed before packaging. `windows-2022` is
  the known-good image for this toolchain — the same
  pin-don't-float rule as `macos-26` (v3.0). Only that job
  is pinned: the Rust CLI matrix entry and `ci.yml` stay on
  `windows-latest` (no Visual Studio/CMake there).
  `scripts/check-ffi-symbols.py` gate-checks it scoped to
  the `desktop-windows` job block: `runs-on: windows-2022`
  required, `windows-latest` forbidden in that job
  (negative-tested). No asset names, jobs, or publish gate
  changed — still the exact 7 assets + `SHA256SUMS` from
  v3.1 (chapter 30), with the v3.1.1 listing fix (ch. 31).
- Version sweep: engine 3.1.2 / app 1.28.2+32 / docs 32
  chapters across Cargo, pubspec, About, README + docs
  index, app README, SUPPORT, bug/Q&A templates, labels
  list, community pack. Historical chapters/changelog
  entries keep their own versions.
- App 1.28.2+32: About Docs row says 32 chapters;
  widget-tested phone/desktop x light/dark
  (`app/test/v312_about_docs_test.dart`).
- Docs EN+MY 32-windows-runner-pin.

## v3.1.1 — 2027-01-02

Release listing SIGPIPE fix, full version sweep.
Engine 3.1.1, app 1.28.1.

- `release.yml` desktop bundle listings no longer pipe into
  `head`. The Linux step ran `tar -tzf ... | head -20` and
  the Windows step `python -m zipfile -l ... | head -20`,
  both under `set -euo pipefail`: once a bundle listing
  outgrows the pipe buffer, `head` exits after 20 lines and
  the producer dies — tar with SIGPIPE (exit 141), zipfile
  with `BrokenPipeError` (exit 1) — so pipefail fails the
  release job even though the archive itself is fine
  (reproduced locally with a 5,000-entry archive: old form
  exits 141 / 1, new form exits 0). Both listings now
  redirect to a temp file first
  (`/tmp/linux-bundle-listing.txt`,
  `/tmp/windows-bundle-listing.txt`), then `head -20` reads
  the file — same preview in the log, no pipe to break.
  `scripts/check-ffi-symbols.py` gate-checks it: the
  listing|head form is forbidden in `release.yml` and both
  redirect forms are required (negative-tested). No asset
  names, jobs, or publish gate changed — still the exact
  7 assets + `SHA256SUMS` from v3.1 (chapter 30).
- Version sweep: engine 3.1.1 / app 1.28.1+31 / docs 31
  chapters across Cargo, pubspec, About, README + docs
  index, app README, SUPPORT, bug/Q&A templates, labels
  list, community pack. Historical chapters/changelog
  entries keep their own versions.
- App 1.28.1+31: About Docs row says 31 chapters;
  widget-tested phone/desktop x light/dark
  (`app/test/v311_about_docs_test.dart`).
- Docs EN+MY 31-release-sigpipe-fix.

## v3.1.0 — 2027-01-02

Desktop release bundles, macOS CI first green, full version sweep.
Engine 3.1.0, app 1.28.0.

- Release asset gap fixed: v3.0 shipped only the 3 CLI archives +
  Android APK — desktop app users had no bundle to download.
  Audit vs v2.9: the bundles were never in `release.yml`, not
  dropped. New `desktop-linux` / `desktop-windows` /
  `desktop-macos` release jobs build the Flutter app bundles
  (`mm-ai-train-app-linux-x64.tar.gz`,
  `mm-ai-train-app-windows-x64.zip`,
  `mm-ai-train-app-macos-universal.zip`) with the Rust engine
  staged into each (Linux `bundle/lib/*.so`, Windows DLL beside
  the exe, macOS fat arm64+x86_64 dylib in `Contents/Frameworks/`,
  nm-verified, `ditto`-zipped; unsigned — Gatekeeper warns,
  Developer ID signing/notarization stay owner-gated). Each job
  verifies executable + release AOT + bundled Rust library before
  packaging, so a bundle cannot silently degrade to the Dart
  fallback. Publish needs all five build jobs and gates on the
  exact 7-asset set (missing or extra fails with a diff) before
  `SHA256SUMS` is written over every asset and verified with
  `sha256sum -c`; uploads use `if-no-files-found: error`, no
  `continue-on-error` anywhere in `release.yml`.
  `scripts/build-ffi.sh desktop` now stages Linux/Windows too.
  `check-ffi-symbols.py` gate-checks the jobs, asset names in
  build+gate+checksums, staging, fat dylib, publish order
  (negative-tested).
- macOS CI: **first green was CI run #348** (committed Podfile,
  explicit pod install, staged cdylib, debug build, bundled-dylib
  nm check on a real macOS runner). Job-level `continue-on-error`
  removed — macOS now gates CI like iOS (first green #316, v2.9);
  gate forbids any job-level mask in `ci.yml` (negative-tested).
  CI macOS stays debug/arm64; universal Release is the release
  job above.
- Community pack refreshed to v3.1.0/30 chapters (welcome, seed
  announcement rewritten for desktop bundles, owner checklist) —
  files only, nothing posted/created.
- Version sweep: engine 3.1.0 / app 1.28.0+30 / docs 30 chapters
  across Cargo, pubspec, About, README (Download now lists all 7
  assets) + docs index, app README, SUPPORT, bug/Q&A templates,
  labels list, community pack. Historical chapters/changelog
  keep their own versions.
- App 1.28.0+30: About Docs row says 30 chapters, new Downloads
  row names the desktop bundles; widget-tested phone/desktop x
  light/dark (`app/test/v31_about_docs_test.dart`).
- Docs EN+MY 30-desktop-release-bundles.

## v3.0.0 — 2027-01-01

Apple Podfile + release audit, macOS CI, full version sweep.
Engine 3.0.0, app 1.27.0.

- macOS Podfile gap closed (files): `app/macos/Podfile`
  committed from the Flutter 3.35.7 template (platform 10.15 =
  `MACOSX_DEPLOYMENT_TARGET` in all 3 project configs,
  `flutter_macos_podfile_setup` /
  `flutter_install_all_macos_pods`, post_install 10.15 floor for
  pods), Pods xcconfig includes pre-committed in
  `Flutter-Debug/Release.xcconfig` so a first Mac build does not
  mutate the tree. New `macos` CI job (pinned `macos-26`, debug
  only) mirrors iOS: explicit verbose `pod install` with
  Podfile.lock handling, staged Rust cdylib, verbose
  `flutter build macos --debug`, nm check on the bundled dylib,
  failure summary + log/lock artifact. Job-level
  `continue-on-error` until its first green (same rule iOS had
  until CI run #316; iOS itself is required + green, CI #330).
  Release/universal macOS stays unproven (single-arch staged
  dylib); the Embed phase now verifies staged archs cover
  `$ARCHS` via `lipo` and fails loudly instead of silently
  degrading, and `build-ffi.sh desktop` stages to
  `app/native/macos/` where the Embed phase reads it.
- Podfile.lock handling prep (iOS + macOS): no lock committed
  or faked yet (checksums need a Mac). Both `.gitignore`s
  explicitly un-ignore `!Podfile.lock`; both CI jobs generate/
  print/upload a missing lock and switch to
  `pod install --deployment` once one is committed from the
  artifact; the gate validates any committed lock is a real
  CocoaPods lock and fails on a placeholder (negative-tested).
- Release Apple gap audit: `release.yml` macOS CLI pinned to
  `macos-26` (was floating `macos-latest`; CI rust matrix
  pinned too), binary asserted arm64 as the archive name
  promises, build jobs time out at 60m. No Apple app ships in
  releases yet, honestly: macOS debug CI green first, then
  universal/fat dylib, then owner signing/notarization; iOS
  device/TestFlight/App Store likewise owner-gated. Gate
  forbids floating macOS runners and CI macOS `--release`
  until then.
- Community pack refreshed to v3.0.0/29 chapters (welcome,
  seed announcement, owner checklist; stale iOS status lines
  corrected to simulator-verified) — files only, nothing
  posted/created.
- Version sweep: engine 3.0.0 / app 1.27.0+29 / docs 29
  chapters across Cargo, pubspec, About, README + docs index,
  app README, SUPPORT, bug/Q&A templates, labels list,
  community pack. Historical chapters/changelog keep their
  own versions.
- App 1.27.0+29: About Docs row says 29 chapters; widget-tested
  phone/desktop x light/dark (`app/test/v30_about_docs_test.dart`).
- Docs EN+MY 29-apple-podfile-release-audit.

## v2.9.0 — 2027-01-01

iOS CI first green + full version sweep.
Engine 2.9.0, app 1.26.0.

- iOS CI: **first green was CI run #316** — the v2.8 hardening
  got the whole `ios` job through on the pinned `macos-26`
  runner (Rust device+simulator static libraries staged and
  arch-verified, explicit verbose `pod install`,
  `flutter build ios --simulator --debug --no-codesign`, nm
  check confirming every `mmte_*` export linked into Runner).
  The job-level `continue-on-error` mask is **removed**: an iOS
  failure now fails the workflow. Only the two diagnostics
  steps (toolchain, resolved build settings) stay step-level
  non-fatal by design. `check-ffi-symbols.py` gate forbids the
  job-level flag coming back, requires exactly those two
  step-level ones and the CI #316 record (negative-tested).
  Chapter 23 EN+MY carries the v2.9 update note. Honest scope:
  **simulator-verified only** — physical device, signing,
  TestFlight and App Store are still unverified and not
  claimed; README/app README say so. No committed
  `Podfile.lock` yet (still generated/uploaded as artifact;
  `--deployment` takes over once committed).
- Community pack refreshed to v2.9.0/28 chapters (welcome,
  seed announcement, owner checklist) — files only, nothing
  posted/created.
- Version sweep: engine 2.9.0 / app 1.26.0+28 / docs 28
  chapters across Cargo, pubspec, About, README + docs index,
  app README, SUPPORT, bug/Q&A templates, labels list,
  community pack. Historical chapters/changelog keep their
  own versions.
- App 1.26.0+28: About Docs row says 28 chapters; widget-tested
  phone/desktop x light/dark (`app/test/v29_about_docs_test.dart`).
- Docs EN+MY 28-ios-ci-first-green.

## v2.8.0 — 2027-01-01

iOS CI late-failure hardening + full version sweep.
Engine 2.8.0, app 1.25.0.

- iOS CI: the `ios` job now runs ~4m25 before exit 1, deep in
  pod install / xcodebuild / link. Static audit ranked the
  likely late failures and hardened each: (1) no
  `EXCLUDED_ARCHS` anywhere — an x86_64 simulator slice cannot
  link the arm64-only Rust archive (`-force_load` dies in `ld`
  minutes in); now excluded in all 9 `project.pbxproj` configs
  (project/Runner/RunnerTests x Debug/Release/Profile) and
  every pod target (Podfile `post_install`), deployment target
  13.0 explicit in all 9 configs, and the stage script verifies
  staged archs vs `$ARCHS` via `lipo -archs`, naming the fix on
  mismatch (Linux-simulated). (2) `pod install` was implicit
  inside `flutter build` with no committed `Podfile.lock`; now
  an explicit verbose step before the build — `--deployment`
  when a lock exists, plain install generating it when not,
  lock printed + SHA-256 + uploaded in the `ios-build-log`
  artifact every run so it can be committed, then pinned.
  (3) Every stage is a split named step (pub get asserting
  `Generated.xcconfig`, pods, non-fatal resolved build
  settings, verbose build, nm check with `lipo -archs`,
  failure summary with error lines + log tails).
  `check-ffi-symbols.py` gate requires all of it
  (negative-tested). Honest limit: still **unverified on Apple
  hardware** until the `ios` job's first green
  (`continue-on-error` stays); commit the generated
  `Podfile.lock` from the artifact when it appears.
- Community pack refreshed to v2.8.0/27 chapters (welcome,
  seed announcement, owner checklist) — files only, nothing
  posted/created.
- Version sweep: engine 2.8.0 / app 1.25.0+27 / docs 27
  chapters across Cargo, pubspec, About, README + docs index,
  app README, SUPPORT, bug/Q&A templates, labels list,
  community pack. Historical chapters/changelog keep their
  own versions.
- App 1.25.0+27: About Docs row says 27 chapters; widget-tested
  phone/desktop x light/dark (`app/test/v28_about_docs_test.dart`).
- Docs EN+MY 27-ios-ci-late-failure-hardening.

## v2.7.0 — 2027-01-01

iOS CI script-invocation fix + full version sweep.
Engine 2.7.0, app 1.24.0.

- iOS CI: the `ios` job invoked the build script as a bare
  `scripts/build-ios-ffi.sh` (+ `verify`) — a PATH lookup, so
  the step fails command-not-found before any build; the
  dot-slash form would depend on the executable bit surviving
  checkout. Now `bash scripts/build-ios-ffi.sh` everywhere:
  `ci.yml` run lines, the script's usage header + error
  messages, the Xcode stage-script warning, docs ch. 22
  corrected + ch. 26. `release.yml` invokes no shell script
  today and is gate-covered so it cannot gain a broken form.
  `check-ffi-symbols.py` gate scans every workflow's code
  lines and fails on any `./scripts/...` or bare
  `scripts/<name>.sh` invocation, and requires the exact
  `bash scripts/build-ios-ffi.sh` (+ `verify`) run lines
  (negative-tested in both workflows). Honest limit: still
  **unverified on Apple hardware** until the `ios` job's first
  green (`continue-on-error` stays); `Podfile.lock` awaits a
  Mac; arm64-simulator-only targets (v2.6) unchanged.
- Community pack refreshed to v2.7.0/26 chapters (welcome,
  seed announcement, owner checklist) — files only, nothing
  posted/created.
- Version sweep: engine 2.7.0 / app 1.24.0+26 / docs 26
  chapters across Cargo, pubspec, About, README + docs index
  (README list also gains the missing ch. 25 entry), app
  README, SUPPORT, bug/Q&A templates, labels list, community
  pack. Historical chapters/changelog keep their own versions.
- App 1.24.0+26: About Docs row says 26 chapters; widget-tested
  phone/desktop × light/dark (`app/test/v27_about_docs_test.dart`).
- Docs EN+MY 26-ios-ci-script-invocation.

## v2.6.0 — 2026-12-31

iOS CI arm64-simulator rust-std target fix + missing-labels list
prep / issue-label sweep (files only) + full version sweep.
Engine 2.6.0, app 1.23.0.

- iOS CI: the rust-toolchain step named an x86_64 simulator
  rust-std target that cannot be installed on the arm64
  `macos-26` runner, failing before any build. Targets are now
  `aarch64-apple-ios` (device) + `aarch64-apple-ios-sim` (arm64
  simulator) only, everywhere: `ci.yml`,
  `scripts/build-ios-ffi.sh` (single `SIM_TARGET`; simulator
  archive is the arm64 slice, no lipo fat library, `verify`
  expects arm64 only), docs ch. 22 corrected + ch. 25.
  `check-ffi-symbols.py` gate fails if an x86_64 iOS target
  returns in CI/script. Honest limit: no Intel-Mac x86_64
  simulator slice is built; still **unverified on Apple
  hardware** until the `ios` job's first green (`continue-on-
  error` stays); `Podfile.lock` awaits a Mac.
- Missing-labels prep, **files only — nothing created/posted**:
  canonical label list `.github/labels.yml` + owner checklist
  `docs/community/labels.md` (7 labels: `bug`, `enhancement`,
  `documentation`, `translation`, `good first issue`,
  `help wanted`, `tests` — Issue 4 draft now uses `tests`) and
  `scripts/check-labels.py` sweep gate (every label referenced
  by issue templates + good-first drafts must be canonical;
  runs in the Linux `wasm` CI job). Owner still creates the
  labels in the GitHub web UI; missing labels are silently
  dropped until then.
- Community pack refreshed to v2.6.0/25 chapters (welcome,
  seed announcement, owner checklist pointing at labels.md).
- Version sweep: engine 2.6.0 / app 1.23.0+25 / docs 25
  chapters across Cargo, pubspec, About, README + docs index,
  app README, SUPPORT, bug/Q&A templates, community pack.
  Historical chapters/changelog keep their own versions.
- App 1.23.0+25: About Docs row says 25 chapters; widget-tested
  phone/desktop × light/dark (`app/test/v26_about_docs_test.dart`).
- Docs EN+MY 25-ios-arm64-simulator-labels.

## v2.5.0 — 2026-12-31

iOS CI default-Xcode simplification + post-ready community pack
(files only) + full version sweep. Engine 2.5.0, app 1.22.0.

- iOS CI: the post-v2.4 run failed ~15s in at the Xcode
  select/diagnostics step, before any build. Simplified robust:
  runner default Xcode only — no `xcode-select -s/--switch`, no
  newest-Xcode select script, no `DEVELOPER_DIR` override — and
  toolchain diagnostics are non-fatal (`continue-on-error` +
  `||` guard on every line, `flutter --version` guarded too;
  `flutter pub get` and the real build/symbol steps stay fatal
  with the failure log artifact). `check-ffi-symbols.py` gate
  now fails if a select/override/unguarded diagnostics returns.
  Still **unverified on Apple hardware** until the job's first
  green; `Podfile.lock` awaits a Mac.
- Community pack post-ready, **files only — nothing posted**:
  Discussions welcome + 8 good-first-issue drafts + owner
  checklist + seed posts refreshed to v2.5.0/24 chapters
  (drafts re-checked still-true against the tree); posting/
  pinning/labels remain owner web-UI steps after push/release.
- Version sweep: engine 2.5.0 / app 1.22.0+24 / docs 24 chapters
  across Cargo, pubspec, About, README + docs index, app README,
  SUPPORT, bug/Q&A templates, community pack. Historical
  chapters/changelog keep their own versions.
- App 1.22.0+24: About Docs row says 24 chapters; widget-tested
  phone/desktop × light/dark (`app/test/v25_about_docs_test.dart`).
- Docs EN+MY 24-ios-default-xcode-community-post-ready.

## v2.4.0 — 2026-12-31

iOS CI hardening + community launch prep + crates.io readiness
re-verified (not published) + app About Docs row.
Engine 2.4.0, app 1.21.0.

- iOS FFI CI job (v2.3 run failed, continue-on-error): static-audit
  fixes for every known failure mode — `ENABLE_DEBUG_DYLIB = NO`
  (Runner Debug) + CI symbol check scans `Runner` and
  `Runner.debug.dylib`, captures `nm` to a file (no SIGPIPE race),
  verifies all 24 `mmte_*` exports via
  `check-ffi-symbols.py --nm-file`; committed `app/ios/Podfile`
  (iOS 13.0, `PICKER_MEDIA/AUDIO = false` drops the
  DKImagePickerController pod chain — document picking only),
  Pods xcconfig includes, `enable-swift-package-manager: false`
  pin; stage script moved to `app/ios/stage-rust-engine.sh` with
  declared input/output and a full 24-symbol stub
  (`mmte_version() == ""` → clean Dart fallback; the old
  one-symbol stub could not link against the literal
  `-exported_symbol` flags); `SUPPORTED_PLATFORMS =
  "iphoneos iphonesimulator"` everywhere; CI pins `macos-26`,
  timeout, toolchain diagnostics, verbose log + failure artifact;
  `build-ios-ffi.sh` `--locked`, symbol list derived from
  `src/ffi.rs`, native-static-libs printed in verify. Linux gate
  `check-ffi-symbols.py` extended to all of the above. Still
  **unverified on Apple hardware** until the job's first green;
  `Podfile.lock` awaits a Mac.
- Community launch prep: `docs/community/good-first-issues.md`
  (8 paste-ready good-first-issue drafts, ordered owner checklist
  for Discussions categories/labels/pinning, final welcome post,
  seed posts) + welcome draft updated to v2.4.0/23 chapters.
  Nothing posted automatically; enabling Discussions is an owner
  web-UI step. Chapter counts fixed in SUPPORT/Q&A template.
- crates.io readiness re-verified, **not published**:
  `cargo package --list` 169 files, zero `app/**` leakage;
  `cargo publish --dry-run` passes (883.2 KiB compressed,
  packaged crate compiles). `default-run = "mm-ai-train"` added
  (two binaries ship); demo banner prints the real crate version
  (was stale "v0.2"). Publish remains owner account/token/decision.
- App 1.21.0+23: About gains a Docs row (EN+MY, 23 chapters),
  widget-tested phone/desktop × light/dark
  (`app/test/v24_about_docs_test.dart`); version strings synced
  in pubspec/About/README/templates.
- Docs EN+MY 23-ios-ci-community-crates.

## v2.3.0 — 2026-12-31

Community files + iOS FFI static linking + WASM forecast
intervals and Evaluate block + CI `wasm`/`ios` jobs.
Engine 2.3.0, app 1.20.0.

- Community: `CONTRIBUTING.md` (project rules: std-only core,
  offline, no API key, honest limits, docs EN+MY; MIT inbound =
  outbound, no CLA/DCO), `CODE_OF_CONDUCT.md` (EN + Myanmar
  summary; no published private email, so GitHub abuse reporting
  or a detail-free issue), `SECURITY.md` (latest release only,
  GitHub private vulnerability reporting, no SLA, documented
  non-issues), `SUPPORT.md`, issue templates (bug / feature /
  docs-translation + config with Discussions/security contact
  links), PR template, discussion category forms (`q-a`,
  `ideas`, `show-and-tell`), and a pinned-welcome draft at
  `docs/community/discussions-welcome.md`. Owner steps remain:
  enable Discussions + categories, enable private vulnerability
  reporting, create template labels. No `FUNDING.yml` (no sponsor
  route decided).
- iOS FFI linking: Dart now looks up `mmte_*` symbols via
  `DynamicLibrary.process()` on iOS (the old `.dylib` dlopen
  candidate could never load); Runner gains a "Stage Rust engine
  (iOS)" script phase + `OTHER_LDFLAGS -force_load` of the staged
  static library with `-Wl,-exported_symbol` for all 24 `mmte_*`
  exports (dlsym visibility; stub archive + pure-Dart fallback
  when not staged, so builds never break);
  `scripts/build-ios-ffi.sh`
  verify checks required symbols, new `xcframework` mode. Still
  **unverified on a Mac/device**; CI `ios` job
  (continue-on-error until first green) stages, builds the
  simulator app, and `nm`-checks symbols in Runner.
- WASM demo: forecast prediction intervals — selector
  None/80/90/95%, `mmte_wasm_forecast` gains `interval_level`
  (0/80/90/95, other values a clear error) returning
  `interval {level, calibration_windows, lower, upper} | null`,
  split-conformal bounds with approximate coverage stated EN+MY
  (few-calibration-windows warning under 20); old page/old
  `.wasm` combinations degrade honestly, bounds are never faked
  in JS. CSV results gain an in-sample `evaluate` block (log
  loss, Brier, macro/weighted F1, ROC/PR AUC, calibration ECE,
  per-class P/R/F1, confusion matrix; regression MAE/RMSE/R²;
  `evaluate.scope: "training"`), and the trained MLP is kept in
  page state for **Evaluate on separate rows**
  (`mmte_wasm_evaluate_csv`): same-column second paste, full
  metrics + drift PSI vs the training paste, basis
  `"pasted_eval_rows"` (held-out only if the rows really are —
  engine cannot check). `web/test-wasm.mjs` Node smoke test +
  native `src/wasm.rs` unit tests; CI `wasm` job builds + runs
  them plus `scripts/check-ffi-symbols.py` (Rust exports = iOS
  `-exported_symbol` flags = Dart lookups; required gate).
- CI truth: `llama-cpp-verify`/`onnx-verify` jobs described in
  earlier chapters are not in the current `ci.yml` and gate
  nothing today; README wording corrected (llama.cpp verification
  was run on the v1.3 tree). Current jobs: rust, flutter,
  android, wasm, ios (continue-on-error).
- App About version string synced (was stale at 1.18.0).
- Docs EN+MY 22-community-ios-wasm-intervals.

## v2.2.0 — 2026-12-31

GRU future exogenous + held-out app Evaluate with drift + text
sampling controls + app UI/UX polish.
Engine 2.2.0, app 1.19.0.

- GRU future exogenous: `--future-exog` now works with
  `--model gru` (was MLP only). The GRU reads the past window, then
  one future step per horizon step carrying the known exogenous
  values; the target slot holds the target training mean as a
  placeholder (no leakage). Intervals, GGUF round-trip, and
  `--future-data` prediction work as for MLP. Library:
  `train_gru_multi_future_exog`.
- App held-out Evaluate: Train page **Model evaluation** section —
  training-data (in-sample, optimistic) or a picked held-out CSV
  (honest estimate), single model or ensemble. With the training
  CSV loaded it also shows a data-drift view (per-feature PSI +
  mean shift vs the training data; PSI bands are a heuristic).
  FFI `mmte_evaluate_json` accepts optional `reference_csv`.
- Sampling controls: `generate`/`chat` gain `--top-p` (nucleus,
  default 1.0 = off) and `--repetition-penalty` (default 1.0 =
  off, applies under greedy too); order penalty -> temperature ->
  top-k -> top-p. Both off = v2.1 output identical per seed.
  `serve` chat JSON and app Bot **Reply controls** sliders expose
  the same controls (FFI `mmte_chat_with_sampling_json`; older
  engines fall back honestly). Library: `SamplingConfig`,
  `generate_with_sampling` (GPT + llama).
- App UI/UX polish: icon section headers, decluttered Train/Bot,
  48dp touch targets, desktop max content width, phone wrapping,
  light/dark colour-scheme themes, Bot composer stays visible.
  No feature removed.
- No MP3/OGG decoding added (audio stays WAV/FLAC) — honest skip,
  no fake support.
- Docs EN+MY 21-gru-exog-heldout-sampling-ui.

## v2.1.0 — 2026-12-30

Forecast prediction intervals + future exogenous inputs + app
Evaluate.
Engine 2.1.0, app 1.18.0.

- Forecast intervals: `predict-forecast --interval 80|90|95`
  prints a split-conformal-style range around each horizon step.
  Calibration residuals come from held-out last-20% validation
  windows, one quantile per horizon step, stored in the model at
  train time. Coverage is **approximate**, not guaranteed:
  validation windows overlap and time series are dependent, so
  the exchangeability conformal theory assumes does not hold
  exactly. Models trained before v2.1 carry no calibration data —
  retrain to get intervals. Other levels are a clear error.
- Future exogenous inputs (MLP only): `train-forecast
  --columns sales,temp --target sales --future-exog` trains a
  multivariate model that also consumes the exogenous columns'
  values *during* the horizon; `predict-forecast --future-data
  future.csv` supplies them (header = exogenous column names,
  exactly `horizon` rows). For known/planned future inputs only —
  weather forecasts, price plans, holidays. Wrong future inputs
  give a wrong forecast. GRU does not support `--future-exog`
  and refuses it with a clear error.
- App Evaluate: the Train page gains an **Evaluate** button
  (FFI `mmte_evaluate_json`) reporting the full tabular metric
  set — accuracy, per-class precision/recall/F1, confusion
  matrix, log loss, ROC/PR AUC, Brier, calibration ECE
  (regression MAE/RMSE/R²). It scores the loaded training data,
  so it is **in-sample** and labeled as such in the app —
  optimistic numbers; use CLI `evaluate` on held-out data for
  an honest estimate. Explain was already in the app.
- Docs EN+MY 20-forecast-intervals-exog-evaluate; forecast
  chapters 12/15 updated (intervals no longer "not supported").

## v2.0.0 — 2026-12-28

Calibration + distillation + active learning.
Engine 2.0.0, app 1.17.0.

- Evaluate probability quality: Brier score (multiclass +
  binary), PR AUC / average precision (binary + one-vs-rest
  macro, chance = prevalence), calibration bins + ECE/MCE
  (`--calibration-bins`, top-label headline, per-class in JSON).
  Undefined values are `n/a` / JSON null, never NaN; small eval
  sets are flagged unreliable for ECE.
- Distill: `mm-ai-train distill --teacher ensemble.gguf --data
  rows.csv --out student.gguf` trains a single student MLP on
  teacher soft probabilities (temperature/alpha, labels
  optional with honest `alpha_effective`), report with teacher
  vs student accuracy, agreement, KL, parameter counts.
- Active learning: `mm-ai-train active --model --data pool.csv
  --top-k 50 [--strategy entropy|margin|least-confidence|
  disagreement] [--out to-label.csv]` ranks unlabeled rows by
  uncertainty; `predict --uncertainty` prints per-row
  entropy/margin/least-confidence. Heuristic scores, not
  calibrated error probabilities.
- Docs EN+MY 19-calibration-distill-active.

## v1.9.0 — 2026-12-27

Evaluate + prune + ensemble library routing.
Engine 1.9.0, app 1.16.0.

- Library ensembles: an ensemble saved to the app model library
  keeps its proper `ensemble` kind, routes from the library into
  the Bot page in ensemble mode (bundle averaged, never a single
  member substituted), and **Explain features** now works on
  ensembles in the app, not just the single trained model.
- Evaluate: `mm-ai-train evaluate --model --data [--label]
  [--reference ref.csv] [--json]` full tabular metrics —
  classification accuracy, per-class precision/recall/F1,
  confusion matrix, log loss, ROC AUC (binary + one-vs-rest);
  regression MAE/RMSE/R². `--reference` adds per-feature data
  drift vs the reference CSV (mean/std shift + PSI heuristic).
- Prune: `mm-ai-train prune --model --out --sparsity 0.5
  [--data --label --epochs] [--json]` magnitude pruning for MLP
  and ensemble bundles with an achieved-sparsity report and
  optional masked fine-tune recovery. Storage stays dense, so
  the file shrinks mainly when combined with Q8/Q4 quantization.
- Docs EN+MY 18-evaluate-prune.

## v1.8.0

Ensemble everywhere + text augmentation + feature importance.
Engine 1.8.0, app 1.15.0.

- Ensemble everywhere: an `mmte-ensemble` GGUF bundle now works in
  `bot`, `serve` (web predict + info), `telegram`, and the app Bot
  (FFI `mmte_predict_ensemble_json` /
  `mmte_predict_ensemble_base64_json`, averaged probabilities, no
  invented logits). `export` re-quantizes the whole bundle
  (`--quantize q8_0/q4_0`, honest eligible-tensor count) and exports
  ONNX as FIRST MEMBER ONLY with a printed + embedded warning — that
  ONNX file is not the ensemble.
- Text augmentation: `train-text --augment [--aug-copies N]
  [--aug-dropout F] [--aug-swap F]` adds deterministic word
  dropout/swap copies; Q&A copies augment the question only (answer
  verbatim, prompt masking unchanged), numeric tokens are protected,
  Myanmar tokens are never split. Not combinable with `--resume`.
- Explain: `mm-ai-train explain --model --data [--label] [--repeats]
  [--json]` permutation feature importance for MLP and ensemble
  models (baseline + per-feature drop ± std + share; correlated
  features mask each other, reliance is not causality). App Train
  page "Explain features" via FFI `mmte_explain_json`.
- Docs EN+MY 17-ensemble-everywhere-explain.

## v1.7.0

Audio augmentation + cross-validation + ensembles.
Engine 1.7.0, app 1.14.0.

- Audio augmentation: `train-audio --augment [--aug-copies N]` adds
  deterministic noise (SNR) / gain / WSOLA-lite time-stretch /
  pitch-shift / time-shift copies of TRAIN clips only; validation
  stays clean. Own DSP, no MP3/Opus decoder (convert to WAV/FLAC).
- Cross-validation: `mm-ai-train cv` k-fold (2..=20, stratified
  classification, shuffled/contiguous regression), per-fold +
  mean ± std accuracy/RMSE/MAE, work budget. App CSV CV toggle via
  FFI `mmte_cv_json` (folds 3/5/10, honest no-engine fallback).
- Ensembles: `train --ensemble N [--no-bootstrap]` bagged
  single-hidden-layer MLPs averaged (mean probs/outputs) in one
  `mmte-ensemble` GGUF bundle; `predict`/`inspect` read it directly.
  App ensemble toggle via FFI `mmte_train_ensemble_json` (held-out
  val_metric, GGUF bundle, deliberately no model_json).
- Docs EN+MY 16-audio-augment-cv-ensemble.

## v1.6.0

Tune search + multivariate forecast + image augmentation.
Engine 1.6.0, app 1.13.0.

- Tune: `mm-ai-train tune` grid/random hyperparameter search
  (lr x hidden width x epochs, single hidden layer only) with
  held-out validation (accuracy/RMSE), full trial table, winner
  retrained on all rows and saved like `train`. App CSV tune toggle
  via FFI `mmte_tune_json` (classification, 256 KB CSV, <=100 trials,
  work budget).
- Multivariate forecast: `train-forecast --columns a,b,c --target a`
  (MLP + GRU; per-column normalization, target-only horizon, column
  names/stats in the GGUF), `predict-forecast --data` with stored
  columns. App extra-columns fields + Bot multi-column rows; FFI
  rows/columns/target with echo, model_info columns/target. Legacy
  univariate requests, replies and GGUFs unchanged.
- Image augmentation: `train-image --augment` / `--aug-copies N`
  expands the training split only (flip/shift/brightness/contrast/
  rotate/crop) after the validation split. Chiral-class caveat
  documented (digits/letters/left-right).
- WASM demo forecast section (`mmte_wasm_forecast`, 256 KB /
  window<=512 / horizon<=128 / epochs<=1000 caps + work budget);
  CI wasm export check and CLI smoke cover tune/forecast-multi/
  augment.

## v1.5.0

GRU forecast + FLAC audio + Pages demo. Engine 1.5.0, app 1.12.0.

- GRU forecast: `train-forecast --model gru` (single-layer GRU, BPTT,
  app MLP/GRU toggle, FFI `model` field). Same `mmte-forecast` GGUF;
  old files load as MLP. Sine example val MAE 0.021 vs naive 5.369.
- FLAC: own native FLAC decoder (CRC-8/16 verified, LPC/fixed/Rice,
  decorrelation, 4-32 bps); `train-audio`/`predict-audio`/app/FFI
  accept `.flac`. Ogg-FLAC/MP3 still convert-first.
- GitHub Pages workflow for the WASM demo (owner must set Pages
  source to GitHub Actions once); page EN/MY toggle + Web Worker
  cancel/timeout.
- Real app icon set (Android/iOS/macOS/Windows, stdlib generator
  script); `scripts/build-ios-ffi.sh` (Mac-unverified, not linked yet).
- crates.io metadata + `cargo package` verify (not published).
- CI: `onnx-verify` + `ios` now required gates.

## v1.4.0

llama.cpp verified + WASM demo + text resume. Engine 1.4.0,
app 1.11.0.

- llama.cpp: `llama-cpp-verify` CI job (builds llama.cpp master CPU,
  runs our `--arch llama` GGUF in real `llama-cli`) first passed on
  the v1.3 tree (run #102) and is now a required gate
  (no `continue-on-error`). Experimental wording removed; tokenizer
  chunking caveat and foreign-GGUF refusal remain documented.
- WASM browser demo (`web/`, `src/wasm.rs`): own JS glue, no
  wasm-bindgen/deps; train tiny MLP from pasted CSV and tiny GPT
  from pasted text in the tab. Caps/work budgets enforced, training
  blocks the tab, Node-verified against the compiled module
  (882,660 B wasm), real-browser run still owed. CI `wasm` job
  builds + checks size/exports.
- Text training resume: `train-text --checkpoint-out` / `--resume`
  for GPT and llama (own `MMTC` checkpoint: params, tokenizer,
  AdamW, RNG, epoch, schedule, shuffle order). Bit-exact tests for
  both archs. Epoch-boundary only; same data required.
- Tied embeddings: `train-text --tied-embeddings` both archs
  (`d_model × vocab` fewer params; llama GGUF omits
  `output.weight`). Default off.
- App Bot forecast predict: pick/library/Train→Bot forecast GGUF,
  paste recent values, horizon list out (FFI
  `mmte_predict_forecast_json`). No fake Dart math. Phone FFI check
  still owed.
- iOS scaffold: `app/ios/` (bundle id
  `com.hidecard.mm_ai_train_engine_app`) + CI `ios` job
  (`flutter build ios --no-codesign`, continue-on-error first).
  Device/simulator/signing/FFI bundling unverified — not an iOS
  release.
- ONNX validation CI job (continue-on-error first): onnx checker +
  onnxruntime shape/finite/softmax-sum check of our MLP export.

## v1.3.0

Audio classification + time-series forecasting. Engine 1.3.0,
app 1.10.0.

- Audio: own WAV decoder (PCM 8/16/24/32 + float, mono/stereo
  downmix), own FFT + 40-bin log-mel mean/std features (80 dims),
  MLP classifier. CLI `train-audio` (folder-per-class WAV,
  stratified held-out accuracy), `predict-audio`, `demo-audio`
  (synthetic tones). GGUF architecture `mmte-audio` with
  Q8_0/Q4_0 export. Whole-clip features — classification only,
  no transcription/streaming; WAV only.
- Forecast: univariate window-MLP (honestly not GRU/Transformer),
  `train-forecast` from CSV (single column or `--column`),
  `predict-forecast` (`--input` values or `--data` CSV tail).
  Validation MAE/RMSE reported against a naive last-value
  baseline. GGUF architecture `mmte-forecast`.
- App: Train page gains Audio and Forecast modes (FFI
  `mmte_train_audio_json` / `mmte_predict_audio_json` /
  `mmte_train_forecast_json`, isolate training, Save GGUF,
  library kinds audio/forecast); Bot page predicts WAV clips
  with an audio GGUF. Two pages kept.
- llama.cpp verification: still **not verified** locally (no
  llama-cli in the dev environment); CI gains a
  `llama-cpp-verify` job (continue-on-error until first green)
  that builds llama.cpp and runs our llama GGUF.

## v1.2.0

Llama-architecture training mode (experimental). Engine 1.2.0,
app 1.9.0.

- New `train-text --arch llama`: trains a tiny llama-shaped model
  from scratch (RMSNorm, adjacent-pair RoPE, SwiGLU, no biases,
  optional GQA via `--kv-heads`, plus `--ffn-dim` / `--rope-theta`
  / `--rms-eps`) and saves it directly as a
  `general.architecture = "llama"` GGUF — the llama.cpp file
  format, with the byte-BPE tokenizer written as ggml `gpt2` BPE
  (GPT-2 byte-to-unicode alphabet, `<eos>` = 256, no BOS). Llama
  models are GGUF-native: `--out` must end in `.gguf`, and export
  to `.bin`/`.json`/`.onnx` is a clear error. The default
  `--arch mmte` tiny GPT is unchanged, and an existing mmte-gpt
  model still cannot be converted (retrain with `--arch llama`).
- Llama GGUFs load everywhere mmte text models do: `generate`,
  `chat`, `inspect` (including `--llama-compat true`), `export`
  (GGUF rewrite with `--quantize q8_0|q4_0`, `--format gguf-llama`
  succeeds), `serve` (`/api/info` reports
  `"architecture":"llama"`), the Telegram bot, and the app via FFI
  (`mmte_train_text_json` gains `"arch"`, echoed in the reply;
  chat/info accept llama GGUFs). Only tiny llama models shaped
  like this engine's own load here (byte-BPE tokenizer, vocab
  <= 8192, context <= 4096, d_model <= 1024, layers <= 32); other
  llama GGUFs are refused with a pointer at llama.cpp.
- Flutter app: Train → Text Q&A gains an MMTE GPT / Llama GGUF
  architecture toggle (MMTE default), with a reply-arch mismatch
  guard so an older native engine cannot silently train the wrong
  architecture.
- Honest limit: **experimental — not yet verified against a real
  llama.cpp binary** (none was available in the development
  environment). The layout follows the documented llama GGUF
  conventions and round-trips through this engine (including
  quantized export), but greedy-output parity in llama.cpp still
  needs a real binary; the training pre-tokenizer also differs
  from llama.cpp's `gpt-2` regex on punctuation/contractions, so
  some prompts may tokenize differently there. See
  `docs/en/09-llama-gguf.md` for the mapping and verification
  procedure.

## v1.1.0

App image training, desktop engine bundling, signing readiness.
Engine 1.1.0, app 1.8.0.

- Flutter app: Image mode on the Train page — name 2+ classes, pick
  multiple PNG/JPEG/PGM/PPM images per class, train a tiny CNN
  on-device through the Rust engine (new FFI `mmte_train_image_json`
  / `mmte_predict_image_json`, hard caps, background isolate), Save
  GGUF / Save to library / Use in Bot; the Bot page predicts a picked
  image with per-class probabilities. Model library now has an Image
  kind. Without the Rust library the app explains instead of faking a
  Dart CNN.
- Desktop: Windows/macOS/Linux Flutter builds bundle the Rust cdylib
  when it is staged (`app/native/<platform>/`), and the app loader
  resolves it relative to the executable; builds without the library
  still succeed with the Dart-engine fallback. CI/release workflows
  build and verify the bundled desktop apps.
- Android signing readiness: release builds use
  `app/android/key.properties` when present (incomplete config fails
  loudly), otherwise fall back to debug signing exactly as before.
  Guide in `docs/en/10-signing.md` / `docs/my/10-signing.md`; no
  keystore or secret is committed — creating one is the owner's step.
- GGUF/llama.cpp: researched and documented
  (`docs/en/09-llama-gguf.md`) — current GPT models cannot be
  converted losslessly to a llama.cpp `llama` GGUF (learned
  positions vs RoPE, LayerNorm vs RMSNorm, GELU MLP vs SwiGLU,
  biases, tokenizer), so no such export is shipped. New
  `inspect --llama-compat true` prints the measured per-model
  blockers and `export --format gguf-llama` refuses with the same
  report instead of writing a file that would compute garbage.

## v1.0.0

Stability and documentation release. Engine 1.0.0, app 1.7.0.

- Full documentation in English and Myanmar under `docs/` (getting
  started, tabular, text GPT, image CNN, model formats, bots, Flutter
  app, Rust API + FFI); README slimmed to overview + quickstart with
  links into the guide.
- This changelog, covering v0.1.0 → v1.0.0.
- Flutter app: model library (saved models on device storage with
  rename/delete/Use in Bot), theme settings (system/light/dark) and
  About/version.
- CLI: shell completions (`completions bash|zsh|fish`) and optional
  config file for the training commands (`--config file` or
  `MM_AI_TRAIN_CONFIG`; CLI flags override config).
- Stability audit: malformed-input fuzzing of every parser (CSV, JSONL,
  SQLite, PDF, PNG, JPEG, GGUF, ONNX, checkpoints, BPE) — allocation,
  recursion, overflow and infinite-loop bugs fixed with regression
  tests; corrupt files now fail with clear errors instead of panics,
  hangs or huge allocations. Formats and flags from v0.9 carry over.

## v0.9.0

- App: text Q&A training on the Train page through the Rust FFI engine
  (`mmte_train_text_json`, isolate-based, data ≤ 256 KB, epochs ≤ 200),
  with GGUF save and Use-in-Bot; clear Myanmar + English fallback when
  the native library is absent — no fake Dart GPT.
- CLI `doctor` (version, features, 5 real self-checks with PASS/FAIL)
  and `bench [--quick|--full]` (measured train/predict/generate/export
  rates).
- Training quality: LR schedules (`--schedule constant|cosine|
  warmup-cosine|step`, `--warmup`, `--min-lr-ratio`, `--step-size`,
  `--gamma`), gradient clipping (`--clip`), early stopping on a
  validation split (`--patience`, `--min-delta`, `--val-split`) with
  best-epoch weight restore, and MLP checkpoint `--resume` (weights +
  AdamW + schedule + RNG restored from `.bin`/`.json` checkpoints).
  `train-text` accepts schedule/clip flags too.
- ONNX export for MLP models (`export --out model.onnx`,
  `--softmax true` for probabilities): own protobuf writer, ir 7,
  opset 13, `Gemm` + activation nodes. Normalization is not in the
  graph; not yet validated with onnxruntime in CI.

## v0.8.0

- KV cache for GPT generation (sliding past the context re-prefills).
- Q&A loss masking: `train-text --mask-prompt` (default true for Q&A
  JSONL) trains loss on answer tokens only.
- Progressive JPEG decoding (SOF2 spectral selection + successive
  approximation) and EXIF orientation (JPEG APP1 / PNG eXIf, all 8
  values) applied on load.
- GGUF Q4_0 quantization (`--quantize q4_0`): smaller than Q8_0,
  lossier.
- App: text Q&A chat in the Bot page via FFI — pick a `.gguf` text
  model and chat when the Rust library is bundled, clear fallback
  otherwise.

## v0.7.0

- `serve`: web chat server (own HTTP/1.1, localhost by default) with a
  self-contained Myanmar + English chat page, `GET /api/info`,
  `POST /api/chat`, `POST /api/predict`.
- `telegram`: Telegram bot via long-polling (token from `--token` or
  `TELEGRAM_BOT_TOKEN`, HTTPS through system `curl`); `/start`/`/help`,
  text models answer, MLP models predict from comma-separated values.
- JPEG decoder (own, baseline DCT/Huffman, grayscale + YCbCr,
  4:4:4/4:2:2/4:2:0/4:1:1 sampling, restart markers).
- GGUF Q8_0 quantization (`--quantize q8_0`): real Q8_0 blocks,
  ~3.8× smaller weights, read back transparently.
- App: Save GGUF file from the Train page via the Rust FFI engine,
  with JSON fallback.

## v0.6.0

- GGUF v3 model files: own writer/reader, save any model as `.gguf` or
  convert with `export`; typed metadata, tokenizer merges,
  standardization stats. Custom `mmte-mlp`/`mmte-gpt`/`mmte-cnn`
  architectures — llama.cpp will not run them (container is real
  GGUF v3; no compatibility claim).
- Rust core FFI inside the Flutter app: Bot page predicts through the
  Rust engine via `dart:ffi` when the native library is bundled
  (Rust engine chip), automatic pure-Dart fallback otherwise.
  `scripts/build-ffi.sh` builds the library for Android/desktop.

## v0.5.0

- PNG decoding (own std-only parser): grayscale/RGB/RGBA/palette/
  gray+alpha, 1–16 bit, all scanline filters, Adam7 interlace, CRC
  verified, alpha composited onto white. PNG joins PGM/PPM in image
  datasets; formats may be mixed.
- App: Save model JSON file to device storage from the Train page
  (copy-to-clipboard export kept).

## v0.4.0

- SQLite direct reader (own std-only parser: b-tree pages, records,
  overflow pages): `tables` lists tables/columns, `train --data
  data.db --table samples --label label` trains straight from a `.db`
  file. Main file only (no WAL), UTF-8 only, no WITHOUT ROWID.
- PDF text extraction (own parser + DEFLATE decoder): `extract-pdf`,
  and `train-text --data notes.pdf`. No OCR, no ToUnicode CMap/custom
  font encodings, no decryption.
- App: file picker — pick CSV/model JSON files from device storage.

## v0.3.0

- Image training: small CNN (conv3x3 → relu → maxpool ×2 + linear head)
  on folder-per-class grayscale images (PGM/PPM), stratified held-out
  validation accuracy. `train-image`, `predict-image`, and
  `demo-image` (synthetic circle/square/triangle shapes, no dataset
  needed). Conv2d/maxpool gradients gradient-checked.

## v0.2.0

- Text training: tiny GPT (decoder-only Transformer, causal multi-head
  attention, pre-LN, GELU MLP) with a byte-level BPE tokenizer trained
  on your data — any UTF-8, including Myanmar, no unknown tokens.
- `train-text` (raw `.txt`, `{"text": ...}` or
  `{"question": ..., "answer": ...}` JSONL), `chat`, `generate`
  (temperature/top-k). Tokenizer stored inside the model file;
  `inspect`/`export` work for text models.

## v0.1.0

- First release: from-scratch pure-Rust engine (std only, zero external
  crates) — tensor core, reverse-mode autodiff, MLP, AdamW, dataloader,
  deterministic RNG, gradient checks.
- CLI `mm-ai-train`: `train` / `predict` / `inspect` / `export` /
  `bot` / `demo` from CSV and numeric JSONL, with custom class names
  (`--classes`), regression output names (`--output-name`), any save
  path/format by extension (`.bin`/`.json`), prediction output formats
  (`--format`, `--predict-out`).
- Flutter app (Android / Windows / macOS / Linux) with Train and Bot
  pages: on-device CSV training (pure Dart MLP + Adam), model JSON
  export/import shared with the CLI both ways.
- CI on Windows/macOS/Linux plus Flutter analyze/test and Android APK;
  tagged releases publish CLI archives + APK + `SHA256SUMS`.
