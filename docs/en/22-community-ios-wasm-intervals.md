# Community files, iOS FFI linking, WASM intervals + evaluate (v2.3)

Engine 2.3.0, app 1.20.0. Four additions: the repository gets its
community files (contributing guide, code of conduct, security
policy, issue/PR/discussion templates), the iOS app is wired to
link the Rust engine statically, the browser WASM demo gains
forecast prediction intervals and an Evaluate block, and CI gains
real `wasm` and `ios` jobs. No model format or CLI behaviour
changed.

## Community files

- `CONTRIBUTING.md` — where things go (Q&A → Discussions, bugs →
  issue template, security → SECURITY.md), the project rules
  (Rust core std-only/zero crates, offline, no API key, honest
  limits, errors as values, docs in English + Myanmar), setup and
  the exact checks CI runs, tests expected per change type.
  Contributions are MIT (inbound = outbound); there is no CLA/DCO.
- `CODE_OF_CONDUCT.md` — expected/unacceptable behaviour and
  enforcement, with a Myanmar summary. The project publishes no
  private contact email, so reports go through GitHub's abuse
  reporting or a detail-free issue asking for a private channel.
- `SECURITY.md` — latest release only is supported; report via
  GitHub private vulnerability reporting (Security tab → Report a
  vulnerability), never a public issue. No response-time SLA.
  Documented non-issues are listed (`serve --host 0.0.0.0` has no
  auth/TLS by design, Telegram token secrecy, untrusted model
  files).
- `SUPPORT.md` — routing table: docs, Discussions Q&A, templates,
  security, contributing.
- `.github/ISSUE_TEMPLATE/` — bug report, feature request, and
  docs/translation forms, plus `config.yml` (blank issues off;
  contact links to Discussions Q&A and the private security form).
- `.github/pull_request_template.md` — checklist: tests, docs
  EN+MY, changelog, honest limits, phone/desktop + light/dark
  for UI changes.
- `.github/DISCUSSION_TEMPLATE/` — forms for the `q-a`, `ideas`,
  and `show-and-tell` categories (filenames must match category
  slugs), and `docs/community/discussions-welcome.md`, the source
  draft for the pinned welcome post.

**Owner steps (GitHub Settings, cannot be done from the repo):**
enable Discussions and create the categories Announcements
(maintainer posting), Q&A (answerable), Ideas, Show and tell,
General — slugs `announcements`, `q-a`, `ideas`, `show-and-tell`,
`general` — then post and pin the welcome draft; enable private
vulnerability reporting (Security settings) so the SECURITY.md
link works; create the labels the templates use (`bug`,
`enhancement`, `documentation`, `translation`, `good first
issue`, `help wanted` — missing labels are silently dropped).
Until those are done, the Discussions/security links in the
templates point at features that are not switched on yet. No
`FUNDING.yml`: no sponsor route has been decided, so none is
invented.

## iOS FFI linking

Before v2.3 the iOS side could never load the Rust engine: the
build script staged a static library that nothing linked, and
Dart tried to dlopen a `libmm_ai_train_engine.dylib` file that
does not exist on iOS. Now the whole chain is wired:

1. `bash scripts/build-ios-ffi.sh` (Mac + Xcode) builds the static
   library for device (`aarch64-apple-ios`) and simulator
   (`aarch64-apple-ios-sim`, arm64 only since v2.6 — see
   chapter 25; no x86_64/Intel simulator slice) and stages
   them under
   `app/native/ios/` (gitignored). `verify` now also checks the
   required `mmte_*` symbols with `nm`; a new `xcframework` mode
   additionally produces `MmAiTrainEngine.xcframework` for
   embedding in other Xcode projects (the Flutter app links the
   staged `.a` directly).
2. The Runner target gains a **Stage Rust engine (iOS)** script
   phase (first phase) that copies the staged slice for the
   current SDK into `$(DERIVED_FILE_DIR)/mmte/`, and
   `OTHER_LDFLAGS` `-force_load`s it (plus Security/CoreFoundation
   frameworks and `-liconv` that Rust std needs), and a
   `-Wl,-exported_symbol,_mmte_*` flag for each of the 24 exports
   puts them in the executable's dynamic symbol table where
   `dlsym` (`DynamicLibrary.process()`) can find them —
   `-force_load` alone does not guarantee that visibility.
   `scripts/check-ffi-symbols.py` (CI `wasm` job, no Mac needed)
   gates parity: Rust exports = iOS exported symbols, and every
   Dart lookup resolves (Dart uses 23 of 24; `mmte_last_error` is
   unused).
3. Dart looks the symbols up with `DynamicLibrary.process()` on
   iOS (`RustEngine.usesProcessLibraryFor` /
   `libraryCandidatesFor`, unit-tested for every platform). Other
   platforms keep their file candidates unchanged.
4. If the library was never staged, the script phase generates a
   small stub archive instead: the app still builds, symbol
   lookup fails cleanly, and the pure-Dart fallback runs exactly
   as before. A missing library degrades; it never breaks the
   build.

**Honest status: still unverified on Apple hardware.** This was
written and syntax-checked on Linux; no Mac, simulator, or iOS
device run has happened yet, and there is no signing/App Store
setup. CI gains an `ios` job (macOS runner: stage libraries,
`flutter build ios --simulator --no-codesign`, then `nm`-check
that `mmte_version`/`mmte_predict_json`/`mmte_evaluate_json`
landed in the Runner binary) with `continue-on-error` until its
first green — remove that flag once it passes. Do not claim an
iOS release yet.

## WASM demo: forecast intervals + Evaluate

The browser demo (`web/`, chapter 13) now surfaces two engine
capabilities that already existed in the CLI:

- **Forecast intervals.** The forecast section gains a
  *Prediction interval* selector (None / 80% / 90% / 95%, default
  90%). `mmte_wasm_forecast` takes a new `interval_level`
  argument (0 = none; any other non-80/90/95 value is a clear
  error, never clamped) and returns `interval: {level,
  calibration_windows, lower, upper}` — the engine's
  split-conformal bounds from chapter 20, calibrated on held-out
  validation windows at train time — or `interval: null`. The
  page renders a step/forecast/lower/upper table and says
  coverage is approximate, not guaranteed. Compatibility: an old
  page calling without the argument gets level 0 and
  `interval: null`; a new page against an older `.wasm` sees no
  `interval` key and shows an "engine updating" note — bounds are
  never faked in JavaScript.
- **Evaluate, two ways.** CSV training results include an
  `evaluate` object from the engine's `evaluate` module (chapter
  18/19 metrics), rendered under the predictions: classification
  gets accuracy, log loss, Brier, macro/weighted F1, ROC/PR AUC
  (macro one-vs-rest, `n/a` when undefined), calibration ECE,
  per-class precision/recall/F1/support, and the confusion
  matrix; regression gets MAE/RMSE/R². That block is measured on
  the **training rows** (`evaluate.scope` is `"training"`) —
  in-sample and optimistic, labelled as such in English and
  Myanmar. The trained MLP is also kept in page state, and
  **Evaluate on separate rows** (`mmte_wasm_evaluate_csv`) scores
  a second pasted CSV with the same columns (order may differ,
  extra columns ignored, unknown class is a clear error), full
  metrics plus feature drift (PSI) against the training paste.
  It is a held-out estimate only if those rows were not in the
  training paste — the engine cannot check, the reply basis is
  `"pasted_eval_rows"` (never `"held_out"`), and the page says
  so. A sample held-out set (same centers, different seed) is
  one click. Cancelling/timing out discards the trained MLP as
  well as the GPT, and the page says that too.

Both are covered by `web/test-wasm.mjs`, a Node smoke test that
drives the real compiled module through the page's
alloc/call/output protocol (exports, interval ordering
lower ≤ point ≤ upper, 80% inside 95%, invalid level error,
evaluate metrics/confusion sums, held-out evaluate + drift +
unknown-class error), and by native unit tests inside
`src/wasm.rs` (the module now compiles under `cfg(test)`).
CI gains a required `wasm` job that builds the module and runs
the Node checks plus the FFI symbol parity script. The page
warns when an interval is calibrated on fewer than 20 windows
(widths are coarse; at 95% near the largest validation error).

## CI truth-in-advertising

Earlier chapters describe `llama-cpp-verify` and `onnx-verify`
CI jobs; those jobs are **not** in the current
`.github/workflows/ci.yml`, so they are not gating anything
today (the llama.cpp verification itself was run and passed on
the v1.3 tree — see chapter 09 — it is just not a live CI gate).
The README wording is corrected in v2.3. The jobs that do exist
now: `rust` (Ubuntu/Windows/macOS), `flutter`, `android`,
`wasm`, and `ios` (continue-on-error until first green).

## Not in v2.3

No iOS device/simulator verification or App Store signing (needs
a Mac and an Apple developer account), no MP3/OGG decoding
(audio stays WAV/FLAC), no sponsor/funding route, and no
a WASM evaluate that can prove disjointness (separate-rows
evaluate trusts the paste; only you know if rows are held out).
