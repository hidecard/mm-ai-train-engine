# Community launch pack — good-first-issues + Discussions (v3.3.0, post-ready)

Post-ready drafts refreshed in v3.3.0 (engine 3.3.0, app 1.30.0,
docs 34 chapters). **Nothing here is posted automatically, and
this v3.3.0 change posts/creates nothing — files only**: the owner
creates any missing labels (canonical list: `.github/labels.yml`
+ [labels.md](labels.md), gated by `scripts/check-labels.py`)
and categories and posts these from the GitHub web UI, in the
checklist order below, after pushing/releasing v3.3.0
so every link and count is true. Keep the honest status lines
(iOS unverified until the CI `ios` job is green on a Mac runner,
crates.io not published) until evidence changes.

## Good-first-issue drafts (8, paste-ready)

Posting notes for owner: create labels first (Part 2 checklist) or GitHub
silently drops them. Post one issue per draft; add `good first issue` +
`help wanted` to each. Suggested claim line is already in each body.
Mix: 3 docs/translation, 3 tests, 1 example-data/code, 1 web UI.

### Issue 1 — docs/translation: chapter 12 still says forecast is univariate-only

**Title:** `[Docs] Chapter 12 says forecast is univariate-only — link multivariate/intervals chapters (EN+MY)`
**Labels:** `good first issue`, `help wanted`, `documentation`, `translation`

**Body:**

> **Context.** `docs/en/12-forecast.md` (and `docs/my/12-forecast.md`)
> still says: "forecasting here is **univariate** … other columns are
> ignored, not used as extra inputs." That was true when chapter 12 was
> written, but multivariate forecast landed in chapter 15
> (`--columns/--target`), prediction intervals + future exogenous in
> chapter 20, and GRU future exogenous in chapter 21. A new reader who
> stops at chapter 12 gets a wrong picture of the current engine.
>
> **Exact files:** `docs/en/12-forecast.md`, `docs/my/12-forecast.md`
> (reference only: `docs/en/15-tune-multivariate-augment.md`,
> `docs/en/20-forecast-intervals-exog-evaluate.md`,
> `docs/en/21-gru-exog-heldout-sampling-ui.md` and their `docs/my/` twins).
>
> **Task.** In both languages, reword the univariate paragraph so it
> describes the chapter-12 path (`--column` picks one series) and then
> points forward: multivariate → ch. 15, intervals/future-exog → ch. 20,
> GRU future-exog → ch. 21. Keep the existing example commands unchanged.
> Myanmar text must say the same thing, not a shorter version.
>
> **Acceptance criteria**
> - [ ] Neither language claims forecasting as a whole is univariate-only.
> - [ ] Forward links to ch. 15/20/21 exist in both files and resolve
>       (relative paths, same style as other chapter links).
> - [ ] No claim that intervals are guaranteed coverage (they are
>       approximate — keep ch. 20's wording).
> - [ ] `CHANGELOG.md` entry under the unreleased/next version.
>
> **Tests to run:** none automated for docs; click/preview every new link
> in the PR diff, and re-read both files side by side for parity.
>
> **Out of scope:** rewriting chapter 12, documenting multivariate flags
> in ch. 12 (that is ch. 15's job), any code change.
>
> Comment "I'd like to take this" and it's yours. English or Myanmar
> comments both welcome; see CONTRIBUTING.md (docs EN+MY rule).

### Issue 2 — docs/translation: README Myanmar summary parity (WASM + community + iOS status)

**Title:** `[Docs] README မြန်မာ summary: add WASM demo, community links, honest iOS status`
**Labels:** `good first issue`, `help wanted`, `documentation`, `translation`

**Body:**

> **Context.** The English half of `README.md` covers the browser WASM
> demo, the Flutter app's iOS scaffold status ("device-unverified"), and
> a Community section. The `## မြန်မာ အကျဉ်းချုပ်` summary has no WASM
> bullet, no community/discussions pointer, and its Cross-platform bullet
> does not mention iOS at all — so a Myanmar-first reader never learns
> the demo exists or that iOS is not yet verified.
>
> **Exact files:** `README.md` (Myanmar summary section only; English
> section is the reference). Reference: `web/README.md`,
> `docs/community/discussions-welcome.md`.
>
> **Task.** Add to the Myanmar summary, in the same bullet style:
> (a) a WASM browser-demo bullet (train MLP/GPT/forecast in the browser,
> nothing uploaded, intervals + Evaluate included); (b) one community
> line (Discussions Q&A / Ideas / Show and tell, bugs via issue
> templates, English or Myanmar welcome); (c) extend Cross-platform with
> the honest iOS line (scaffold + Rust static-link wiring,
> device-unverified — do not claim an iOS release).
>
> **Acceptance criteria**
> - [ ] Myanmar summary mentions WASM demo, community route, iOS status.
> - [ ] iOS wording says unverified; no App Store / release claim.
> - [ ] No new numbers that can go stale (no chapter count, no version
>       bump — maintainer sets versions).
> - [ ] English section untouched except if a link must match.
>
> **Tests to run:** preview README rendering (GitHub PR preview) at
> phone width; check Myanmar text renders, no tofu boxes.
>
> **Out of scope:** translating the whole README, changing the English
> section, adding badges/screenshots.

### Issue 3 — docs: troubleshooting section in chapter 1 (EN+MY)

**Title:** `[Docs] Add a short troubleshooting section to chapter 1 (EN+MY)`
**Labels:** `good first issue`, `help wanted`, `documentation`, `translation`

**Body:**

> **Context.** `docs/en/01-getting-started.md` covers download/build/
> first model/`doctor`/`bench`, but a stuck beginner has nowhere to land.
> The answers already exist scattered in `README.md` "Honest limits" and
> chapter 22; they just are not collected where a first-time user looks.
>
> **Exact files:** `docs/en/01-getting-started.md`,
> `docs/my/01-getting-started.md` (reference: `README.md` Honest limits,
> `docs/en/09-llama-gguf.md`, `docs/en/10-signing.md`).
>
> **Task.** Add a short "Troubleshooting / အခက်အခဲများ" section (5–7
> entries max, same entries both languages), e.g.: binary not found /
> not on PATH after unpacking; Android "unknown source" prompt
> (debug-signed APK, verify `SHA256SUMS`); `doctor` FAIL — paste full
> output in a bug report; tiny GPT output looks broken (expected at
> ~170k params, not an LLM — link ch. 3); GGUF file won't open in
> llama.cpp (custom `mmte-*` arch — link ch. 9); where to ask (Q&A)
> vs report a bug (issue template).
>
> **Acceptance criteria**
> - [ ] Same entries, same order, both languages; links resolve.
> - [ ] Every claim matches README/chapter wording (no new promises,
>       no "will be fixed in next version").
> - [ ] Section stays short — link out instead of duplicating chapters.
> - [ ] `CHANGELOG.md` entry under unreleased/next.
>
> **Tests to run:** PR preview of both files; follow each link once.
>
> **Out of scope:** new FAQ page, support promises/response times,
> documenting flags (CLI `--help` is the exact reference).

### Issue 4 — tests: known-answer tests for LR schedules / clipping / early stopping

**Title:** `[Tests] Known-answer tests for LrSchedule::lr_at, clip_grad_norm, EarlyStopping`
**Labels:** `good first issue`, `help wanted`, `enhancement`, `tests`

**Body:**

> **Context.** `src/schedule.rs` implements `LrSchedule::lr_at`
> (constant/cosine/warmup-cosine/step), `grad_norm`/`clip_grad_norm`,
> and `EarlyStopping`, with careful doc comments stating exact values
> (e.g. warmup step `warmup_steps - 1` reaches `base_lr`; cosine reaches
> `base_lr * min_lr_ratio` at `total_steps`). But its only unit test is
> `constructors_validate` — the actual maths is untested, so a refactor
> could silently change every training run's learning rates.
>
> **Exact files:** `src/schedule.rs` (add tests in its existing
> `#[cfg(test)] mod tests`; `Param::new`/`Param::zeros` in `src/nn.rs`
> for clipping fixtures). No public API change.
>
> **Task.** Add known-answer tests, derived from the doc comments (not
> from running the code and pasting its output):
> cosine at step 0 / midpoint / `total_steps` / beyond; warmup first
> step, last warmup step, first cosine step; step decay at interval
> boundaries and at the floor; `clip_grad_norm` above cap (post-clip
> norm == cap, direction preserved, returns pre-clip norm), below cap
> (untouched), non-positive cap (disabled); `EarlyStopping` improvement
> resets wait, `min_delta` boundary, stops exactly at `patience`,
> non-finite loss never improves.
>
> **Acceptance criteria**
> - [ ] Tests fail if a formula is perturbed (spot-check one by hand).
> - [ ] Float comparisons use a stated epsilon, not exact equality
>       (except where the value is exact by construction).
> - [ ] No new dependency (std-only core rule), no API/behaviour change.
>
> **Tests to run:** `cargo test schedule` then full `cargo test`.
>
> **Out of scope:** new schedule types, changing any formula (if a test
> disagrees with the docs, open a discussion on the issue first — that
> is a finding, not something to silently "fix" either way).

### Issue 5 — tests: RNG state snapshot/resume (incl. Box-Muller spare)

**Title:** `[Tests] Rng state()/from_state() resume tests, incl. cached normal spare`
**Labels:** `good first issue`, `help wanted`, `enhancement`

**Body:**

> **Context.** `src/rng.rs` promises checkpoint resume reproduces the
> exact sequence: `Rng::state()` snapshots `RngState { state,
> spare_normal }`, `from_state`/`set_state` restore it, seed 0 is
> remapped. Existing tests cover determinism, unit interval, normal
> distribution and shuffle — but nothing tests snapshot/restore, which
> is the part `--resume` correctness depends on. The tricky case is
> restoring *between* the two halves of a Box-Muller pair, when
> `spare_normal` is `Some`.
>
> **Exact files:** `src/rng.rs` (tests module only). Reference:
> `RngState`, `Rng::state/from_state/set_state/normal/below/uniform`.
>
> **Task.** Add tests: (a) snapshot mid-sequence → restored RNG produces
> the identical next N `next_u64`/`next_f32` values; (b) snapshot after
> one `normal()` call (spare cached) → next `normal()` matches the
> uninterrupted RNG; (c) `set_state` on a differently-seeded RNG;
> (d) seed-0 / zero-state remap produces a non-degenerate sequence;
> (e) `below(n)` stays in `[0, n)` and `uniform(low, high)` in
> `[low, high)` over many draws.
>
> **Acceptance criteria**
> - [ ] Test (b) genuinely exercises the spare (assert
>       `state().spare_normal.is_some()` before snapshotting).
> - [ ] Deterministic, no statistical flakiness (fixed seeds, bounds
>       only where distribution is asserted).
> - [ ] No behaviour/API change; std-only.
>
> **Tests to run:** `cargo test rng` then full `cargo test`.
>
> **Out of scope:** changing the RNG algorithm (that would break every
> saved seed/checkpoint), new distributions.

### Issue 6 — example data: runnable forecast sample CSV

**Title:** `[Examples] Add examples/forecast-sales.csv so the forecast quickstart runs as written`
**Labels:** `good first issue`, `help wanted`, `documentation`

**Body:**

> **Context.** `examples/` ships `sample.csv`, `sample.jsonl`,
> `sample.txt`, `qa.jsonl` — but no forecast series, while README
> quickstart and chapter 12 both show
> `train-forecast --data sales.csv --column sales …` with a file the
> reader does not have. Chapter 12 also warns you need "comfortably
> more rows than window + horizon — hundreds of rows work far better
> than dozens", so a 10-row toy would teach the wrong lesson.
>
> **Exact files:** new `examples/forecast-sales.csv`; pointers in
> `README.md` quickstart and `docs/en/12-forecast.md` +
> `docs/my/12-forecast.md`. Reference: `parse_series_csv` /
> `ForecastModel::train` in `src/forecast.rs`, `tests/forecast.rs`
> (sine-series fixture style).
>
> **Task.** Add a synthetic daily-sales CSV (header `date,sales`, ~365
> rows, weekly seasonality + slow trend + deterministic noise — generate
> it with a fixed seed and say so in the PR; no real business data).
> Point the README/ch. 12 commands at
> `examples/forecast-sales.csv --column sales` so they run copy-paste
> from a fresh clone, and state the expected shape of the output
> (validation MAE vs naive baseline — as a range/"should beat naive",
> not an exact number that will rot).
>
> **Acceptance criteria**
> - [ ] From a clean checkout, the documented command trains and
>       `predict-forecast` prints `horizon` finite values.
> - [ ] Data is synthetic, deterministic, and labelled as such in docs.
> - [ ] EN and MY chapter 12 both updated; README command matches.
> - [ ] File is small (plain CSV, no binary).
>
> **Tests to run:** the documented CLI commands end-to-end;
> `cargo test --test forecast`.
>
> **Out of scope:** new forecast features, real datasets, changing
> defaults/window/horizon, app changes.

### Issue 7 — web UI: visible keyboard focus in the WASM demo

**Title:** `[Web] Add :focus-visible outlines to WASM demo controls (keyboard navigation)`
**Labels:** `good first issue`, `help wanted`, `enhancement`

**Body:**

> **Context.** `web/index.html` is phone-readable, light/dark via
> `prefers-color-scheme`, EN/မြန်မာ toggle, labelled controls and
> `role="status"` live regions — but its `<style>` block has no
> `:focus-visible` (or `:focus`) rule, so keyboard users tabbing
> through textareas/inputs/buttons get only the browser default, which
> the custom button styling can make hard to see.
>
> **Exact files:** `web/index.html` (`<style>` only, ideally).
> Reference: `web/README.md` (page contract), `web/test-wasm.mjs`.
>
> **Task.** Add a clear `:focus-visible` outline for `button`,
> `textarea`, `input`, `select` (and the language-toggle buttons) using
> existing CSS variables so it works in both colour schemes; keep
> layout unchanged (outline, not border, so nothing shifts). No new
> strings, so no EN/MY translation needed.
>
> **Acceptance criteria**
> - [ ] Tab through the whole page: focus is clearly visible on every
>       control, in light and dark, at phone (~390px) and desktop width.
> - [ ] No layout shift on focus; mouse click does not show a heavy
>       outline (`:focus-visible`, not plain `:focus`, unless justified).
> - [ ] No JS/engine behaviour change; no CDN/external asset (offline rule).
>
> **Tests to run:** serve `web/` locally per `web/README.md`, keyboard-
> only pass in a real browser (say which browser/OS in the PR);
> `node web/test-wasm.mjs` still passes if you built the wasm.
>
> **Out of scope:** redesign, new controls, changing EN/MY strings,
> `src/wasm.rs` changes.

### Issue 8 — app tests: narrow-phone + desktop-dark widget matrix

**Title:** `[App tests] Widget-test matrix: 320px narrow phone and desktop dark first frame`
**Labels:** `good first issue`, `help wanted`, `enhancement`

**Body:**

> **Context.** `app/test/widget_test.dart` covers phone navigation
> (400×800), phone dark first frame (360×640), and desktop navigation
> rail (1200×800, default brightness). Missing corners where layout
> bugs actually hide: a narrow 320px-wide phone (small/old devices are
> common for this app's audience) and desktop-width dark mode.
>
> **Exact files:** `app/test/widget_test.dart` only (reference:
> `MmApp` in `app/lib/main.dart`; existing tests show the
> `tester.view` / `platformBrightnessTestValue` pattern to copy).
>
> **Task.** Add two widget tests following the existing pattern:
> (a) 320×640, light: app pumps, `Train a model` visible,
> `tester.takeException()` is null, no overflow exception on Train and
> after switching to Bot; (b) 1200×800, dark: navigation rail present,
> first frame exception-free. Use `addTearDown(tester.view.reset)` and
> clear the brightness override like the existing dark test.
>
> **Acceptance criteria**
> - [ ] Both tests pass locally and would fail on a real overflow
>       (verify by temporarily shrinking width further, then revert).
> - [ ] No app code change needed — if a test exposes a real overflow,
>       report it on the issue with the exception text instead of
>       silently widening the test; fixing it can be a follow-up PR.
> - [ ] Test names state size + brightness, matching existing style.
>
> **Tests to run:** `cd app && flutter analyze && flutter test
> test/widget_test.dart` (then full `flutter test` if time allows).
>
> **Out of scope:** golden/screenshot tests, UI redesign, new screens,
> iOS-specific testing (iOS is still device-unverified — see ch. 22/23).

---

## Discussions welcome prep

### 2.1 What cannot be done from the repo (owner-only, GitHub web UI)

These have no repo file that switches them on; templates/links already in
the repo point at them and silently do nothing until enabled:

1. Enabling Discussions itself, and creating/renaming categories
   (slugs are fixed at creation — get them right first time).
2. Category format (Announcement / Q&A-answerable / open-ended) and
   who may post in Announcements.
3. Creating labels (missing labels in templates are silently dropped).
4. Private vulnerability reporting (SECURITY.md link target).
5. Pinning posts; marking a Q&A answer.
6. GitHub Pages source = GitHub Actions (web demo deploy; ch. 14).
7. crates.io publishing (owner account/token) and any iOS signing/
   App Store setup — neither is a Discussions step, both stay
   "not done" in post wording until they actually happen.

### 2.2 Owner checklist (in order)

- [ ] Push/release v3.3.0 (incl. docs ch. 33) first, so every
      link/count below is true when the posts go up. Counts were
      swept in the v3.3.0 change itself (34 chapters in
      `.github/DISCUSSION_TEMPLATE/q-a.yml`, `SUPPORT.md`, welcome
      §2.3; placeholders engine 3.3.0 / app 1.30.0) — re-check them
      if the version moves again before posting.
- [ ] Repo **Settings → General → Features → Discussions** ✔ enable.
      (Optionally set the welcome category/title GitHub offers; the
      real welcome post is §2.3, posted manually.)
- [ ] **Discussions → Categories → New category** × 5, exact slugs
      (template filenames must match slugs):
      | Name | Slug | Format | Notes |
      |---|---|---|---|
      | Announcements | `announcements` | Announcement (maintainers post) | releases, pinned welcome |
      | General | `general` | Open-ended | either language |
      | Q&A | `q-a` | Q&A (answerable) | template `.github/DISCUSSION_TEMPLATE/q-a.yml` |
      | Ideas | `ideas` | Open-ended | template `ideas.yml` |
      | Show and tell | `show-and-tell` | Open-ended | template `show-and-tell.yml` |
      Skip Polls unless wanted. Emoji per category is cosmetic — pick
      simple ones or none; icons-not-emoji rule is for app/UI, category
      emoji is GitHub chrome (owner's call).
- [ ] **Issues → Labels → New label** × 7, exact names/colors/
      descriptions from the canonical list in
      [labels.md](labels.md) (machine-readable twin
      `.github/labels.yml`; `python3 scripts/check-labels.py`
      gates that every label referenced by the templates and the
      Part 1 drafts is in that list): `bug`, `enhancement`,
      `documentation`, `translation`, `good first issue`,
      `help wanted`, `tests`. Templates reference the first four;
      the good-first flow needs `good first issue` + `help
      wanted` on every draft, and Issue 4 also uses `tests`.
      (`good first issue` exact spelling is what GitHub's
      good-first-issues discovery page keys on; missing labels
      are silently dropped, so create them before posting.)
- [ ] **Settings → Security → Private vulnerability reporting** ✔ enable
      (makes `SECURITY.md` + issue-template contact link work).
- [ ] Post §2.3 welcome in **Announcements**, then pin it
      (post `···` menu → Pin discussion). Verify it shows pinned on the
      Discussions index, logged-out view included.
- [ ] Post seed posts §2.4 (Announcements v3.3.0, Show and tell, Ideas);
      optionally pin the v3.3.0 announcement too (GitHub allows a few
      pins — welcome + latest release is a good pair; unpin old release
      posts as new ones land).
- [ ] Create the Part 1 issues (labels now exist), each with
      `good first issue` + `help wanted`.
- [ ] Smoke-test as a visitor: open Discussions logged out / incognito,
      click Q&A "New discussion" (form from `q-a.yml` appears), click
      Issues → New issue (bug/feature/docs forms + Q&A/security contact
      links resolve, no 404).
- [ ] Reply-speed honesty: no SLA is promised anywhere — keep it that
      way; answer in the language the poster used where possible.

### 2.3 Final welcome post (paste into Announcements, then pin)

**Title:** `Welcome to Mm AI Train Engine discussions — ကြိုဆိုပါတယ်!`

> ## Welcome! ကြိုဆိုပါတယ်!
>
> **Mm AI Train Engine** is a free, offline AI **training** engine
> written from scratch in pure Rust (std only, zero crates), plus a
> Flutter app and a browser WASM demo. Train small models on your own
> data, on your own machine — no framework, no API key, no account,
> nothing uploaded. Current release: **v3.3.0** (app 1.30.0),
> docs in English and မြန်မာ (34 chapters): https://github.com/hidecard/mm-ai-train-engine/blob/main/docs/README.md.
>
> Honest scale, up front: these are **tiny** models (tabular MLP, tiny
> GPT/llama, small CNN, audio classifier, forecast model) that learn
> from your data on a phone or laptop CPU. They are not large language
> models and will not chat like one. Two status notes so nobody is
> misled: the iOS app is **simulator-verified in CI** (first green
> run #316; physical device still unverified), and
> the crate is **not on crates.io yet** — build from source or use the
> GitHub Release downloads. The docs state every limit plainly, in both
> languages.
>
> ### Where to post
> - **Q&A** — how do I…? (checked the docs first? 34 chapters, EN + မြန်မာ,
>   and `mm-ai-train <command> --help` is the exact flag reference)
> - **Ideas** — features you wish existed. Project rules apply:
>   std-only core, offline, no API key, honest limits.
> - **Show and tell** — a model you trained: data shape, command, result.
>   Held-out numbers beat training numbers; say which yours are.
>   Never share private training data.
> - **General** — anything else about the project, either language.
> - **Announcements** — releases and project news (maintainer posts).
> - **Bugs** belong in Issues (bug-report template), not here.
> - **Security problems** are never public: see SECURITY.md.
>
> ### Ground rules
> Be kind, especially to beginners and second-language writers — the
> full Code of Conduct applies. Want to contribute? Start with
> CONTRIBUTING.md and the `good first issue` label; contributions in
> English or Myanmar are both welcome. This is a volunteer project:
> replies are best-effort, no promised response time. Clear questions
> with your version, OS, and exact command get answered fastest.
>
> ---
>
> ## မြန်မာ အကျဉ်းချုပ်
>
> **Mm AI Train Engine** ဆိုတာ Rust နဲ့ အစကနေ ကိုယ်တိုင်ရေးထားတဲ့
> offline AI training engine + CLI + Flutter app + browser WASM demo
> ပါ။ Framework မသုံး၊ API key မလို၊ account မလို၊ data ဘယ်ကိုမှ
> upload မလုပ်ပါဘူး။ ကိုယ့်ဒေတာနဲ့ ကိုယ့်စက်ပေါ်မှာပဲ model အသေး
> (tabular MLP, tiny GPT, CNN, audio, forecast) တွေ train လို့ရပါတယ် —
> LLM အကြီးစားတော့ မဟုတ်ပါ။ Docs က English + မြန်မာ ၃၄ ခန်းရှိပြီး
> ကန့်သတ်ချက်တွေကို ရိုးရိုးသားသား ရေးထားပါတယ်။ iOS app က wiring
> လုပ်ထားပေမယ့် Apple device ပေါ်မှာ အတည်မပြုရသေးပါ၊ crates.io
> ပေါ်မှာလည်း မတင်ရသေးပါ။
>
> မေးခွန်းရှိရင် **Q&A**၊ idea ရှိရင် **Ideas**၊ train ထားတဲ့ model
> ပြချင်ရင် **Show and tell** မှာ တင်ပါ — English ဖြစ်ဖြစ် မြန်မာ
> ဖြစ်ဖြစ် ရပါတယ်။ Bug ဆိုရင် Issues က bug-report template ကို
> သုံးပါ၊ security ပြဿနာဆိုရင် public မတင်ဘဲ SECURITY.md အတိုင်း
> private report လုပ်ပါ။ Private training data, token, keystore
> တွေကို public thread မှာ ဘယ်တော့မှ မတင်ပါနဲ့။

### 2.4 Seed discussion posts (paste-ready)

**Seed 1 — Announcements (post first, pin alongside welcome)**
Title: `Mm AI Train Engine v3.3.0 released`

> **v3.3.0 is out.**
> - Desktop app bundles in every release: Linux
>   (`mm-ai-train-app-linux-x64.tar.gz`), Windows
>   (`mm-ai-train-app-windows-x64.zip`) and macOS universal
>   (`mm-ai-train-app-macos-universal.zip`, arm64 + Intel,
>   fat Rust dylib inside) now ship beside the CLI archives
>   and Android APK — 7 assets, gated exactly, `SHA256SUMS`
>   covering all of them. v3.0 shipped CLI+APK only; that
>   gap is closed and gate-checked so it cannot recur
>   silently. macOS bundle is unsigned (Gatekeeper warns;
>   Developer ID signing/notarization stay owner-gated).
> - macOS CI first green was run #348, so its
>   continue-on-error mask is removed — macOS now gates CI
>   like iOS (first green #316). See docs chapter 30.
> - v3.3.0: the app's Model library is searchable — search
>   by name/kind/format, kind filter chips, sort by newest /
>   name / largest, with a live count and a clear-filters
>   empty state. App 1.30.0. Docs chapter 33.
> - v3.3.0: a committed Podfile.lock must now prove it is
>   fresh — its PODFILE CHECKSUM must match the SHA-1 of the
>   committed Podfile, gate-checked on Linux. No lock is
>   committed yet; the real locks still come from the CI
>   artifact (runbook in docs chapter 33), never hand-written.
> - v3.1.2: the Windows desktop bundle job is pinned to
>   the windows-2022 runner (the floating windows-latest
>   image's Visual Studio broke the pinned Flutter build);
>   gate-checked so it cannot float again. Docs chapter 32.
> - v3.1.1: release bundle listings no longer pipe into
>   `head` (SIGPIPE/BrokenPipe under pipefail could
>   false-fail a good archive); they redirect to a temp
>   file first, and the gate forbids the pipe form.
>   See docs chapter 31.
> - Community pack refreshed to v3.3.0/34 chapters (welcome,
>   seed posts, 8 good-first-issue drafts).
> - Version sweep: engine 3.3.0 / app 1.30.0 everywhere (README,
>   docs index, About page, templates, SUPPORT).
> - App 1.30.0: About Docs row now says 34 chapters (EN+MY),
>   plus a Downloads row naming the desktop bundles.
> Details: docs/en/30-desktop-release-bundles.md,
> docs/en/31-release-sigpipe-fix.md,
> docs/en/32-windows-runner-pin.md and
> docs/en/33-library-search-podfile-lock.md (+ docs/my/ twins).
>
> Downloads (desktop app bundles for Linux/Windows/macOS, CLI
> archives, Android APK, `SHA256SUMS`) are on the GitHub Release
> page; or build from source with `cargo build --release`
> (Rust 1.70+). The browser WASM demo needs no install and
> uploads nothing.
>
> Honest status, unchanged unless noted above: iOS is
> **simulator-verified in CI (first green run #316), physical
> device still unverified** [UPDATE ONLY WITH DEVICE EVIDENCE];
> the crate is **not published on crates.io yet**; models are tiny and
> CPU-only by design. Full details and limits: CHANGELOG + docs ch. 33.
>
> Questions → Q&A. Bugs → issue template (version + OS + exact command).
> မြန်မာလိုလည်း မေးလို့ရပါတယ်။

**Seed 2 — Show and tell (prompt post)**
Title: `[Show] What have you trained? / ဘာတွေ train ထားလဲ?`

> First Show-and-tell thread: show us a model you trained with Mm AI
> Train Engine — tabular, text, image, audio, or forecast; CLI, app, or
> browser demo. English or မြန်မာ.
>
> A good post says: model type, data shape (rows/columns/classes —
> describe it, **never upload private data**), the command or app steps,
> and the result. Held-out numbers (data the model never trained on)
> are worth more than training numbers — say which yours are, and
> mention the naive baseline for forecasts. Screenshots welcome.
>
> Small and weird beats big and vague: a 200-row CSV that taught you
> something is exactly what this engine is for.

**Seed 3 — Ideas (prompt post)**
Title: `[Idea] What should the engine learn to do next?`

> What can you not do today that you wish you could? Post it here (or
> use the Ideas form) in English or မြန်မာ: the problem first, then
> your idea, example commands/UI welcome.
>
> The project rules are not negotiable, so ideas that fit land fastest:
> Rust core stays **std-only, zero crates**; training/prediction stay
> **offline, no API key, no account**; limits are stated honestly (no
> fake/partial support dressed up as working); docs land in **English +
> Myanmar** together. "Add a big pretrained model / call a cloud API"
> is out of scope by design — "train this small thing on my own data,
> offline" is the sweet spot.
>
> No promises on timing — this is a volunteer project — but every idea
> gets read, and well-scoped ones may become `good first issue`s.

**Optional Seed 4 — Q&A example (only if owner wants the category to
not look empty; post question, then answer it and mark the answer)**
Title: `[Q&A] Why does my tiny GPT produce broken words?`

> Q: I trained `train-text` on my notes and `chat` replies with
> half-words. Is it broken?
>
> A (maintainer): Almost certainly not — that is the honest behaviour
> of a tiny CPU model (default ~170k parameters; the browser demo's is
> ~50k). It memorizes phrases and style from your data; it does not
> understand, and early epochs especially produce broken words. More
> epochs, more/cleaner text, and Q&A-format data (`examples/qa.jsonl`)
> help it pattern-match your material better, but it will not chat
> like a large language model — by design, offline, on your machine.
> See docs ch. 3 (EN/MY) and README "Honest limits". If output is
> empty/garbled bytes rather than broken words, that *is* a bug —
> file it with version, OS, exact command and a small synthetic sample.

---

