# iOS CI default-Xcode fix, post-ready community pack, version sweep (v2.5)

Engine 2.5.0, app 1.22.0. No model format or CLI behaviour changed.
This release simplifies the iOS CI job so a diagnostics/Xcode-select
step can never kill it before the build, refreshes the Discussions
welcome + good-first-issue pack to post-ready v2.5.0 wording
(files only — nothing is posted by this change), and sweeps every
version surface to engine 2.5.0 / app 1.22.0 / docs 24 chapters.

## iOS CI: default Xcode, non-fatal diagnostics

The run after v2.4 failed about 15 seconds in, at the Xcode
select/diagnostics step — before Rust, Flutter, or any build ran.
A step that only *prints* toolchain versions must never be able to
fail the job, and picking a "newest" Xcode with a script is one
more thing that can exit 1 on a runner image change. v2.5 removes
that whole failure class:

- **Runner default Xcode, always.** No `xcode-select -s/--switch`,
  no newest-Xcode select script, no `DEVELOPER_DIR` override. The
  pinned `macos-26` runner's default Xcode is the one Flutter
  3.35.7 builds with; if that pairing ever breaks, the fix is a
  deliberate runner/Flutter bump, not a select script.
- **Diagnostics are non-fatal.** The toolchain step is
  `continue-on-error: true` and every line is guarded
  (`sw_vers || true`, `xcode-select -p || echo …`,
  `xcodebuild -version || echo …`, `pod --version || echo …`). It
  still prints `DEVELOPER_DIR` (or that it is unset = runner
  default) so a failure log shows which Xcode was in play.
  `flutter --version` is guarded the same way; `flutter pub get`
  stays fatal, because the build genuinely needs it.
- **The real build still fails loudly.** Nothing here masks the
  build, symbol check, or log-artifact steps: if Xcode is truly
  broken, `flutter build ios` fails with its verbose log uploaded,
  which is the evidence needed to fix it. The job also stays
  `continue-on-error` at job level until its first green run.
- **The Linux gate enforces it.** `scripts/check-ffi-symbols.py`
  (Ubuntu `wasm` job, no Mac needed) now fails if `ci.yml`
  reintroduces `xcode-select -s/--switch`, a `DEVELOPER_DIR`
  override, or unguarded diagnostics — so this cannot silently
  regress.

**Honest status: still unverified on Apple hardware.** This fix is
static + gate-tested on Linux; only the next macOS CI run proves
the job gets past setup into the actual build, and a simulator
green is still not a device/App Store verification. `Podfile.lock`
still awaits a Mac.

## Community pack: post-ready (files only)

`docs/community/discussions-welcome.md` and
`docs/community/good-first-issues.md` are refreshed to v2.5.0:
welcome post (EN + Myanmar summary, 24 chapters / ၂၄ ခန်း), the
8 good-first-issue drafts (re-checked against the current tree —
chapter 12's univariate wording, the README Myanmar-summary gaps,
missing `examples/forecast-sales.csv`, and the web focus-visible
gap are all still real), the ordered owner checklist, and seed
posts with a v2.5.0 announcement. **Nothing is posted by this
change** — posting, pinning, labels, and categories remain owner
GitHub web-UI steps, done after v2.5.0 is pushed/released so every
version and count in the posts is true. The honest status lines
stay: iOS unverified until CI green, crates.io not published.

## Version sweep + app About (1.22.0)

Every surface now agrees: `Cargo.toml`/`Cargo.lock` 2.5.0,
`app/pubspec.yaml` 1.22.0+24, About app/build/engine labels, Docs
row "24 chapters", README + docs index (chapter 24 EN+MY listed),
app README, `SUPPORT.md`, bug/Q&A template placeholders
(engine 2.5.0 / app 1.22.0, 24 chapters), community pack, and this
chapter. Historical chapters/changelog entries keep their own
versions. Covered by `app/test/v25_about_docs_test.dart` at phone
(360×640) and desktop (1280×800) widths in light and dark mode,
including the honest absent-engine label.

## Not in v2.5

No iOS green run, device test, signing, or App Store setup yet
(next CI run decides); no `Podfile.lock` (needs a Mac); no
crates.io publish (owner decision/token); Discussions/good-first
issues not posted from the repo (owner web-UI steps, pack ready);
no MP3/OGG decoding (audio stays WAV/FLAC).
