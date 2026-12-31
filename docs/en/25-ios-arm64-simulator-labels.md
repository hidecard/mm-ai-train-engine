# iOS arm64-simulator target fix, labels list prep, version sweep (v2.6)

Engine 2.6.0, app 1.23.0. No model format or CLI behaviour changed.
This release fixes the iOS CI Rust target list so toolchain setup
cannot fail before the build on an unavailable target, prepares the
canonical GitHub labels list the community pack references (files
only — nothing is created or posted by this change), and sweeps
every version surface to engine 2.6.0 / app 1.23.0 / docs 25
chapters.

## iOS CI: arm64 simulator target only

The previous target list included `x86_64-apple-ios-sim`, which is
not an available rust-std target on the arm64 `macos-26` runner:
the `dtolnay/rust-toolchain` step fails installing it, before Rust
compiles anything, Flutter runs, or any build starts. A target the
runner cannot install must not be in the list at all. v2.6 removes
that whole failure class:

- **Two targets, everywhere.** `aarch64-apple-ios` (device) and
  `aarch64-apple-ios-sim` (arm64 simulator) only — in the
  `.github/workflows/ci.yml` iOS job targets, in
  `scripts/build-ios-ffi.sh`, and in the docs. No other iOS target
  is requested, built, or staged.
- **The build script matches.** `scripts/build-ios-ffi.sh` has a
  single `SIM_TARGET` (the arm64 simulator target); the simulator
  archive is that arm64 slice copied as-is, with no `lipo` fat
  simulator library to assemble, and its verify step expects
  arm64 only.
- **The Linux gate enforces it.** `scripts/check-ffi-symbols.py`
  (Ubuntu `wasm` job, no Mac needed) now fails if
  `x86_64-apple-ios-sim` or an x86_64 simulator slice returns in
  `ci.yml` or the build script — so this cannot silently regress.

**Honest limit: no Intel simulator slice, still unverified.** The
Intel-Mac x86_64 simulator slice is no longer built or staged; the
arm64 simulator (Apple Silicon / the CI runner) is the supported
simulator path. This fix is static + gate-tested on Linux and
remains unverified on Apple hardware until the iOS CI job goes
green, so the job stays `continue-on-error`, and a simulator green
is still not a device/App Store verification. `Podfile.lock` still
awaits a Mac.

## Missing labels: canonical list prep (files only)

Issue templates and good-first-issue drafts can name labels that do
not exist in the repo yet, and GitHub silently drops a missing
label instead of erroring — so the gap is invisible until someone
notices an unlabelled issue. v2.6 prepares the fix as files:
`.github/labels.yml` is the new canonical labels list,
`docs/community/labels.md` is the owner checklist for creating
them, and `scripts/check-labels.py` is the gate that keeps them in
sync. The canonical labels are `bug`, `enhancement`,
`documentation`, `translation`, `good first issue`, `help wanted`,
and `tests`; every label referenced by the issue templates and the
8 good-first-issue drafts is in that list (Issue 4 now uses
`tests`), and the gate fails if a template or draft ever
references a label outside the canonical list, so a new draft
cannot reintroduce a silently dropped label. **Nothing is
created or posted by this change** — the
owner still creates the labels in the GitHub web UI, following the
checklist, so the names created match the names referenced.

## Version sweep + app About (1.23.0)

Every surface now agrees: engine 2.6.0, `app/pubspec.yaml`
1.23.0+25, About app/build/engine labels, Docs row "25 chapters",
README + docs index (chapter 25 EN+MY listed), and this chapter.
Historical chapters/changelog entries keep their own versions.
Covered by `app/test/v26_about_docs_test.dart` at phone and
desktop widths in light and dark mode, including the honest
absent-engine label.

## Not in v2.6

No iOS green run, device test, signing, or App Store setup yet
(next CI run decides); no `Podfile.lock` (needs a Mac); no
crates.io publish (owner decision/token); labels and Discussions
not created or posted from the repo (owner web-UI steps, list and
checklist ready); no Intel x86_64 simulator slice (arm64 simulator
only); no MP3/OGG decoding (audio stays WAV/FLAC).
