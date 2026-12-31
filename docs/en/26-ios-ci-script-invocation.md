# iOS CI script invocation fix, version sweep (v2.7)

Engine 2.7.0, app 1.24.0. No model format or CLI behaviour changed.
This release fixes how the iOS build script is invoked in CI so the
step cannot fail before the build on a shell lookup, and sweeps
every version surface to engine 2.7.0 / app 1.24.0 / docs 26
chapters.

## iOS CI: `bash scripts/build-ios-ffi.sh` everywhere

The iOS job ran the build script as a bare
`scripts/build-ios-ffi.sh` (and `scripts/build-ios-ffi.sh verify`).
A bare relative path like that is not executed from the working
directory — the shell treats it as a PATH lookup, `scripts/` is not
on PATH, and the step fails with command-not-found before Rust
compiles anything, Flutter runs, or any build starts. The
dot-slash form (`./scripts/build-ios-ffi.sh`) would run, but only
while the executable bit survives checkout on every runner.
v2.7 removes that whole failure class:

- **One invocation form, everywhere.** `bash
  scripts/build-ios-ffi.sh` and `bash scripts/build-ios-ffi.sh
  verify` — in the `.github/workflows/ci.yml` iOS job, in the
  script's own usage header and error messages, in the Xcode
  stage-script warning, and in the docs (chapter 22's iOS wiring
  steps and this chapter). The release workflow
  (`.github/workflows/release.yml`) invokes no shell script
  today; it is covered by the same gate so it cannot gain a
  broken form later. `bash scripts/...` needs neither PATH nor
  the executable bit.
- **The Linux gate enforces it.** `scripts/check-ffi-symbols.py`
  (Ubuntu `wasm` job, no Mac needed) now scans the code lines of
  every workflow in `.github/workflows/` and fails if any
  dot-slash script invocation (`./scripts/...`) or bare
  `scripts/<name>.sh` invocation returns, and requires the exact
  `bash scripts/build-ios-ffi.sh` (+ `verify`) run lines in
  `ci.yml` — so this cannot silently regress. The gate was
  negative-tested: reintroducing either forbidden form in
  `ci.yml` or `release.yml` makes it fail.

**Honest limit: still unverified on Apple hardware.** This fix is
static + gate-tested on Linux; the iOS job stays
`continue-on-error` until its first green on a Mac runner, and a
simulator green is still not a device/App Store verification.
`Podfile.lock` still awaits a Mac. The arm64-simulator-only
target rule from v2.6 is unchanged.

## Version sweep + app About (1.24.0)

Every surface now agrees: engine 2.7.0, `app/pubspec.yaml`
1.24.0+26, About app/build/engine labels, Docs row "26 chapters",
README + docs index (chapter 26 EN+MY listed; the README list
also gains the missing chapter 25 entry), SUPPORT, issue/Q&A
templates, labels list, and the community pack refreshed to
v2.7.0/26 chapters (files only — nothing posted or created).
Historical chapters/changelog entries keep their own versions.
Covered by `app/test/v27_about_docs_test.dart` at phone and
desktop widths in light and dark mode, including the honest
absent-engine label.

## Not in v2.7

No iOS green run, device test, signing, or App Store setup yet
(next CI run decides); no `Podfile.lock` (needs a Mac); no
crates.io publish (owner decision/token); labels and Discussions
not created or posted from the repo (owner web-UI steps, list and
checklist ready); no Intel x86_64 simulator slice (arm64 simulator
only); no MP3/OGG decoding (audio stays WAV/FLAC).
