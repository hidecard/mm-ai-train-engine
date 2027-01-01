# iOS CI first green, continue-on-error removed, version sweep (v2.9)

Engine 2.9.0, app 1.26.0. No model format or CLI behaviour changed.
The iOS CI job got its **first green in CI run #316** — the v2.8
late-failure hardening (chapter 27) did its job on a real macOS
runner. This release removes the mask that hid iOS failures and
sweeps every version surface to engine 2.9.0 / app 1.26.0 / docs
28 chapters.

## What the green run proves

CI run #316 passed the whole `ios` job on the pinned `macos-26`
runner, end to end:

- Rust static libraries built + staged for `aarch64-apple-ios`
  (device) and `aarch64-apple-ios-sim` (arm64 simulator), staged
  archs verified against `$ARCHS`;
- `flutter pub get`, explicit verbose `pod install` with
  Podfile.lock handling, resolved build settings shown;
- `flutter build ios --simulator --debug --no-codesign` built the
  Runner app;
- the nm check confirmed every `mmte_*` Rust export is a defined
  symbol linked into Runner (so Dart `DynamicLibrary.process()`
  can find them).

That closes the failure chain from v2.3–v2.8: default-Xcode
diagnostics (v2.5), arm64-simulator-only targets (v2.6),
`bash scripts/...` invocation (v2.7), and EXCLUDED_ARCHS +
explicit pods + named steps (v2.8).

## continue-on-error removed

- **Job level: removed.** The `ios` job no longer carries
  `continue-on-error: true`; an iOS failure now fails the whole
  workflow instead of being masked. The ci.yml comment records
  CI run #316 as the green that justified removing it.
- **Step level: kept, deliberately, for diagnostics only.** The
  toolchain-diagnostics and resolved-build-settings steps stay
  non-fatal — they print context and never gate the build; the
  real build and nm steps decide, loudly, with the failure
  summary + log artifact on red.
- **Gate:** `scripts/check-ffi-symbols.py` now forbids a job-level
  (4-space) `continue-on-error` in ci.yml, requires exactly the
  two diagnostics step-level ones, and requires the CI #316
  record in the comment. Negative-tested: re-adding the job-level
  flag fails the gate on plain Linux.
- Chapter 23 (EN+MY) carries the matching v2.9 update note, as
  its v2.4 text asked for when the flag came off.

**Honest scope: simulator-verified, device not.** CI #316 proves
the arm64 **simulator** build + symbol linking on a Mac runner.
It does not prove a physical iPhone/iPad run, code signing,
provisioning, TestFlight, or App Store submission — none of that
has been done or is claimed. README and app README now say
exactly that. There is still no Intel x86_64 simulator slice
(arm64 simulator only), and no committed `Podfile.lock` in the
repo yet — the CI step still generates/uploads it as an artifact
and switches to `pod install --deployment` once it is committed.

## Version sweep + app About (1.26.0)

Every surface now agrees: engine 2.9.0, `app/pubspec.yaml`
1.26.0+28, About app/build/engine labels, Docs row "28 chapters",
README + docs index (chapter 28 EN+MY listed), app README,
SUPPORT, issue/Q&A templates, labels list, and the community
pack refreshed to v2.9.0/28 chapters (files only — nothing posted
or created). Historical chapters/changelog entries keep their own
versions. Covered by `app/test/v29_about_docs_test.dart` at phone
and desktop widths in light and dark mode, including the honest
absent-engine label.

## Not in v2.9

No physical-device test, signing, TestFlight, or App Store setup
(simulator-verified only — see above); no committed
`Podfile.lock` yet (commit it from the `ios-build-log` artifact);
no crates.io publish (owner decision/token); labels and
Discussions not created or posted from the repo (owner web-UI
steps, list and checklist ready); no Intel x86_64 simulator
slice; no MP3/OGG decoding (audio stays WAV/FLAC). Still open
from the v2.8 audit: macOS has no committed Podfile (first
`flutter build macos` auto-generates one; Release builds
universal while the staged Rust dylib is single-arch), and
`release.yml` builds no Apple app (macOS entry is the Rust CLI
on floating `macos-latest`).
