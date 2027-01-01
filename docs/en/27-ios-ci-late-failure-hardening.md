# iOS CI late-failure hardening, version sweep (v2.8)

Engine 2.8.0, app 1.25.0. No model format or CLI behaviour changed.
The iOS CI job now runs about 4m25 before exit 1 — it gets deep
into pod install / xcodebuild / link, unlike the early failures
fixed in v2.5 (Xcode select, ~15s), v2.6 (x86_64 rust-std target)
and v2.7 (bare script invocation). This release statically audits
every late stage and hardens each likely failure, and sweeps every
version surface to engine 2.8.0 / app 1.25.0 / docs 27 chapters.

## Audit: likely late failures, ranked

1. **x86_64 simulator slice vs arm64-only Rust archive (most
   likely).** No `EXCLUDED_ARCHS` existed anywhere. The staged
   simulator library is `aarch64-apple-ios-sim` only (no x86_64
   slice since v2.6), so if Xcode/CocoaPods also builds an x86_64
   simulator slice, `-force_load` fails in `ld` with missing
   `mmte_*` symbols — minutes into the build, exactly the
   observed timing.
2. **Implicit `pod install` with no `Podfile.lock`.** Pods were
   installed inside `flutter build`, resolving fresh every run
   (no lock committed — it needs a Mac to generate). A resolve,
   specs-repo, or Ruby/CocoaPods failure hid inside the Flutter
   log, indistinguishable from a compile failure.
3. **Stage script arch blindness.** It copied the staged slice
   without checking it contains the archs Xcode is linking, so
   failure (1) surfaced as a cryptic link error, not its cause.
4. **Deployment target only at project level.** Runner and
   RunnerTests inherited 13.0; a pod xcconfig or template drift
   could silently change the effective target.
5. **nm check / app-bundle path.** Already hardened (file capture
   instead of `nm | grep -q`, debug-dylib scan); kept, plus
   `lipo -archs` output so the linked archs are in the log.

## Hardening

- **Simulator arch:** `"EXCLUDED_ARCHS[sdk=iphonesimulator*]" =
  x86_64` in all 9 `project.pbxproj` configurations (project +
  Runner + RunnerTests × Debug/Release/Profile), and
  `EXCLUDED_ARCHS[sdk=iphonesimulator*] = 'i386 x86_64'` for
  every pod target in the Podfile `post_install`.
  `IPHONEOS_DEPLOYMENT_TARGET = 13.0` is now explicit in all 9
  configurations too.
- **Stage script:** prints platform/archs/deployment target and
  verifies with `lipo -archs` that the staged archive contains
  every arch in `$ARCHS`; on mismatch it fails immediately,
  naming `EXCLUDED_ARCHS` as the fix (simulated on Linux with a
  fake `xcrun`: arm64 passes, arm64+x86_64 fails with the named
  error).
- **Split, named, verbose CI steps:** toolchain diagnostics →
  Rust targets → FFI parity → build+stage Rust → verify staged
  libraries → Flutter setup → `flutter pub get` (asserts
  `Generated.xcconfig` exists, which the Podfile requires) →
  **CocoaPods install (explicit, verbose)** → resolved build
  settings (non-fatal: `ARCHS`/`EXCLUDED_ARCHS`/deployment
  target) → simulator build (verbose) → nm symbol check →
  failure summary (error lines + log tails) → artifact upload
  **always**.
- **Podfile.lock handling:** if a lock exists, `pod install
  --deployment --verbose` pins resolution and fails on drift; if
  not, plain `pod install --verbose` generates it, the step
  asserts `Podfile.lock` + `Pods/` exist, prints the lock and
  its SHA-256, and the artifact upload includes
  `app/ios/Podfile.lock` every run — so the first run that
  generates one produces the file to commit, after which
  `--deployment` takes over. No `--repo-update` (slow spec-repo
  clone).
- **Gate:** `scripts/check-ffi-symbols.py` (Ubuntu, no Mac)
  requires the 9× `EXCLUDED_ARCHS` + 9× deployment target, the
  Podfile exclusion, the stage-script arch check, the named
  steps in pub-get → pods → build → nm order, both pod-install
  forms, the lock artifact, and forbids `--repo-update`.
  Negative-tested: removing one `EXCLUDED_ARCHS`, the
  `--deployment` form, or the Podfile exclusion each fail it.

**Honest limit: still unverified on Apple hardware.** This is a
static audit + Linux gate/simulation; the iOS job stays
`continue-on-error` until its first green on a Mac runner, and a
simulator green is still not a device/App Store verification. If
the next run still fails, the named step + failure summary +
uploaded logs/lock identify the stage and cause directly.

## Version sweep + app About (1.25.0)

Every surface now agrees: engine 2.8.0, `app/pubspec.yaml`
1.25.0+27, About app/build/engine labels, Docs row "27 chapters",
README + docs index (chapter 27 EN+MY listed), SUPPORT, issue/Q&A
templates, labels list, and the community pack refreshed to
v2.8.0/27 chapters (files only — nothing posted or created).
Historical chapters/changelog entries keep their own versions.
Covered by `app/test/v28_about_docs_test.dart` at phone and
desktop widths in light and dark mode, including the honest
absent-engine label.

## Not in v2.8

No iOS green run, device test, signing, or App Store setup yet
(next CI run decides; commit the generated `Podfile.lock` from
the `ios-build-log` artifact when it appears); no crates.io
publish (owner decision/token); labels and Discussions not
created or posted from the repo (owner web-UI steps, list and
checklist ready); no Intel x86_64 simulator slice (arm64
simulator only); no MP3/OGG decoding (audio stays WAV/FLAC).
Parallel audit also noted, left for a later release: macOS has
no committed Podfile (first `flutter build macos` auto-generates
one; Release builds universal while the staged Rust dylib is
single-arch), and `release.yml` builds no Apple app (macOS entry
is the Rust CLI on floating `macos-latest`).
