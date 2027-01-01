# Apple Podfile + release audit, macOS CI, version sweep (v3.0)

Engine 3.0.0, app 1.27.0. No model format or CLI behaviour changed.
This release closes the safe half of the Apple gaps left open in
chapter 28: macOS had no committed Podfile, neither platform had a
committed `Podfile.lock`, and `release.yml` built no Apple app on a
floating `macos-latest` runner. The iOS job is required and green
(CI run #330); everything added here is written without a Mac and
labelled as such until a macOS CI run proves it.

## macOS Podfile gap — closed (files), unproven (build)

- `app/macos/Podfile` is now committed, from the Flutter 3.35.7
  `Podfile-macos` template: `platform :osx, '10.15'` (matching
  `MACOSX_DEPLOYMENT_TARGET = 10.15` in all 3 project configs),
  `flutter_macos_podfile_setup`, `flutter_install_all_macos_pods`,
  Runner + RunnerTests targets. The only native plugin is
  `file_picker`; the Rust engine is not a pod — its cdylib is
  bundled by the Runner script phase from `app/native/macos/`.
- `post_install` floors every pod at `MACOSX_DEPLOYMENT_TARGET`
  10.15 (file_picker's macOS podspec declares 10.13), the macOS
  twin of the iOS 13.0 floor.
- The Pods xcconfig includes the Flutter tool injects when a
  Podfile exists are pre-committed in
  `app/macos/Flutter/Flutter-Debug.xcconfig` /
  `Flutter-Release.xcconfig`
  (`#include? "Pods/Target Support Files/Pods-Runner/..."`), so a
  first Mac build does not mutate the working tree.
- New `macos` CI job (pinned `macos-26`, debug only) mirrors the
  ios job: diagnostics, gate, `cargo build --release --lib`
  staged to `app/native/macos/`, `flutter pub get` asserting
  `Flutter-Generated.xcconfig`, explicit verbose `pod install`
  with Podfile.lock handling, verbose
  `flutter build macos --debug`, then an nm check that the
  bundled `Contents/Frameworks/libmm_ai_train_engine.dylib`
  defines every `mmte_*` export. Failure summary + log/lock
  artifact on every run.
- **Masked until first green:** the job carries job-level
  `continue-on-error: true`, the same rule iOS had until CI run
  #316. Remove it in the release after the first green run and
  record that run number in `ci.yml`. The gate allows a job-level
  mask only in this job; the ios job must never regain one.
- **Debug only, honestly:** Debug is `ONLY_ACTIVE_ARCH` (arm64 on
  the runner). A Release build is universal while the staged Rust
  dylib is single-arch, so Release/universal macOS stays unproven
  until a fat (arm64 + x86_64) dylib is staged and built in CI.
  The gate forbids `flutter build macos --release` in CI until
  then. The Runner Embed phase now also verifies staged dylib
  archs cover `$ARCHS` via `lipo -archs` and fails loudly on
  mismatch (a universal app carrying a single-arch dylib must
  not silently degrade to the Dart fallback; Linux-simulated),
  and `scripts/build-ffi.sh desktop` stages the macOS dylib to
  `app/native/macos/` where the Embed phase reads it, not only
  `app/build/ffi/`.

## Podfile.lock handling prep (iOS + macOS)

No lock is committed yet on either platform, and none is faked:
a real lock carries CocoaPods spec checksums that only a Mac
(`pod install`) can generate. What v3.0 prepares:

1. Both `app/ios/.gitignore` and `app/macos/.gitignore`
   explicitly un-ignore the lock (`!Podfile.lock`); `Pods/`
   stays ignored. A generated lock can always be committed.
2. Both CI jobs handle the lock the same way: committed lock →
   `pod install --deployment --verbose` (resolution pinned,
   drift fails loudly); no lock → plain verbose `pod install`
   generates it, the step prints it with its SHA-256, and the
   `ios-build-log` / `macos-build-log` artifact uploads it.
3. Owner step to finish: download the lock from the artifact,
   commit it as `app/ios/Podfile.lock` /
   `app/macos/Podfile.lock` unchanged, and the next run switches
   to `--deployment` by itself. Do not hand-edit checksums.
4. Gate: `scripts/check-ffi-symbols.py` validates any committed
   lock is a real CocoaPods lock (`PODS:` / `DEPENDENCIES:` /
   `SPEC CHECKSUMS:` / `PODFILE CHECKSUM:` / `COCOAPODS:`
   sections, `file_picker` resolved, 40-hex podfile checksum)
   and fails on a placeholder. Negative-tested on Linux.

## Release Apple gap audit

`release.yml` audit (v3.0), safe fixes applied, the rest gated:

| Gap | v3.0 |
|---|---|
| macOS CLI on floating `macos-latest` | **Fixed:** pinned `macos-26` (release + CI rust matrix), gate-checked; archive name unchanged, binary asserted arm64 as the name promises, build jobs time out at 60m |
| No macOS app in releases | Not added: macOS debug CI must go green first, then Release/universal + fat dylib, then signing/notarization (owner Apple ID/cert) before any app zip ships |
| No iOS app/IPA in releases | Not added: iOS is simulator-verified only; device build needs signing/provisioning (owner), TestFlight/App Store after that |
| macOS CLI unsigned/unnotarized | Unchanged, documented: Gatekeeper will warn; Developer ID signing + notarization need the owner's certificate |
| Android APK signing | Unchanged: debug-signed until owner keystore (chapter 10) |

Shipping an unproven Apple app in a release would be worse than
shipping none: the order is CI green → universal/fat → signing →
release artifact, each step evidenced.

## Version sweep + app About (1.27.0)

Every surface now agrees: engine 3.0.0, `app/pubspec.yaml`
1.27.0+29, About app/build/engine labels, Docs row "29 chapters",
README + docs index (chapter 29 EN+MY listed), app README,
SUPPORT, issue/Q&A templates, labels list, and the community
pack refreshed to v3.0.0/29 chapters (files only — nothing posted
or created; the welcome/seed iOS status now says
simulator-verified, matching chapter 28). Historical
chapters/changelog entries keep their own versions. Covered by
`app/test/v30_about_docs_test.dart` at phone and desktop widths
in light and dark mode, including the honest absent-engine label.

## Not in v3.0

No committed `Podfile.lock` yet on either platform (commit from
the CI artifacts — prep above); macOS app build unproven until
the `macos` CI job's first green (masked until then);
Release/universal macOS, fat Rust dylib, Developer ID
signing/notarization, iOS device/signing/TestFlight/App Store —
all still open and not claimed; no Apple app in `release.yml`
yet (CLI only, now pinned); no crates.io publish (owner
decision/token); labels and Discussions not created or posted
from the repo (owner web-UI steps); no Intel x86_64 iOS
simulator slice; no MP3/OGG decoding (audio stays WAV/FLAC).
