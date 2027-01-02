# Desktop release bundles, macOS CI first green, version sweep (v3.1)

Engine 3.1.0, app 1.28.0. No model format or CLI behaviour changed.
This release fixes the v3.0 release-asset gap: the v3.0 GitHub
Release shipped only the three CLI archives and the Android APK —
desktop app users had no bundle to download. Auditing
`release.yml` against v2.9 showed the desktop bundles were never
there (not dropped in v3.0): the workflow had only ever built the
CLI matrix and the APK. v3.1 adds the missing desktop jobs, gates
the publish step on the exact asset set, and removes the macOS CI
mask after its first green run.

## The 7 release assets (exact set, gated)

Every release now publishes exactly these, plus `SHA256SUMS`
covering all seven:

| Asset | What it is |
|---|---|
| `mm-ai-train-app-linux-x64.tar.gz` | Flutter Linux bundle + Rust engine (`lib/libmm_ai_train_engine.so`) |
| `mm-ai-train-app-windows-x64.zip` | Flutter Windows bundle + Rust engine (`mm_ai_train_engine.dll` beside the exe) |
| `mm-ai-train-app-macos-universal.zip` | Flutter macOS `.app`, universal (arm64 + Intel), fat Rust dylib in `Contents/Frameworks/` |
| `mm-ai-train-linux-x64.tar.gz` | CLI only |
| `mm-ai-train-windows-x64.zip` | CLI only |
| `mm-ai-train-macos-arm64.tar.gz` | CLI only (arm64) |
| `mm-ai-train-android.apk` | Android app (debug-signed until owner keystore, chapter 10) |

The publish job refuses to release on any other set: a gate step
compares the downloaded artifacts against the exact expected list
(missing **or** extra fails, with a diff), checks every asset is
non-empty, then writes `SHA256SUMS` with one line per asset and
verifies it with `sha256sum -c` before uploading
(`fail_on_unmatched_files: true`). Every upload step uses
`if-no-files-found: error`, and no release job or step carries
`continue-on-error` — a failed bundle fails the release instead of
shipping without it, which is how v3.0 went out short.

## How each desktop bundle is built

- **Linux** (`desktop-linux`, ubuntu): installs the GTK3 desktop
  build dependencies (`clang cmake ninja-build pkg-config
  libgtk-3-dev liblzma-dev libstdc++-12-dev`), builds the Rust cdylib and stages it
  at `app/native/linux/` (where `linux/CMakeLists.txt` bundles it
  into `bundle/lib/`), then `flutter build linux --release`. The
  job verifies the executable, `lib/libapp.so` (release, not
  debug) and `lib/libmm_ai_train_engine.so` are all in the bundle
  before packaging — a bundle without the Rust engine would
  silently degrade to the Dart fallback, so it fails instead.
- **Windows** (`desktop-windows`, windows-latest): stages
  `mm_ai_train_engine.dll` at `app/native/windows/`
  (`windows/CMakeLists.txt` installs it beside the exe, where the
  loader looks), `flutter build windows --release`, verifies exe +
  DLL + `data/app.so`, zips the bundle folder.
- **macOS** (`desktop-macos`, pinned `macos-26`): a Release build
  is universal, so the staged Rust dylib must be **fat** — the job
  builds both `aarch64-apple-darwin` and `x86_64-apple-darwin`,
  `lipo -create`s them into `app/native/macos/`, asserts both
  slices, runs the same explicit verbose `pod install` (with
  Podfile.lock handling) as CI, then
  `flutter build macos --release`. It verifies the bundled
  `Contents/Frameworks/libmm_ai_train_engine.dylib` carries both
  archs and every `mmte_*` symbol (nm + gate script), and zips the
  `.app` with `ditto -c -k --keepParent` (bundle-safe). The app is
  **unsigned/ad-hoc**: Developer ID signing + notarization still
  need the owner's certificate, so Gatekeeper warns on first open
  (right-click → Open). That limit is stated, not hidden.
- Local builds get the same staging: `scripts/build-ffi.sh desktop`
  now stages to `app/native/linux/` and `app/native/windows/` too
  (macOS already did), so a local `flutter build linux/windows
  --release` bundles the Rust engine instead of the fallback.

`scripts/check-ffi-symbols.py` gate-checks all of it on plain
Linux: the three desktop jobs, asset names (each named in its
build job, the asset gate and the SHA256SUMS command), staging
paths, fat-dylib steps, publish `needs`, gate → checksums →
upload order, and no `continue-on-error` anywhere in
`release.yml`. Negative-tested (removing a desktop job fails).

## macOS CI first green — mask removed (CI run #348)

The `macos` CI job added in v3.0 carried job-level
`continue-on-error` until its first green, the same rule iOS had
until CI run #316. **First green was CI run #348**: committed
Podfile, explicit pod install, staged cdylib, debug build and the
bundled-dylib nm check all passed on a real macOS runner. v3.1
removes the mask — a macOS failure now fails the workflow — and
the gate forbids any job-level `continue-on-error` in `ci.yml`
from here on (negative-tested). CI still builds macOS debug
(arm64, `ONLY_ACTIVE_ARCH`); the universal Release build lives in
the release job above. iOS is unchanged: simulator-verified only.

## Version sweep + app About (1.28.0)

Every surface now agrees: engine 3.1.0, `app/pubspec.yaml`
1.28.0+30, About app/build/engine labels, Docs row "30 chapters",
a new About **Downloads** row naming the desktop bundles, README
Download section (7 assets + SHA256SUMS) and chapter list, docs
index (chapter 30 EN+MY), app README, SUPPORT, issue/Q&A
templates, labels list, and the community pack refreshed to
v3.1.0/30 chapters with a rewritten seed announcement (files
only — nothing posted or created). Historical
chapters/changelog entries keep their own versions. Covered by
`app/test/v31_about_docs_test.dart` at phone and desktop widths
in light and dark mode, including the honest absent-engine label.

## Not in v3.1

Windows/macOS desktop bundles are built by the release workflow
on their runners — they are proven when the v3.1 tag's release
run is green, not before; the Linux bundle is also built and
checked locally. No committed `Podfile.lock` yet on either Apple
platform (commit from the CI artifacts, chapter 29); Developer ID
signing/notarization, iOS device/signing/TestFlight/App Store —
still owner-gated and not claimed; Android APK still
debug-signed until the owner keystore; no crates.io publish
(owner decision/token); labels and Discussions not created or
posted from the repo (owner web-UI steps); no Intel x86_64 iOS
simulator slice; no MP3/OGG decoding (audio stays WAV/FLAC).
