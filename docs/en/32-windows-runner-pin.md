# Windows desktop runner pin, version sweep (v3.1.2)

Engine 3.1.2, app 1.28.2. No model format, CLI behaviour, asset
name, or release job changed. This patch fixes the Windows
desktop bundle job from v3.1 (chapter 30): it floated on the
`windows-latest` runner image, and that image moved under it.

## The bug: windows-latest floated to a new Visual Studio

The `desktop-windows` job in `release.yml` ran on
`windows-latest`. A `-latest` label is not a version — GitHub
repoints it at newer images over time, and the image it now
resolves to carries a Visual Studio that the pinned Flutter
3.35.7 Windows/CMake build cannot use (the VS16 failure on the
v3.1.1 release run). The job therefore died in the Flutter
Windows build step, before packaging: no
`mm-ai-train-app-windows-x64.zip`, and the publish job's exact
7-asset gate (chapter 30) correctly refused to ship a release
missing its Windows bundle. The bundle code, the staged Rust
DLL, and the packaging steps were never reached — nothing was
wrong with them; the ground moved.

This is the same failure shape the Apple jobs already guard
against: a floating runner under a pinned toolchain makes a
red release build unreproducible, which is why the macOS jobs
pin `macos-26` instead of `macos-latest` (v3.0, chapter 29).

## The fix: pin windows-2022 for desktop-windows only

```yaml
  desktop-windows:
    name: Build (mm-ai-train-app-windows-x64)
    # v3.1.2: pinned windows-2022 (known-good VS for the
    # pinned Flutter 3.35.7 build); windows-latest floated
    # to a Visual Studio it cannot use (VS16 failure).
    runs-on: windows-2022
```

`windows-2022` is the known-good image for this toolchain: its
Visual Studio is the one the pinned Flutter 3.35.7 build
expects, so `flutter build windows --release` configures and
builds as it did before the float. The pin is deliberately
scoped to this one job. The Rust CLI matrix entry in the same
workflow and the `ci.yml` matrix stay on `windows-latest` —
they compile Rust only, involve no Visual Studio/CMake, and
were not failing; pinning them too would only freeze them for
no reason. When the Flutter pin moves to a version that
supports the newer Visual Studio, this job can move with it —
deliberately, in its own change, not by a label silently
repointing.

`scripts/check-ffi-symbols.py` gate-checks it on plain Linux,
scoped to the `desktop-windows` job block (up to
`desktop-macos`): `runs-on: windows-2022` is required there and
`windows-latest` is forbidden there, so the job cannot float
again in a later edit, while the CLI matrix entry keeps its
`windows-latest` (negative-tested: putting `windows-latest`
back in the job fails the gate; the matrix entry alone does
not).

## What did not change

The release is still exactly the 7 assets + `SHA256SUMS` from
v3.1: the three desktop app bundles (Linux tar.gz, Windows
zip, macOS universal zip with the fat Rust dylib), the three
CLI archives, and the Android APK, gated on the exact set
before checksumming (chapter 30), with the v3.1.1 archive
listing fix (chapter 31) untouched. Signing limits are
unchanged: macOS unsigned/ad-hoc (Gatekeeper warns), Android
debug-signed until the owner keystore, iOS simulator-verified
only.

## Version sweep + app About (1.28.2)

Every surface now agrees: engine 3.1.2, `app/pubspec.yaml`
1.28.2+32, About app/build/engine labels, Docs row
"32 chapters", README version line and chapter list, docs
index (chapter 32 EN+MY), app README, SUPPORT, issue/Q&A
templates, labels list, and the community pack refreshed to
v3.1.2/32 chapters (files only — nothing posted or created).
Historical chapters/changelog entries keep their own
versions. Covered by `app/test/v312_about_docs_test.dart` at
phone and desktop widths in light and dark mode, including
the honest absent-engine label.

## Not in v3.1.2

The Windows bundle is proven when a tag's release run is green
on the runners, not before; this pin restores the known-good
image, it does not by itself prove the bundle. No committed
`Podfile.lock` yet on either Apple platform (chapter 29);
Developer ID signing/notarization, iOS
device/signing/TestFlight/App Store, and the Android release
keystore stay owner-gated and are not claimed; no crates.io
publish (owner decision/token); labels and Discussions are
not created or posted from the repo (owner web-UI steps).
