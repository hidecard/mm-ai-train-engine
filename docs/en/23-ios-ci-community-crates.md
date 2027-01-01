# iOS CI hardening, community launch prep, crates.io readiness (v2.4)

Engine 2.4.0, app 1.21.0. No model format or CLI behaviour changed.
This release fixes the iOS FFI CI job's known failure modes, prepares
the community launch (good-first-issues + Discussions), re-verifies
crates.io readiness without publishing, and adds a Docs row to the
app About page.

## iOS FFI CI job: what was wrong, what changed

The v2.3 `ios` CI job failed on its first macOS run (it is
`continue-on-error` until first green, so the workflow stayed green
while the job did not). A static audit of the wiring found several
independent failure modes; v2.4 fixes all of them blind (no Mac was
available), so the next run is a real test instead of a guess:

1. **Debug-dylib symbol check (most likely cause).** Runner Debug
   had `SWIFT_VERSION` + `SWIFT_OPTIMIZATION_LEVEL = -Onone` and no
   `ENABLE_DEBUG_DYLIB`, so Xcode 16+ defaults it to YES: app code —
   including the `-force_load`ed Rust archive — lands in
   `Runner.app/Runner.debug.dylib` and `Runner.app/Runner` is a
   launcher stub. CI ran `nm` on the stub and reported missing
   `mmte_*` symbols after a good build. Fix both ways:
   `ENABLE_DEBUG_DYLIB = NO` in Runner Debug, and the CI check now
   scans both `Runner` and `Runner.debug.dylib`, captures `nm`
   output to a file (no `nm | grep -q` SIGPIPE race under
   `pipefail`), and verifies **all 24** exports via
   `scripts/check-ffi-symbols.py --nm-file`.
2. **CocoaPods was uncommitted and floating.** There was no
   `app/ios/Podfile`; the Flutter tool regenerated one in CI and
   `pod install` resolved whatever pod versions were newest that
   day. Worse, `file_picker`'s default media feature pulled the
   DKImagePickerController/DKPhotoGallery/SDWebImage pod chain,
   although this app only does document picking (`FileType.custom`
   + save). Now the Podfile is committed (platform iOS 13.0,
   `Pod::PICKER_MEDIA = false`, `Pod::PICKER_AUDIO = false` —
   constants verified against the file_picker 10.3.10 podspec —
   post-install 13.0 floor for pods), the Pods xcconfig includes
   are committed (optional-include, so a checkout without pods
   still parses), and `enable-swift-package-manager: false` in
   `pubspec.yaml` pins CocoaPods so a missing Podfile can never be
   misread as an SPM-migrated project. `Podfile.lock` still cannot
   be created without a Mac — commit it after the first green run.
3. **The stub could not link.** When no Rust library is staged, the
   stage phase generated a stub defining only `mmte_ios_stub`, but
   the 24 literal `-Wl,-exported_symbol,_mmte_*` flags require each
   named symbol to exist — so the advertised graceful pure-Dart
   fallback hard-failed at link. The stub now defines all 24
   exports, with `mmte_version()` returning `""`; Dart treats an
   empty version as "no engine" and falls back cleanly (the other
   stub symbols are looked up but never called). The stage script
   moved out of the pbxproj into committed
   `app/ios/stage-rust-engine.sh` with a declared input and output,
   so Xcode ordering vs the link step is explicit.
4. **Runner drift.** `macos-latest` floats under a pinned Flutter
   3.35.7. The job now pins `macos-26`, has a 60-minute timeout,
   prints toolchain versions first, runs the symbol-parity gate
   before building, verifies the staged libraries (all 24 symbols,
   not 5), builds with a verbose log, and uploads that log as an
   artifact on failure.
5. **Latent traps fixed in passing:** `SUPPORTED_PLATFORMS` is now
   `"iphoneos iphonesimulator"` in all project configs (release
   simulator builds previously failed destination lookup);
   `scripts/build-ios-ffi.sh` builds with `--locked`, derives its
   required-symbol list from `src/ffi.rs`, and prints
   `--print native-static-libs` in `verify` so the system link
   deps (`Security` + `CoreFoundation` + `-liconv`) stay honest.
6. **The Linux gate got teeth.** `scripts/check-ffi-symbols.py`
   (runs in the Ubuntu `wasm` job, no Mac needed) now also checks:
   exported-symbol flags in all three configs, `-force_load`
   count, stage script + stub symbol set = Rust exports,
   `ENABLE_DEBUG_DYLIB = NO`, `SUPPORTED_PLATFORMS`, Podfile
   contents, xcconfig includes, the pubspec CocoaPods pin, and CI
   shape (pinned runner, debug-dylib scan, no `nm | grep -q`).

**Honest status: still unverified on Apple hardware.** Every fix
above is static-audit + Linux-simulated (stage script both
branches with a fake `xcrun`, stub compiled with host `cc` and
`nm`-checked for 24 symbols, gate mutation-tested). The job stays
`continue-on-error` until its first green; remove that flag in the
same change that records the green run here. A simulator green is
still not a device/App Store verification.

**Update (v2.9): done.** The first green was CI run #316 (arm64
simulator build + nm symbol check on a macOS runner); v2.9 removes
the job-level `continue-on-error`, so the iOS job now gates CI.
Simulator-verified only — device/signing/App Store still
unverified. See chapter 28.

## Community launch prep

`docs/community/good-first-issues.md` is the ready-to-post pack:
8 good-first-issue drafts (docs/translation ×3, tests ×3,
example data, web focus-visible), the owner checklist in order
(push first → enable Discussions → 5 categories with exact slugs
`announcements`/`general`/`q-a`/`ideas`/`show-and-tell` → 6 labels
including exact `good first issue`/`help wanted` → private
vulnerability reporting → post + pin welcome → seed posts → create
issues → logged-out smoke test), the final welcome post (EN +
Myanmar summary, also in `docs/community/discussions-welcome.md`),
and seed posts (v2.4.0 announcement, show-and-tell prompt, ideas
prompt, optional Q&A example). Nothing is posted automatically —
enabling Discussions, creating categories/labels, and pinning are
GitHub web-UI owner steps that no repo file can do. Chapter counts
in `SUPPORT.md` and the Q&A discussion template now say 23.

## crates.io readiness (re-verified, not published)

Metadata was already in place (chapter 14); v2.4 re-verified it
end to end and fixed the one real defect:

- `cargo package --list`: 169 files, **zero `app/**` leakage**
  (the ~61 MB Flutter app is excluded; `web/` stays in).
- `cargo publish --dry-run`: **passes** — packaged 169 files,
  3.5 MiB (883.2 KiB compressed, well under the 10 MiB limit),
  and the packaged crate compiles standalone. Nothing was
  uploaded; dry-run aborts before upload by design.
- Two binaries ship (`mm-ai-train` CLI + `mm-ai-train-engine`
  demo), so `default-run = "mm-ai-train"` is now set — bare
  `cargo run` means the CLI. The demo banner no longer says
  "v0.2"; it prints the crate version.
- Name `mm-ai-train-engine`: no crates.io/docs.rs presence found,
  so it appears unclaimed, but that is only confirmed by the
  first real publish, which claims the name permanently.
- Still owner-only: crates.io account + verified email + token,
  the publish decision, and pushing v2.4.0 to GitHub first so the
  README's relative links resolve on crates.io. Until then
  `documentation = "https://docs.rs/mm-ai-train-engine"` is
  aspirational — do not link it as live.

## App: About Docs row (1.21.0)

Settings → About gains a **Docs · လမ်းညွှန်** row (EN+MY guide,
23 chapters, where questions/bugs go) under the engine-version
row, which stays honest about an absent Rust engine. Covered by
`app/test/v24_about_docs_test.dart` at phone (360×640) and desktop
(1280×800) widths in light and dark mode. Version strings synced
everywhere: pubspec `1.21.0+23`, About, app README, issue/discussion
template placeholders.

## Not in v2.4

No iOS green run, device test, signing, or App Store setup yet
(next CI run decides); no `Podfile.lock` (needs a Mac); no
crates.io publish (owner decision/token); Discussions not enabled
from the repo (owner web-UI steps, drafts ready); no MP3/OGG
decoding (audio stays WAV/FLAC).
