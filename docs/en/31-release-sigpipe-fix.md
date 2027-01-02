# Release listing SIGPIPE fix, version sweep (v3.1.1)

Engine 3.1.1, app 1.28.1. No model format, CLI behaviour, asset
name, or release job changed. This patch fixes one way the v3.1
desktop bundle jobs (chapter 30) could fail a release whose
archives were actually fine: the bundle listing preview piped
into `head`.

## The bug: listing | head under pipefail

After packaging, the two desktop jobs previewed their archive
contents in the log:

```bash
# desktop-linux (v3.1)
tar -tzf mm-ai-train-app-linux-x64.tar.gz | head -20
# desktop-windows (v3.1)
python -m zipfile -l mm-ai-train-app-windows-x64.zip | head -20
```

Both steps run under `set -euo pipefail`. That combination is
a trap once the listing outgrows the pipe buffer (a Flutter
desktop bundle has far more than 20 files): `head` prints its
20 lines and exits, the producer keeps writing into a pipe
with no reader, and dies — `tar` with SIGPIPE (exit 141),
`zipfile` with `BrokenPipeError` (exit 1). `pipefail` then
makes the whole pipeline, and so the step and the release
job, fail — even though the archive was created correctly and
nothing is wrong with the bundle. Small listings fit in the
pipe buffer and pass, which is why this kind of bug hides
until a bundle grows.

Reproduced locally before fixing, with a 5,000-entry archive
under `set -euo pipefail`: the old tar form exits 141, the old
zipfile form exits 1 with `BrokenPipeError`; the new form
below exits 0 for both.

## The fix: redirect to a temp file, then head

```bash
# desktop-linux (v3.1.1)
tar -tzf mm-ai-train-app-linux-x64.tar.gz > /tmp/linux-bundle-listing.txt
head -20 /tmp/linux-bundle-listing.txt
# desktop-windows (v3.1.1)
python -m zipfile -l mm-ai-train-app-windows-x64.zip > /tmp/windows-bundle-listing.txt
head -20 /tmp/windows-bundle-listing.txt
```

The listing is written in full to a temp file (which also
proves the archive is readable end to end — a truncated or
corrupt archive still fails here, as it should), and `head`
reads the file. Same 20-line preview in the log, no pipe for
the producer to break on. This is the same rule the iOS CI job
already followed for `nm` output (capture to a file, never
`nm | grep -q`, chapter 23).

`scripts/check-ffi-symbols.py` gate-checks it on plain Linux:
the listing|head form (`tar -t... | head` or
`zipfile -l ... | head`) is forbidden anywhere in
`release.yml`, and both redirect forms above are required, so
the pipe cannot come back in a later edit (negative-tested:
reintroducing `| head` fails the gate).

## What did not change

The release is still exactly the 7 assets + `SHA256SUMS` from
v3.1: the three desktop app bundles (Linux tar.gz, Windows
zip, macOS universal zip with the fat Rust dylib), the three
CLI archives, and the Android APK, gated on the exact set
before checksumming (chapter 30). The macOS bundle step never
had the bug — it lists nothing, it `ls`-es the zip. Signing
limits are unchanged: macOS unsigned/ad-hoc (Gatekeeper
warns), Android debug-signed until the owner keystore, iOS
simulator-verified only.

## Version sweep + app About (1.28.1)

Every surface now agrees: engine 3.1.1, `app/pubspec.yaml`
1.28.1+31, About app/build/engine labels, Docs row
"31 chapters", README version line and chapter list, docs
index (chapter 31 EN+MY), app README, SUPPORT, issue/Q&A
templates, labels list, and the community pack refreshed to
v3.1.1/31 chapters (files only — nothing posted or created).
Historical chapters/changelog entries keep their own
versions. Covered by `app/test/v311_about_docs_test.dart` at
phone and desktop widths in light and dark mode, including
the honest absent-engine label.

## Not in v3.1.1

The desktop bundles are proven when a tag's release run is
green on the runners, not before; this fix removes a known
false-failure mode from that run, it does not by itself prove
the bundles. No committed `Podfile.lock` yet on either Apple
platform (chapter 29); Developer ID signing/notarization,
iOS device/signing/TestFlight/App Store, and the Android
release keystore stay owner-gated and are not claimed; no
crates.io publish (owner decision/token); labels and
Discussions are not created or posted from the repo (owner
web-UI steps).
