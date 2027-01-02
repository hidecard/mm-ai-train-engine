# Library duplicate, version sweep (v3.3)

Engine 3.3.0, app 1.30.0. No model format or CLI behaviour
changed.

## App: duplicate a saved model (1.30.0)

The Model library card menu gains **Duplicate** (next to Use in
Bot / Rename / Delete). It copies the model file — and its
companion JSON for MLP GGUF entries — under a fresh id, named
"<name> copy", then "<name> copy 2", and so on. The copy is
fully independent: renaming or deleting either entry never
touches the other, and both can be used in Bot. Identical bytes
are expected, so the save-time dedup check is bypassed on
purpose for duplicates only.

Unit + widget tests: `app/test/v33_library_duplicate_test.dart`
(copy independence, companion copy, copy numbering, menu entry
at phone/desktop widths, light/dark).

## Still owner-gated

Phone test of the current APK, Android signing keystore,
Telegram live test, crates.io publish, iOS physical
device/signing, macOS signing/notarization, and committing the
CI-generated Podfile.locks.
