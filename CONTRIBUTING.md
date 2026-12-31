# Contributing to Mm AI Train Engine

Thank you for helping. Contributions are welcome in **English or
Myanmar (မြန်မာ)** — issues, discussions, and pull requests alike.

## Where things go

| You want to… | Go to |
|---|---|
| Ask how to use something | GitHub **Discussions → Q&A** |
| Suggest an idea / feature | Discussions → Ideas, or the feature-request issue template |
| Report a bug | Issues → **Bug report** template |
| Fix a docs page / translation | Issues → **Docs / translation** template, or a PR directly |
| Report a security problem | [SECURITY.md](SECURITY.md) — never a public issue |
| Show a model you trained | Discussions → **Show and tell** |

Please search existing issues and discussions before opening a new
one. For a large change (new model type, new file format, CLI/FFI
breaking change), open an issue first so we can agree on the shape
before you write a lot of code. Small fixes can go straight to a
pull request.

## Non-negotiables (project rules)

These are deliberate design decisions, not oversights. A PR that
breaks one will be asked to change, however good the code is:

1. **Rust core is std-only, zero external crates.** Everything —
   tensor core, autodiff, tokenizers, file parsers, checkpoint
   formats — is implemented in this repo. Do not add a dependency
   to `Cargo.toml`.
2. **Offline, no API key, no account.** Training and prediction
   never need the network. (The optional Telegram bot command is
   the one network exception, and it is opt-in.)
3. **Honest limits.** No fake or partial support dressed up as
   working. If something is approximate, in-sample, tiny, or
   unverified on a platform, say so in the UI, the docs, and the
   changelog — the way existing chapters do.
4. **Errors are values.** Library code returns `Result`; it does
   not panic on user input. `unsafe` stays confined to the FFI
   boundary (`src/ffi.rs`, `src/wasm.rs`) with a safety comment.
5. **Deterministic by seed.** Training paths take an explicit seed
   and reproduce for the same seed and data.
6. **Docs in English + Myanmar.** A user-visible change updates
   both language chapters (see below), not just one.

## Setup and checks

Rust 1.70+ (edition 2021). Same commands CI runs:

```sh
cargo test
cargo build --release        # target/release/mm-ai-train
```

Flutter app (Flutter 3.35.7, the version CI pins):

```sh
cd app
flutter pub get
flutter analyze
flutter test
```

WASM browser demo: see [web/README.md](web/README.md) for the
`wasm32-unknown-unknown` build and how to serve `web/` locally.

Match the style of the surrounding code; do not reformat files
your change does not otherwise touch.

## Tests expected

- Bug fix → a regression test that fails before, passes after.
- New math (layer, loss, optimizer, metric) → a gradient check or
  a known-answer test, like the existing `tests/gradcheck.rs`.
- New/changed file format → a round-trip test, and old files must
  still load or fail with a clear error.
- CLI change → an end-to-end test in `tests/` driving the binary.
- App UI change → a widget test, and check the layout at phone
  and desktop widths, light and dark.

## Docs and changelog

- User-visible behaviour: update the matching chapter in
  `docs/en/` **and** `docs/my/`, plus `docs/README.md` if a
  chapter is added, and the README if the overview changed.
- Add a `CHANGELOG.md` entry under the unreleased/next version.
- Version numbers (engine vs app, bumped separately) are set by
  the maintainer at release time — please do not bump them in a
  PR unless asked.

## Pull requests

Use the PR template checklist. Keep one topic per PR where you
can. Breaking CLI, file-format, or FFI changes must be called out
explicitly in the PR description.

By contributing, you agree your contribution is licensed under
the project's [MIT license](LICENSE) (inbound = outbound). There
is no CLA and no DCO sign-off requirement.

This is a volunteer project: there is no promised response time.
Clear reports with a small reproduction get answered fastest.
