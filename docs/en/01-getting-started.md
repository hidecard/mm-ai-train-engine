# Getting started

[Docs index](../README.md) · [မြန်မာ](../my/01-getting-started.md)

Mm AI Train Engine trains small AI models on your own data, on your own
machine: tabular MLP models from CSV/JSONL/SQLite, a tiny GPT from text
or Q&A pairs, and a small CNN from image folders. Everything — tensor
core, autodiff, tokenizers, file parsers, checkpoint formats — is
implemented from scratch in pure Rust using only `std`. There is no
framework, no API key, and no network use for training or prediction.

## Download

Release builds are published on GitHub Releases:

- `mm-ai-train-windows-x64.zip` — CLI for Windows
- `mm-ai-train-macos-arm64.tar.gz` — CLI for macOS (Apple silicon)
- `mm-ai-train-linux-x64.tar.gz` — CLI for Linux
- `mm-ai-train-android.apk` — Flutter app for Android
- `SHA256SUMS` — checksums for all of the above

Unpack the archive and run the `mm-ai-train` binary inside
(`mm-ai-train.exe` on Windows). The Android APK is debug-signed (see
[honest limits](../../README.md#honest-limits)), so Android will ask you
to allow installation from your browser/file manager.

## Build from source

You need a Rust toolchain (1.70 or newer). Same commands on Windows,
macOS and Linux:

```sh
git clone https://github.com/hidecard/mm-ai-train-engine
cd mm-ai-train-engine
cargo build --release
# binary: target/release/mm-ai-train   (mm-ai-train.exe on Windows)
cargo test   # unit + gradient checks + end-to-end CLI tests
```

The Flutter app lives in `app/`; see the [Flutter app guide](07-flutter-app.md).

## First model in one minute

The repo ships sample data in `examples/`, so this works immediately:

```sh
mm-ai-train train --data examples/sample.csv --label label \
  --classes "alpha,beta,gamma" --epochs 60 --hidden 16,8 \
  --out my-model.bin

mm-ai-train inspect --model my-model.bin
mm-ai-train predict --model my-model.bin --input "-2,-2"
# input [-2,-2] -> prediction: alpha (probabilities: alpha=0.9999, ...)

mm-ai-train bot --model my-model.bin   # interactive terminal bot
```

You choose the output and the save target: `--classes` names the
classes, `--output-name` names regression outputs, and `--out` accepts
any path — `.json` writes human-readable JSON, `.gguf` writes a GGUF v3
container, anything else writes the compact binary format. Parent
folders are created for you.

Two more demos need no data of your own:

```sh
mm-ai-train demo         # XOR problem, end to end
mm-ai-train demo-image   # synthetic shapes (circle/square/triangle) CNN
```

## Check your install: `doctor` and `bench`

```sh
mm-ai-train doctor       # version, feature list, 5 real self-checks
mm-ai-train bench --quick  # measured train/predict/generate/export rates
mm-ai-train bench          # --full: more repeats, stabler numbers
```

`doctor` runs real checks (MLP training, GPT generation, GGUF
round-trip, Myanmar tokenizer, CNN forward) and prints PASS/FAIL with
timings; it exits non-zero if any check fails. `bench` measures this
machine with tiny models on synthetic data — use a release build, debug
builds are much slower.

## Shell completions and config file

```sh
mm-ai-train completions bash > ~/.local/share/bash-completion/completions/mm-ai-train
mm-ai-train completions zsh  > ~/.zfunc/_mm-ai-train
mm-ai-train completions fish > ~/.config/fish/completions/mm-ai-train.fish
```

Training commands (`train`, `train-text`, `train-image`, `demo-image`)
accept `--config file` (or the `MM_AI_TRAIN_CONFIG` environment
variable) with `key = value` defaults — keys are flag names without
`--`, sections like `[train]` override global keys, and command-line
flags always win. See `mm-ai-train train --help` for a sample file.

## Where to go next

- Numbers in a table → [Tabular models](02-tabular.md)
- Questions and answers, or raw text → [Text models](03-text-gpt.md)
- Photos in folders → [Image models](04-image-cnn.md)
- Share or shrink a model file → [Model formats](05-model-formats.md)
- Put a model in front of people → [Bots](06-bots.md)
- Train on your phone → [Flutter app](07-flutter-app.md)

Every command documents itself: `mm-ai-train --help` lists commands and
`mm-ai-train <command> --help` shows exact options with defaults, in
English and Myanmar.
