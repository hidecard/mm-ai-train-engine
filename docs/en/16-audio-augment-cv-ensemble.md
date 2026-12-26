# Audio augmentation, cross-validation, ensembles (v1.7)

Engine 1.7.0, app 1.14.0. Three ways to make small-data models more
honest and more robust: augment audio training clips, measure score
stability with k-fold cross-validation, and average several models
into one ensemble bundle.

## Audio augmentation — `train-audio --augment`

```sh
mm-ai-train train-audio --data sounds --out sounds.gguf --augment --aug-copies 2
```

Each **training** clip gets `--aug-copies` extra copies (default 2,
max 10) transformed by a deterministic random combination of:

- white Gaussian noise at a target SNR (default 20 dB),
- gain change (−6…+6 dB),
- time stretch 0.9–1.1× (own WSOLA-lite overlap-add; pitch kept),
- pitch shift −2…+2 semitones (resample + stretch back, duration kept),
- time shift up to ±100 ms (silence fill, tail cropped).

Validation clips are **never** augmented and augmented copies never
enter validation, so the reported validation accuracy stays clean.
Same `--seed` ⇒ same augmented clips.

Honest limits: noise is white/stationary only (no room colour or
background babble); WSOLA-lite can smear transients and warble on low
periodic tones; pitch shifting moves formants and can alias when
shifting up. Augmentation helps when test audio differs slightly
(volume, speed, pitch, background hiss) — it cannot invent new
speakers, words, or recording conditions. MP3/OGG input is still not
supported (convert to WAV/FLAC first); an MP3/Opus decoder is a large
codec and is deliberately not faked.

Rust API: `audio_augment::{AudioAugmentConfig, augment_samples,
add_noise_snr, apply_gain_db, time_stretch, pitch_shift, time_shift}`.

## Cross-validation — `cv`

```sh
mm-ai-train cv --data examples/sample.csv --label label --folds 5
mm-ai-train cv --data prices.csv --label price --task regression --folds 5
```

The data is split into k folds (2–20, default 5). Each fold trains a
fresh single-hidden-layer MLP on the other folds and is scored on its
held-out fold; every row is validated exactly once. Classification
folds are **stratified** (each class spread evenly, fold sizes differ
by at most 1). Output is per-fold accuracy (or RMSE/MAE for
regression, in raw target units for a single target) plus
mean ± population std.

Notes and limits:

- `cv` measures score stability; it does not save a model. Use the
  mean ± std to compare settings (hidden width, epochs, lr), then
  `train` the winner on all rows.
- Feature standardization uses all rows (like `train`), so scores are
  very slightly optimistic — comparisons are fair, guarantees are not.
- A class needs at least as many rows as folds; the error says the
  maximum usable fold count.
- Work budget: folds × epochs × rows ≤ 20M sample-epochs.

The app Train page (CSV mode) has the same thing behind a
**Cross-validation (CV)** toggle (folds 3/5/10) via FFI
`mmte_cv_json`. Without the Rust engine the app says so in Myanmar +
English and never fakes metrics in Dart.

Rust API: `cv::{CvConfig, cross_validate, fold_assignments}`.

## Ensembles — `train --ensemble N`

```sh
mm-ai-train train --data examples/sample.csv --label label \
  --ensemble 5 --out ensemble.gguf
mm-ai-train predict --model ensemble.gguf --input "1.2,3.4"
mm-ai-train inspect --model ensemble.gguf
```

Trains N member MLPs (1–16, single hidden layer) with different seeds
and, by default, **bootstrap** resampling (bagging; stratified per
class so no member loses a class). `--no-bootstrap` keeps only
seed/init diversity. All members live in **one GGUF bundle**
(`general.architecture = "mmte-ensemble"`, per-member tensors
`member{i}.…`), so `--out` must end in `.gguf`.

Prediction averages the members: mean softmax probabilities for
classification, mean outputs for regression. `predict` (text/json/csv)
and `inspect` understand the bundle directly.

Limits:

- Members are single-hidden-layer MLPs on tabular data (no text/image/
  audio/forecast ensembles yet).
- `--ensemble` does not combine with `--resume`, `--patience`,
  `--val-split`, `--schedule`, `--clip`, or `--warmup` (rejected with
  a clear error, never silently ignored).
- The printed train accuracy/RMSE is on the training rows; use `cv`
  for an honest held-out estimate.
- Export/ONNX/bot/serve do not read ensemble bundles yet.

The app Train page (CSV mode) has an **Ensemble** toggle (members
3/5/7) via FFI `mmte_train_ensemble_json`. The reply carries the GGUF
bundle and a held-out `val_metric` (a 20% holdout ensemble when there
are ≥10 rows; the shipped ensemble is retrained on all rows). It
deliberately sends **no `model_json`** — one member's JSON would make
Bot predictions silently differ from the bundle — so in-app Bot use
says so honestly, while Save GGUF / library work and CLI `predict`
runs the bundle itself.

Rust API: `ensemble::{EnsembleConfig, EnsembleTemplate,
train_ensemble, save_ensemble_gguf, load_ensemble_gguf,
is_ensemble_gguf}`.
