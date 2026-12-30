# Tune search, multivariate forecast, image augmentation (v1.6)

Engine 1.6.0, app 1.13.0.

## Hyperparameter search: `tune`

`mm-ai-train tune` searches learning rate × hidden width × epoch count
for a tabular MLP, instead of guessing one `--lr/--hidden/--epochs`
combination:

```sh
mm-ai-train tune --data examples/sample.csv --label label --out tuned.bin
mm-ai-train tune --data examples/sample.csv --label label \
  --search random --trials 12 --log-uniform-lr --lr-range 0.0001,0.1
mm-ai-train tune --data houses.csv --label price --task regression
```

Each trial trains on part of the rows and is scored on held-out
validation rows (`--val-fraction`, default 0.2): accuracy for
classification, RMSE for regression. The full trial table is printed,
then the winning parameters are retrained on **all** rows and saved
exactly like `train` saves (standardization stats in the file,
`.bin`/`.json`/`.gguf` by `--out` extension), so `predict`/`bot`/
`export` work unchanged.

Grid search runs the cartesian product of `--lrs` × `--hidden` ×
`--epochs` (defaults 0.001,0.01,0.05 × 16,32 × 50 = 6 trials).
Random search draws `--trials` combinations, optionally sampling the
learning rate log-uniformly (`--log-uniform-lr`, `--lr-range lo,hi`).
Everything is deterministic for a given `--seed`.

Honest limits: **single hidden layer only** — tune searches width, not
depth, activation (`--activation` is fixed for the search), batch size
or schedules. CSV only (use `train` for JSONL/SQLite). At most 200
trials per search.

App: CSV Train mode has a tune toggle (grid/random, trials, seed)
backed by the Rust `mmte_tune_json` FFI — classification only, CSV
capped at 256 KB, at most 100 trials, with an on-device work budget.
The result shows the best parameters and every trial, and the best
model can go to the Bot page / library or be saved as GGUF.

## Multivariate forecast

`train-forecast` can read several columns; the model sees the last
`--window` steps of **every** column and predicts the next
`--horizon` values of the **target column only**:

```sh
mm-ai-train train-forecast --data sales.csv \
  --columns sales,temp,rain --target sales --out sales-multi.gguf
mm-ai-train predict-forecast --model sales-multi.gguf --data sales.csv
```

Works for both `--model mlp` and `--model gru`. Each column is
normalized by its own mean/std (train-split stats only, no validation
leakage); the naive baseline is still repeat-last-target. Column
names, target index and per-column stats are stored in the
`mmte-forecast` GGUF, so `predict-forecast --data` finds the columns
by name (`--columns` overrides the names to look up). A multivariate
model refuses `--input` (one flat list cannot supply several columns)
and a univariate model refuses `--columns` — never a silent
one-column prediction.

Honest limits: the other columns are inputs, **not forecast** — the
horizon covers the target column only, and future values of the
input columns are not needed or predicted. Since v2.1 a model
trained with `--future-exog` (MLP + GRU since v2.2) instead *requires* known
future input values at predict time, and `--interval 80|90|95`
adds split-conformal prediction ranges — see
[20-forecast-intervals-exog-evaluate.md](20-forecast-intervals-exog-evaluate.md).
At most 64 columns. Old univariate forecast GGUFs load and predict
exactly as before.

App: Forecast mode takes a target column plus optional extra columns
(paste one row per time step, or a CSV with a header row); the Bot
page asks for multi-column rows for multivariate models. FFI:
`mmte_train_forecast_json` accepts `rows`+`columns`+`target` and
echoes them, `mmte_predict_forecast_json` accepts `rows`, and
`mmte_model_info_json` reports `columns`/`target` for multivariate
models. Legacy univariate requests/replies are unchanged.

Browser demo: the WASM page gained a forecast section
(`mmte_wasm_forecast`): paste one numeric column, get held-out
validation MAE vs the naive baseline plus the next values. Caps:
256 KB input, window ≤ 512, horizon ≤ 128, epochs ≤ 1000, plus a
work budget — all enforced with errors, never silent truncation.

## Image augmentation

`train-image --augment` expands the **training split only** with
transformed copies of each training image (horizontal flip, integer
shift, brightness/contrast, small rotation, random crop — sampled per
copy, deterministic for `--seed`):

```sh
mm-ai-train train-image --data data/shapes --augment --out shapes.bin
mm-ai-train train-image --data data/shapes --aug-copies 5 --out shapes.bin
```

`--aug-copies N` (1..=16, default 3) implies `--augment`; the
training set grows to `train × (1 + N)` and the expansion is printed.
Augmentation runs **after** the validation split, so validation
accuracy is still measured on real, unseen images — augmented copies
never leak into validation.

Honest limit: flipping changes meaning for **chiral** classes —
digits, letters, left vs right, arrows. Do not use `--augment` there;
a flipped `2` is not a `2`, and the model will learn the wrong thing
confidently. Augmentation also cannot invent variation your dataset
does not contain (new backgrounds, poses, lighting directions); it
only makes the CNN less sensitive to small shifts and brightness
changes.
