# Forecasting: time-series MLP

[Docs index](../README.md) · [မြန်မာ](../my/12-forecast.md)

`train-forecast` trains a small model that predicts the next values
of a numeric time series — daily sales, temperature, prices, sensor
readings — from a window of recent values. It is a windowed MLP
trained from scratch on the same autodiff tape as everything else,
fully offline.

## Data format: CSV

The series is a CSV file with **one numeric column**:

```csv
value
12.5
13.1
12.8
14.0
```

Each row is one time step, in time order (oldest first). If your CSV
has several columns (for example a date plus measurements), pick the
series with `--column <name>`:

```csv
date,sales,visitors
2026-01-01,120,340
2026-01-02,135,361
```

```sh
mm-ai-train train-forecast --data sales.csv --column sales --window 14 --horizon 7 --epochs 80 --out sales.gguf
```

Only that one column is used — forecasting here is **univariate**
(one series at a time); other columns are ignored, not used as extra
inputs.

## Window and horizon

- `--window <n>` — how many past values the model looks at.
- `--horizon <n>` — how many future values it predicts at once.

With `--window 14 --horizon 7` on daily data, the model reads the
last 14 days and predicts the next 7 days in one go. Training slides
this window across your whole series, so you need comfortably more
rows than `window + horizon` — hundreds of rows work far better than
dozens. Choose the window to cover at least one full cycle of any
pattern (for weekly seasonality in daily data, a window of 14 or
more).

## Train and predict

```sh
mm-ai-train train-forecast --data sales.csv --column sales --window 14 --horizon 7 --epochs 80 --out sales.gguf
mm-ai-train predict-forecast --model sales.gguf --input "120,135,128,140,152,149,160,158,165,170,168,175,180,178"
```

`predict-forecast` takes the most recent `window` values
(comma-separated, oldest first) and prints the `horizon` predicted
next values. `--out` picks the format by extension (`.json`,
`.gguf`, or binary), and `inspect` / `export` work for forecast
models too.

## Reading the scores: MAE, RMSE and the naive baseline

Training reports error on held-out data (the most recent part of the
series, which the model did not train on):

- **MAE** (mean absolute error) — average size of the miss, in the
  same units as your data. MAE 5 on daily sales means predictions
  are typically off by about 5 sales.
- **RMSE** (root mean squared error) — like MAE, but large misses
  count extra. RMSE much larger than MAE means a few predictions are
  badly wrong even if most are close.
- **Naive baseline** — the error of the dumbest possible forecast:
  "tomorrow = the last seen value" (persistence), repeated across
  the horizon. This is the bar your model must beat.

If the model's MAE/RMSE are **below** the naive baseline, it has
learned real pattern beyond "things stay the same". If they are
about equal or worse, the series may be mostly noise at this window,
or you need more data, a different window, or more epochs — and the
honest answer is that the naive forecast is as good as it gets.

## Honest limits

- **Univariate only** — one numeric column; no dates, holidays,
  weather or other external factors are used as inputs.
- The model is a **windowed MLP**: it sees a fixed-length window,
  not the whole history, and has no explicit notion of trend or
  seasonality beyond what fits in the window.
- Point forecasts by default; since v2.1 `--interval 80|90|95`
  adds split-conformal prediction ranges — see
  [20-forecast-intervals-exog-evaluate.md](20-forecast-intervals-exog-evaluate.md).
- Sudden regime changes (a price change, a new shop, a broken
  sensor) break forecasts; retrain on recent data after such
  changes.
- Short series give unreliable scores: with only a few dozen rows,
  treat the output as a demonstration, not a planning number.
