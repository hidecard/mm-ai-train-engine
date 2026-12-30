# Forecast intervals, future exogenous inputs, app Evaluate (v2.1)

Engine 2.1.0, app 1.18.0. Three additions: forecast models can
now print a prediction **range** next to each point forecast,
multivariate forecast models can consume known **future** values
of their input columns, and the app's Train page can **evaluate**
a trained model without dropping to the CLI.

## Prediction intervals — `predict-forecast --interval`

```sh
mm-ai-train train-forecast --data sales.csv --column sales --out sales.gguf
mm-ai-train predict-forecast --model sales.gguf --data sales.csv \
  --column sales --interval 90
```

`--interval` takes exactly `80`, `90` or `95` (percent). Each
horizon step then prints the point forecast plus a lower/upper
range: at 90, the range is built to contain the true value about
90% of the time, *if the future behaves like the calibration
period*.

How it works (split-conformal style): at train time the model is
also run over the held-out last-20% validation windows, and the
absolute residual at each horizon step is collected. The range
half-width for a step is the matching quantile of those
residuals — one width per horizon step, so later steps usually
get wider ranges, which is honest: further out is less certain.
The calibration quantiles are stored inside the model file, so
prediction needs no extra data.

Honest limits:

- **Coverage is approximate, not guaranteed.** Textbook conformal
  guarantees assume exchangeable (independent, identically
  distributed) calibration points. Forecast validation windows
  overlap each other and time series are dependent over time, so
  that assumption does not hold exactly. Treat "90%" as "about
  90% on data like the validation period", not a promise.
- A regime change (price change, new shop, broken sensor) after
  training breaks the range just like it breaks the point
  forecast. Retrain on recent data.
- Short series calibrate on few windows, so the widths are
  themselves noisy. More history gives steadier ranges.
- **Old models need a retrain.** Forecast models trained before
  v2.1 store no calibration quantiles; asking them for
  `--interval` is a clear error telling you to retrain, never a
  silently invented range.
- Only 80/90/95 exist. Any other level (say `--interval 99`) is
  a clear error, not a rounded guess.

## Future exogenous inputs — `--future-exog` / `--future-data`

A plain multivariate model (chapter 15) sees the past of every
column and forecasts the target only. Sometimes you already know
future values of an input column: tomorrow's weather forecast,
next week's planned price, a holiday calendar. `--future-exog`
trains the model to use those future input values during the
horizon:

```sh
mm-ai-train train-forecast --data sales.csv \
  --columns sales,temp --target sales --future-exog \
  --out sales-exog.gguf
mm-ai-train predict-forecast --model sales-exog.gguf \
  --data sales.csv --future-data future.csv --interval 90
```

`future.csv` holds the exogenous columns only (every
`--columns` entry except the target), one row per horizon step,
in time order:

```csv
temp
31.5
32.0
30.8
```

The header must name the exogenous columns, and the file must
have **exactly `horizon` data rows** — too few or too many is a
clear error, never padded or truncated silently. A model
trained with `--future-exog` requires `--future-data` at predict
time; a model trained without it refuses `--future-data`. The
two modes never mix silently.

Honest limits:

- **MLP only in v2.1.** `--future-exog` with `--model gru` was a
  clear error in v2.1; GRU support arrived in v2.2 (chapter 21).
- Future values must be **known or planned** inputs — a weather
  forecast, a price you set, a calendar. If you would have to
  forecast the input column itself first, this feature does not
  remove that problem; it moves it.
- **Wrong future inputs give a wrong forecast.** The model
  trusts `future.csv` completely. A bad weather forecast in
  means a bad sales forecast out, and the prediction interval
  does not account for input error — it was calibrated on true
  future inputs.
- The target column is still the only thing forecast; exogenous
  columns are consumed, never predicted.

## App Evaluate — Train page button

After training a tabular model in the app, the Train page now
has an **Evaluate** button next to **Explain features** (Explain
already existed; Evaluate is new in app 1.18.0). It runs the
engine's full tabular metric set through the FFI
`mmte_evaluate_json` and shows:

- classification: accuracy, per-class precision / recall / F1,
  confusion matrix, log loss, ROC AUC, PR AUC, Brier score,
  calibration ECE;
- regression: MAE / RMSE / R².

Honest limit, stated in the app itself: Evaluate scores the
**loaded training data** — the same rows the model trained on.
That is **in-sample** evaluation, so every number is optimistic
and an overfit model can look perfect. Use it as a sanity check
("did training learn anything, which classes get confused"),
not as a quality estimate. For an honest number, keep some rows
out of training and run the CLI on them:

```sh
mm-ai-train evaluate --model model.gguf --data heldout.csv
```

See chapter 18 for the metric definitions and chapter 19 for
Brier / PR AUC / calibration.
