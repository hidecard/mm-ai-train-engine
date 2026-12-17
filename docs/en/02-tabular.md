# Tabular models: CSV / JSONL / SQLite

[Docs index](../README.md) · [မြန်မာ](../my/02-tabular.md)

The `train` command builds an MLP (multi-layer perceptron) from rows of
numbers: classification (softmax + cross-entropy) or regression
(linear output + MSE), trained with AdamW. Feature standardization
(mean/std) is computed from your data, stored inside the model file,
and applied automatically at predict time — you always feed raw values.

## CSV

A header row is required. Pick the label/target column by name; every
other column becomes a feature unless you list `--features`. Quoted
fields and CRLF (Windows) line endings are supported, string class
labels work, and bad rows fail with the line and column in the error.

```sh
# Classification with your own class names
mm-ai-train train --data data.csv --label label \
  --classes "cat,dog,bird" --epochs 100 --hidden 16,8 --out model.bin

# Regression with a named output
mm-ai-train train --data houses.csv --target price --output-name price \
  --epochs 80 --hidden 16 --out price-model.json

# Only some columns as features; multi-output regression
mm-ai-train train --data data.csv --features "size,rooms,age" \
  --target "price,rent" --output-name "price,rent" --out model.bin
```

`--task classification|regression` is optional: giving `--target`
implies regression, otherwise classification. `--classes` also sets
the output dimension and is validated against the labels in the data —
a mismatch is a clear error, not a silent wrong model.

## JSONL (numeric records)

One JSON object per line:

```json
{"features": [1.2, 3.4], "label": 2}
{"features": [100, 3], "target": [293.5]}
```

```sh
mm-ai-train train --data examples/sample.jsonl --epochs 60 --out model.bin
```

Text records (`{"text": ...}` / `{"question": ..., "answer": ...}`) do
not belong here — `train` rejects them and points you to
[`train-text`](03-text-gpt.md).

## SQLite (direct reader)

Train straight from a `.db` file. The reader is our own std-only parser
(b-tree pages, records, overflow pages) — no SQLite library involved.
Feature columns must be numeric (integer/real, or numeric text); the
label column may be text or numeric; NULL/blob feature values are
clear errors.

```sh
mm-ai-train tables --data data.db
# data.db: 2 table(s)
#   samples (120 rows): x1, x2, label
#   prices (60 rows): size, rooms, price

mm-ai-train train --data data.db --table samples --label label --out model.bin
mm-ai-train train --data data.db --table prices --target price --out price.bin
```

`--table` is optional when the database has exactly one table. Limits:
the main database file only (WAL sidecar files are not read — close or
checkpoint the database first), UTF-8 only, WITHOUT ROWID tables are
unsupported. For MySQL/Postgres/etc., `SELECT` the columns you need,
export CSV/JSONL, and train with the loaders above.

## Training options

| Flag | Default | Meaning |
|---|---|---|
| `--epochs` | 100 | training epochs |
| `--hidden` | `32` | hidden layer sizes, e.g. `16,8` |
| `--activation` | `relu` | `relu` \| `tanh` \| `sigmoid` |
| `--lr` | 0.01 | learning rate |
| `--batch` | 32 | batch size |
| `--seed` | 42 | random seed (same seed ⇒ same run) |
| `--schedule` | `constant` | `constant` \| `cosine` \| `warmup-cosine` \| `step` |
| `--warmup` | 0 | LR warmup optimizer steps (`> 0` implies warmup-cosine) |
| `--min-lr-ratio` | 0.1 | LR floor as a fraction of `--lr` |
| `--step-size` / `--gamma` | total/3, 0.5 | step-decay interval and factor |
| `--clip` | 0 (off) | gradient clipping max norm |
| `--patience` | 0 (off) | early stopping patience in epochs |
| `--min-delta` | 0 | early stopping minimum improvement |
| `--val-split` | 0, or 0.2 with `--patience` | held-out validation fraction |
| `--resume` | — | continue from a checkpoint (see below) |

Early stopping watches held-out validation loss and restores the
best-epoch weights, so the saved model is the best one seen, not the
last one.

```sh
mm-ai-train train --data examples/sample.csv --label label --epochs 100 \
  --schedule warmup-cosine --warmup 20 --clip 1.0 --patience 8 --out model.bin
```

### Resume

Every `.bin`/`.json` checkpoint written by `train` carries resume state
(weights + AdamW state + schedule position + RNG):

```sh
mm-ai-train train --data examples/sample.csv --label label --epochs 50 \
  --resume model.bin --out model.bin
```

`--epochs` counts *additional* epochs. Resume is MLP-only and exact
only with the same data, batch size and standardization. GGUF files
cannot carry resume state, and the CLI says so instead of guessing.

## Predict, inspect, bot

```sh
mm-ai-train inspect --model model.bin
mm-ai-train predict --model model.bin --input "-2,-2"
mm-ai-train predict --model model.bin --data new-rows.csv
mm-ai-train predict --model model.bin --input "-2,-2" \
  --format json --predict-out preds.json
mm-ai-train bot --model model.bin
```

- `--input` is one row of feature values, comma-separated, in the
  model's feature order (see `inspect`).
- `--data` predicts a whole CSV with the model's feature columns; a
  label column may be present and is ignored.
- `--format text|json|csv` and `--predict-out <file>` save predictions
  to a file you choose (the extension picks the format unless
  `--format` is given).
- `bot` asks for each feature by name, one by one — or type all values
  comma-separated at the first prompt. `quit`/`exit` leaves.

Models load from `.bin`, `.json` or `.gguf` interchangeably in
`predict` / `inspect` / `bot`. To convert between formats, or export
ONNX, see [Model formats](05-model-formats.md).
