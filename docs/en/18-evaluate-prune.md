# Evaluate, prune, ensemble library routing (v1.9)

Engine 1.9.0, app 1.16.0. Two new CLI commands close the loop
after training: `evaluate` scores a tabular model properly on a
CSV (not just one accuracy number) and can compare that CSV
against a reference CSV for data drift, and `prune` zeroes the
smallest weights of an MLP or ensemble with an optional
fine-tune recovery pass. The app also routes library-saved
ensembles correctly and can explain them.

## Library ensembles in the app: kind, Bot routing, Explain

An ensemble trained in the app and saved to the model library
now keeps its proper kind (`ensemble`) instead of being treated
like a single model. Opening it from the library routes to the
Bot page in ensemble mode — the GGUF bundle itself is handed
over and members are averaged, exactly like **Pick GGUF
ensemble model** in v1.8; a single member is still never
substituted for the bundle. **Explain features** also works on
ensembles in the app now (v1.8 app explain covered the single
trained model; the CLI already explained bundles): the same
permutation-importance measurement from chapter 17, averaged
over the members, with ranked share bars. Without the Rust
engine build the app still says so in Myanmar + English and
never invents importance numbers in Dart.

## Evaluate — `evaluate`

```sh
mm-ai-train evaluate --model model.gguf --data heldout.csv
mm-ai-train evaluate --model ensemble.gguf --data heldout.csv --json
mm-ai-train evaluate --model model.json --data data.csv \
  --label label --reference train.csv
```

`evaluate` runs the model over every row of the CSV and
reports a full metric set instead of a single score. `--label`
defaults to the model's own label column. Use rows the model
did **not** train on — on training data every metric below is
optimistic, and an overfit model can look perfect.

For **classification** the report includes:

- **Accuracy** — fraction of rows predicted correctly.
- **Per-class precision / recall / F1** — precision is "of the
  rows predicted as this class, how many really were", recall
  is "of the rows that really were this class, how many were
  found", F1 is their harmonic mean. A class can have high
  accuracy overall and still never be predicted; this table is
  where that shows up.
- **Confusion matrix** — rows are the true class, columns the
  predicted class, so off-diagonal cells name exactly which
  classes get mixed up.
- **Log loss** — penalises confident wrong probabilities much
  harder than accuracy does; lower is better. Two models with
  the same accuracy can differ a lot here, and the lower log
  loss is usually the safer one to ship.
- **ROC AUC** — ranking quality across all thresholds: 0.5 is
  chance, 1.0 is perfect separation. Reported for binary
  models directly, and one-vs-rest per class for multiclass.

For **regression** the report includes **MAE** (mean absolute
error, in the target's own units), **RMSE** (root mean squared
error — punishes large misses more), and **R²** (fraction of
the target's variance explained; 1.0 is perfect, 0 means "no
better than predicting the mean", negative means worse).

`--json` prints the same report machine-readably, for scripts
and CI gates (for example: fail the build if accuracy or AUC
drops below a floor on a fixed held-out CSV).

### Data drift vs a reference CSV

```sh
mm-ai-train evaluate --model model.gguf --data new.csv \
  --reference train.csv
```

With `--reference`, the report adds a per-feature drift
comparison between the reference CSV (typically the training
data, or last month's production data) and `--data` (the new
data): each feature's **mean and standard-deviation shift**,
plus a **PSI** (population stability index) heuristic score
per feature. PSI near 0 means the feature's distribution
barely moved; larger values mean it moved a lot. Treat PSI
here as a smoke alarm, not a verdict: it is a heuristic over
binned distributions, sensitive to row count and binning, and
a drifted feature only matters if the model actually relies
on it (chapter 17's `explain` answers that) and the metrics
above actually got worse. Drift in the label column is not
the same question as drift in the features — check the
metrics first, then use drift to explain *why* they moved.

## Prune — `prune`

```sh
mm-ai-train prune --model model.gguf --out model-pruned.gguf \
  --sparsity 0.5
mm-ai-train prune --model ensemble.gguf --out ensemble-pruned.gguf \
  --sparsity 0.5 --data train.csv --label label --epochs 20
mm-ai-train prune --model model.gguf --out model-pruned.gguf \
  --sparsity 0.3 --json
```

`prune` is magnitude pruning: the smallest-magnitude weights
are set to exactly zero until the requested `--sparsity`
fraction of prunable weights is zero (0.5 = half of them).
Both single tabular MLPs and ensemble bundles prune (each
member is pruned). The report states the sparsity actually
achieved — the share of weights that are zero after pruning —
so you can check the request was met rather than trusting the
flag. `--json` prints the report machine-readably.
`--scope global` (default) ranks weights across layers within
each member; `--scope per-layer` prunes every layer to the same
sparsity. `--out` must be the same format family as `--model`
(GGUF→GGUF, bin→bin, JSON→JSON), and `--sparsity` is capped
at 0.95.

Pruning without recovery usually costs accuracy. Pass
`--data` (with `--label` if needed) and `--epochs` to
fine-tune after pruning: training continues on that CSV with
the pruned weights held at zero by a mask, so the surviving
weights can compensate. Compare before/after with `evaluate`
on held-out rows — prune, fine-tune, evaluate, and only keep
the pruned model if the metrics you care about survived.
Higher sparsity is not automatically better; past some point
the model is mostly holes and no fine-tune recovers it.

> **Honest size note — pruning alone does not shrink the
> file.** The pruned model is still stored dense: a zero
> weight takes the same bytes as any other weight, so the
> GGUF/JSON size barely moves. Real size savings come from
> combining pruning with quantization — pass `--quantize
> q8_0` / `q4_0` to `prune` itself (GGUF in and out), or export
> later (chapter 5; ensembles re-quantize as a whole bundle,
> chapter 17) — or from a
> sparse format, which this engine does not emit. What
> pruning does buy today is a sparser model that often
> fine-tunes back to near-original accuracy and quantizes
> more forgivingly; do not ship it expecting a smaller file
> on its own.

Caveats:

- Magnitude is a proxy, not importance. A small weight on a
  large-scale feature can matter more than a large weight on
  a tiny-scale one; `evaluate` after pruning is the check,
  not the sparsity number.
- Fine-tune on training rows, evaluate on held-out rows.
  Fine-tuning and judging on the same CSV flatters the
  pruned model exactly like training accuracy does.
- Keep the unpruned model. `prune` writes to `--out` and
  never edits `--model` in place, so the original stays
  available to compare against or fall back to.
