# Calibration, distillation, active learning (v2.0)

Engine 2.0.0, app 1.17.0. Three additions for trusting and
shrinking tabular classification models: `evaluate` now reports
probability quality (Brier, PR AUC, calibration), `distill`
compresses an ensemble into one MLP, and `active` picks the
unlabeled rows worth labeling next.

## Evaluate: Brier, PR AUC, calibration

```sh
mm-ai-train evaluate --model model.gguf --data heldout.csv
mm-ai-train evaluate --model ensemble.gguf --data heldout.csv --calibration-bins 10 --json
```

On top of the v1.9 metrics, classification reports now include:

- **Brier score** — mean squared probability error. Multiclass:
  mean over rows of `Σ_c (p_c − y_c)²`, range 0..=2. Binary also
  reports the single-probability form, range 0..=1. Lower is
  better; it punishes confident wrong answers like log loss but
  stays bounded.
- **PR AUC (average precision)** — precision-recall ranking
  quality, binary directly and one-vs-rest per class for
  multiclass. Chance level is the class **prevalence**, not 0.5,
  so it is the more honest ranking metric when classes are
  imbalanced. Computed as the step-function average precision
  with tied scores entering together, not trapezoidal area.
- **Calibration bins + ECE** — rows are grouped into equal-width
  bins of predicted probability (`--calibration-bins`, 2..=50,
  default 10); each bin shows mean predicted probability vs the
  observed frequency. ECE (expected calibration error) is the
  count-weighted mean gap: 0 means "when the model says 80%, it
  is right 80% of the time". The headline is top-label
  calibration (predicted-class probability vs correctness);
  per-class one-vs-rest calibration is in the JSON.

Honest limits: ECE depends on bin count and is noisy on small
eval sets — under ~100 rows treat it as descriptive only, and
the report says so. Empty bins print `n/a` (JSON `null`), never
NaN. A class absent from the eval data has PR AUC `n/a` and is
excluded from the macro average, with the defined-class count
reported.

## Distill — `distill`

```sh
mm-ai-train train --data train.csv --label label --ensemble 5 --out ensemble.gguf
mm-ai-train distill --teacher ensemble.gguf --data rows.csv --out student.gguf
mm-ai-train predict --model student.gguf --input "1.2,3.4"
```

`distill` trains a single student MLP on the teacher's soft
probabilities (temperature `--temperature`, default 2; `--alpha`,
default 0.7, is the weight on the soft term vs hard labels).
The teacher can be an ensemble GGUF bundle or a single tabular
model. The transfer CSV needs the teacher's feature columns;
labels are optional — without them the hard term is dropped and
the report states `alpha_effective = 1` instead of silently
changing the loss. The student is saved by `--out` extension
(`.gguf` single `mmte-mlp`, `.json`, else binary) and works
everywhere a normal model does: predict, bot, serve, export.

The report shows teacher vs student accuracy (when labels are
present), agreement, mean KL, and parameter counts. Expect the
student to be close to the teacher, usually slightly worse —
distillation trades a little accuracy for one small, fast model.
Classification only; a regression teacher is a clear error.

## Active learning — `active` and `predict --uncertainty`

```sh
mm-ai-train active --model ensemble.gguf --data pool.csv --top-k 50 --out to-label.csv
mm-ai-train predict --model model.gguf --data rows.csv --uncertainty
```

`active` ranks a pool of (mostly) unlabeled rows by model
uncertainty and selects the top-k to label next — the rows the
model is least sure about usually teach it the most per label.
Strategies: `entropy` (default), `margin` (top1−top2 gap),
`least-confidence`, and `disagreement` (ensemble member vote
entropy; needs an ensemble with ≥2 members). `--out` writes the
selected rows with **all original columns preserved** in ranked
order, ready to label and merge back into training data.
`predict --uncertainty` prints entropy / margin /
least-confidence per row alongside normal predictions.

Uncertainty scores are heuristics, not calibrated error
probabilities — a row can be uncertain because it is genuinely
ambiguous or mislabeled, not only because it is informative.
Check calibration with `evaluate` before trusting the ranking
blindly. Classification only.
