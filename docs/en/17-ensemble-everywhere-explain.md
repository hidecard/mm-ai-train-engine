# Ensembles everywhere, text augmentation, explain (v1.8)

Engine 1.8.0, app 1.15.0. The ensemble bundle from v1.7
(`train --ensemble`, one `mmte-ensemble` GGUF) now runs in every
surface the single MLP runs in, `train-text` can augment its
training documents, and a new `explain` command measures which
features a tabular model actually relies on.

## Ensembles in bot / serve / telegram / app

```sh
mm-ai-train train --data examples/sample.csv --label label \
  --ensemble 5 --out ensemble.gguf
mm-ai-train bot --model ensemble.gguf
mm-ai-train serve --model ensemble.gguf --port 8080
mm-ai-train telegram --model ensemble.gguf
```

All of them average the members exactly like `predict` does:
mean softmax probabilities for classification, mean outputs for
regression. The terminal bot asks for each feature by name (or
accepts all values comma-separated); `serve` answers
`POST /api/predict` with `{"features": [...]}` and its
`/api/info` reports `kind: "ensemble"` with the member count,
features and classes/outputs; the Telegram bot uses the same
feature-values flow as a single MLP and notes the member count
in its reply. `inspect` and `predict` already understood the
bundle in v1.7.

In the Flutter app, the Bot page has **Pick GGUF ensemble
model**: pick the bundle, type the feature values
comma-separated in feature order, and tap **Predict** — the
reply shows the averaged prediction with per-class probability
bars (classification) or the averaged outputs (regression),
labelled with how many members were averaged. Training an
ensemble on the Train page and tapping **Use in Bot** now hands
the GGUF bundle itself to that mode. It deliberately never
substitutes one member's model JSON: a single member's answer
is not the ensemble's answer. Ensemble prediction runs only in
the Rust engine (`mmte_predict_ensemble_json`, with
`mmte_predict_ensemble_base64_json` as the base64 twin);
without that engine build the app says so in Myanmar + English
and the MLP bot keeps working — there is no Dart fallback that
fakes the average.

## Exporting an ensemble: GGUF quantization and ONNX

```sh
mm-ai-train export --model ensemble.gguf --out ensemble-q8.gguf \
  --quantize q8_0
mm-ai-train export --model ensemble.gguf --out ensemble-q4.gguf \
  --quantize q4_0
mm-ai-train export --model ensemble.gguf --out first-member.onnx
```

Exporting to `.gguf` re-quantizes the **whole bundle**:
`--quantize q8_0` / `q4_0` shrink every eligible member tensor
(tensors need at least 32 elements, a multiple of 32; small
tensors stay F32 and the export log says how many tensors were
quantized — if none were eligible the bundle stays F32 and the
log warns instead of pretending). Quantization is lossy: check
the quantized bundle's predictions on your own data before
shipping it, exactly as for a single model. Exporting an
ensemble to `.json` / `.bin` is refused — the bundle is GGUF
only, there is no single-model JSON that means the same thing.

> **Warning — ONNX export is first member only.** This engine
> does not emit an averaged-ensemble ONNX graph. Exporting an
> ensemble bundle to `.onnx` writes **member 0 only** and omits
> every other member. The export log prints a warning naming
> how many members were omitted, and the same warning is
> embedded in the file's `mmte.ensemble_warning` metadata
> (with `mmte.ensemble_members` /
> `mmte.ensemble_exported_member` /
> `mmte.ensemble_omitted_members`), so it survives away from
> the log. That ONNX file's predictions are one member's, not
> the ensemble average — do not ship it as "the ensemble
> model". For real ensemble prediction use the GGUF bundle
> (CLI `predict` / `bot` / `serve` / `telegram`, or the app).
> A single-member ensemble omits nothing, and the warning says
> so.

## Text augmentation — `train-text --augment`

```sh
mm-ai-train train-text --data qa.jsonl --out qa.gguf --augment
mm-ai-train train-text --data qa.jsonl --out qa.gguf \
  --aug-copies 2 --aug-dropout 0.05 --aug-swap 0.02
```

Each training document gets extra copies (default 1, max 16;
`--aug-copies` implies `--augment`) with seeded word dropout
(default 5% of words deleted; a copy never loses its last word)
and adjacent word swaps (default 2%). Same `--seed` ⇒ same
augmented documents. Words are whitespace-delimited tokens and
are only ever dropped or moved whole, never split, so Myanmar
combining marks and emoji survive exactly as written. The flip
side: text without spaces between words (much Myanmar prose)
augments at phrase granularity, not word granularity.

Two protections are on by default and are the point:

- **Q&A: question only.** Only the question is augmented; the
  answer is copied verbatim. The prompt is masked out of the
  training loss, so a noised question teaches robustness to how
  users phrase things while the supervised target — the facts —
  stays exact. Augmenting answers would corrupt the very text
  the model is trained to produce (dropped negations, swapped
  names), so the CLI does not offer it.
- **Numeric tokens are protected.** Any token containing a
  digit (ASCII or Myanmar ၀–၉) is never dropped, duplicated or
  moved, so dates, amounts and counts survive augmentation
  unchanged.

Caps: at most 16 copies per document, and documents over the
per-document character cap (100,000 chars by default in the
Rust API) pass through unaugmented instead of failing the run.
`--augment` cannot combine with `--resume` (exact resume needs
the same data), and augmentation applies to the training data
only, never to validation.

Honest limits: these are surface perturbations, not
paraphrases. They regularise small datasets against memorising
exact phrasing; they do not create new facts or new sentence
structures, and at high rates they mostly teach the model that
word order and function words do not matter. Keep the defaults
unless you have measured a reason to change them.

Rust API: `text_augment::{TextAugmentConfig, QaAugmentTarget,
augment_text, augment_qa, augment_documents}`.

## Explain — permutation feature importance

```sh
mm-ai-train explain --model model.gguf --data heldout.csv
mm-ai-train explain --model ensemble.gguf --data heldout.csv --json
mm-ai-train explain --model model.json --data data.csv \
  --label label --repeats 30 --seed 42
```

`explain` scores the model on the CSV as-is (the baseline),
then shuffles one feature column at a time across rows —
breaking its relationship with the label while keeping its
distribution — and scores again. The drop is the feature's
importance: accuracy lost for classification, RMSE gained for
regression, so positive always means "the model got worse
without this feature". Each feature is shuffled `--repeats`
times (1–100, default 10, seeded) and the report shows the
mean drop ± std plus a **share**: its positive importance as a
fraction of the total positive importance (shares sum to 1
when any feature matters, all 0 when none does). Features are
ranked most important first. `--label` defaults to the model's
own label column. Both single tabular MLPs and ensemble
bundles explain; `--json` prints the machine-readable form.

In the app, after training a CSV model (or a tune winner), the
**Explain features** button runs the same measurement on the
current CSV text through the Rust engine
(`mmte_explain_json`, background isolate) and shows ranked
share bars with importance ± std. Without that engine build
the app says so in Myanmar + English and never invents
importance numbers in Dart. App explain covers the
single trained model; to explain an ensemble bundle, use the
CLI `explain` above.

Caveats — read these before acting on a ranking:

- Importance measures **reliance of this model on this
  dataset**, not causality. A feature can rank first because
  it leaks the label, not because it causes it.
- **Correlated features mask each other**: shuffling one
  leaves its twin intact, so both can look unimportant while
  together they carry the prediction. Drop or group correlated
  columns and re-run before concluding a feature is useless.
- Prefer **held-out rows** the model did not train on. On
  training data an overfit model can look reliant on noise it
  memorised. The app button explains on the training CSV you
  pasted, so treat its ranking as a first look, not proof.
- A constant column always scores exactly 0, and a small
  negative importance is shuffle noise, not a "harmful
  feature". Watch the ± std: if it overlaps the next feature's
  importance, their order is not settled — raise `--repeats`.
- Work is capped (rows × (1 + features × repeats), times the
  member count for ensembles); over the cap the error says to
  reduce repeats or rows instead of running unbounded.

Rust API: `explain::{ExplainConfig, permutation_importance_model_file,
permutation_importance_ensemble, permutation_importance_mlp}`.
