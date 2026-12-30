# GRU future exogenous, held-out app Evaluate, sampling controls, UI polish (v2.2)

Engine 2.2.0, app 1.19.0. Four additions: GRU forecast models can
use known future exogenous inputs (no longer MLP only), the app can
evaluate on a **held-out** CSV with a data-drift view, text
generation gains **top-p** and **repetition penalty** controls, and
the app Train/Bot pages get a UI/UX polish pass.

## GRU + `--future-exog`

```sh
mm-ai-train train-forecast --data sales.csv --model gru \
  --columns sales,temp --target sales --future-exog \
  --out sales-gru-exog.gguf
mm-ai-train predict-forecast --model sales-gru-exog.gguf \
  --data sales.csv --future-data future.csv --interval 90
```

`future.csv` is the same format as chapter 20 (exogenous columns
only, header + exactly `horizon` rows). How the GRU consumes it:
the sequence is the `window` past steps (all columns), followed by
`horizon` future steps. Each future step carries the known
exogenous values in their column slots; the target slot holds the
target's training mean (0 after normalization) because the future
target is exactly what is being forecast — it is a placeholder,
never the true future target, so nothing leaks. A linear head from
the final hidden state produces all horizon steps, and interval
calibration (chapter 20) works as before.

Honest limits: future values must still be genuinely known/planned;
wrong future inputs give a wrong forecast and intervals do not
account for input error. The GRU unroll/memory caps now count
`window + horizon` steps, so a very long window + horizon with a
wide hidden state may need a narrower `--hidden`.

Library: `ForecastModel::train_gru_multi_future_exog`,
`train_multi_with_kind_future_exog` (both kinds), and GGUF
round-trip with `mmte.forecast_future_exog = true` + kind `gru`.

## App Evaluate on held-out data + drift

The Train page now has a **Model evaluation** section with two
clearly labelled choices:

- **Training data** — the v2.1 in-sample check. Optimistic; a
  sanity check only.
- **Held-out CSV** — pick a labelled CSV the model did **not**
  train on (same feature + label columns). This is the honest
  quality estimate. Single models and ensembles both work.

When the training CSV is loaded, it is sent as the drift reference:
the result adds a **Data drift** view per feature — PSI (population
stability index) sorted largest first, and mean shift in
reference-standard-deviation units. PSI bands shown in the app
(< 0.1 small, 0.1–0.25 moderate, > 0.25 large) are a common
**heuristic**, not a statistical guarantee; small files make PSI
noisy. Large drift means the held-out data no longer looks like the
training data, so metrics may not carry over to real use.

FFI: `mmte_evaluate_json` accepts an optional `reference_csv`
string (same 256 KB cap as `csv`); the reply's `drift` field is
then populated instead of `null`.

## Sampling controls — top-p + repetition penalty

`generate` and `chat` gain two flags (top-k already existed):

```sh
mm-ai-train generate --model qa.gguf --prompt "The engine" \
  --temperature 0.7 --top-k 40 --top-p 0.9 --repetition-penalty 1.2
mm-ai-train chat --model qa.gguf --top-p 0.9 --repetition-penalty 1.2
```

- `--top-p <f>` (nucleus sampling, default `1.0` = off): keep the
  smallest set of most-likely tokens whose cumulative probability
  reaches `f`, then sample inside it. Lower = safer/more repetitive,
  higher = more varied. Must be in `(0, 1]`.
- `--repetition-penalty <f>` (default `1.0` = off): tokens already
  in the prompt or generated so far are pushed down (CTRL style:
  positive logit ÷ penalty, negative logit × penalty). `1.1–1.3`
  usually breaks loops; too high makes text avoid needed words.
  Must be finite and `> 0`. It also applies with
  `--temperature 0` (greedy), which is where loops happen most.

Order: repetition penalty → temperature → top-k → top-p → sample.
With both new controls off, output is identical to v2.1 for the
same seed. Invalid values are clear errors, never silently clamped
(CLI, FFI, and `serve` alike; `serve` chat JSON accepts optional
`top_p` / `repetition_penalty`).

In the app Bot page (text Q&A mode), **Reply controls** exposes
temperature, top-k, top-p, and repetition penalty sliders with a
reset button. Defaults match the old fixed behaviour (0.7 / 40 /
off / off). On an older Rust engine without the new FFI symbol the
app says so and answers with engine defaults — it never pretends
the controls were applied.

Library: `SamplingConfig`, `Gpt::generate_with_sampling`,
`Llama::generate_with_sampling` (cached + uncached agree);
FFI `mmte_chat_with_sampling_json`.

## App UI/UX polish

Train and Bot pages: consistent icon section headers so features are
findable, decluttered cards, 48dp touch targets, content capped at
a readable width on desktop, responsive wrapping at phone widths,
composer kept visible in Bot, and light/dark themes built from
colour-scheme roles (no hard-coded surfaces). No feature was
removed; evaluation moved into its own always-visible section.

## Not in v2.2

No MP3/OGG audio decoding was added — audio stays WAV/FLAC
(chapters 11/14). A half-working decoder would be worse than an
honest "not supported".
