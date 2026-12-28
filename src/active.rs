//! Active learning: uncertainty scoring and query selection for
//! classification predictions ("active").
//!
//! Given a trained classifier and a pool of **unlabeled** rows, this
//! module ranks the pool from most to least uncertain so a human can
//! label the most informative rows first (uncertainty sampling, the
//! classic pool-based active-learning query). Four strategies:
//!
//! - **entropy** — Shannon entropy `H = -sum(p_i * ln p_i)` (nats) of
//!   the class probabilities. Sees the whole distribution; maximum
//!   `ln(classes)` for a uniform prediction, 0 for a one-hot one.
//! - **margin** — `p(top1) - p(top2)`, the gap between the two most
//!   likely classes. Small margin = the model is torn between two
//!   classes. Ranking uses `1 - margin` so, like every strategy here,
//!   a larger score means more uncertain.
//! - **least-confidence** — `1 - p(top1)`. Only looks at the winning
//!   class; ignores how the remaining probability is split.
//! - **disagreement** (ensembles only) — vote entropy of the members'
//!   predicted classes: how split the members' hard votes are. The
//!   per-class probability variance across members is reported
//!   alongside ([`Disagreement`]) but does not affect the ranking.
//!
//! **Honest caveat:** these scores are heuristics, not calibrated
//! probabilities of error. A score of 0.9 does not mean a 90% chance
//! the prediction is wrong, scores are not comparable across models
//! or class counts (entropy's maximum grows with the class count),
//! and a confidently wrong model scores its mistakes as certain.
//! Uncertainty sampling also tends to pick outliers/noise and can
//! pick near-duplicates; it is a labeling-priority hint, not a
//! guarantee that labeling the top-k improves the model most.
//!
//! Entry points, from most to least specific (mirroring
//! [`crate::evaluate`]):
//!
//! - [`active_model_path`] — a saved model file (MLP GGUF / binary /
//!   JSON, or an ensemble GGUF bundle; dispatched by content, like
//!   the CLI predict path) on unlabeled CSV text. This is what a CLI
//!   `active --model <file> --data <csv> --top-k <k>
//!   [--strategy entropy|margin|least-confidence|disagreement]
//!   [--out <csv>]` wants: render [`ActiveReport::to_text`] (or
//!   `to_json`), write [`ActiveReport::selected_csv`] to `--out`.
//! - [`active_model_bytes`] — the same from in-memory bytes (GGUF
//!   and JSON; binary MMT1 bytes are a clear error pointing at
//!   [`active_model_path`]).
//! - [`active_model_file`] / [`active_ensemble`] — an already loaded
//!   [`ModelFile`] / [`EnsembleModel`] on CSV text; stored
//!   standardization is applied, exactly the predict path. The
//!   disagreement strategy needs an ensemble with at least 2 members.
//! - Pure scoring/ranking ([`entropy`], [`margin`],
//!   [`least_confidence`], [`uncertainty`], [`ensemble_disagreement`],
//!   [`rank_probabilities`], [`rank_ensemble_probabilities`],
//!   [`select_top_k`]) for reuse, e.g. a CLI `predict --uncertainty`
//!   flag scoring each predicted row with [`uncertainty_from_logits`]
//!   (single model) or [`uncertainty_from_member_probabilities`]
//!   (ensemble).
//!
//! CSV conventions: a header row is required. Feature columns are the
//! model's stored feature names (in model order; extra CSV columns —
//! an id column, an empty label column to fill in — are preserved in
//! the selected-rows CSV but otherwise ignored) or, when the model
//! stores none, every column except the model's label column (if
//! present) in header order. Selected rows keep **all** original
//! columns and values, in ranked (most uncertain first) order, so
//! the output can be labeled and fed back to training;
//! [`ActiveReport::selected_csv_with_scores`] additionally appends
//! rank/score/prediction columns for inspection. Ranking ties break
//! deterministically by original row index (earlier row first).
//! Classification only: a regression model is a clear error, since
//! class-probability uncertainty does not apply to it. Work and
//! memory are capped (see [`MAX_ACTIVE_ROWS`] and friends).
//!
//! ```rust
//! use mm_ai_train_engine::active::{rank_probabilities, select_top_k, Strategy};
//!
//! // Row 1 is a coin flip, row 0 is confident: row 1 ranks first.
//! let ranked = rank_probabilities(
//!     &[vec![0.99, 0.01], vec![0.5, 0.5], vec![0.8, 0.2]],
//!     Strategy::Entropy,
//! )
//! .unwrap();
//! assert_eq!(ranked[0].index, 1);
//! let query = select_top_k(&ranked, 2).unwrap();
//! assert_eq!(query.len(), 2);
//! assert_eq!(query[1].index, 2);
//! ```

use std::path::Path;

use crate::checkpoint::{load_model_any, parse_model_json, ModelFile};
use crate::ensemble::{is_ensemble_gguf, load_ensemble_gguf_bytes, EnsembleModel};
use crate::error::{Error, Result};
use crate::nn::Mlp;

/// Maximum unlabeled pool rows accepted for one active run.
pub const MAX_ACTIVE_ROWS: usize = 1_000_000;
/// Maximum feature columns accepted for one active run.
pub const MAX_ACTIVE_FEATURES: usize = 4096;
/// Maximum pool cells (`rows * features`) accepted per CSV.
pub const MAX_ACTIVE_CELLS: usize = 16 * 1024 * 1024;
/// Maximum classes accepted.
pub const MAX_ACTIVE_CLASSES: usize = 1024;
/// Maximum ensemble members accepted by the pure disagreement
/// functions (saved ensemble bundles cap far lower, at
/// [`crate::ensemble::MAX_MEMBERS`]).
pub const MAX_ACTIVE_MEMBERS: usize = 1024;
/// Maximum CSV text size accepted.
pub const MAX_ACTIVE_CSV_BYTES: usize = 256 * 1024 * 1024;
/// Maximum `top_k` selection size.
pub const MAX_ACTIVE_TOP_K: usize = 1_000_000;
/// Probability rows must sum to 1 within this tolerance (they are
/// then renormalized exactly). A row further off is almost certainly
/// logits or scores passed by mistake, and is an error rather than a
/// silently rescaled "probability".
pub const PROB_SUM_TOLERANCE: f64 = 1e-3;

/// Rows per predictor call in the model-file / ensemble wrappers,
/// bounding the flat batch handed to the tape (same as evaluate).
const PREDICT_CHUNK: usize = 4096;

/// Uncertainty-sampling strategy. Every strategy produces a score
/// where **larger means more uncertain**, so ranking is always
/// descending score (see [`Uncertainty::score`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Strategy {
    /// Shannon entropy of the class probabilities (nats).
    #[default]
    Entropy,
    /// `1 - (p(top1) - p(top2))`.
    Margin,
    /// `1 - p(top1)`.
    LeastConfidence,
    /// Vote entropy across ensemble members (ensembles with at
    /// least 2 members only).
    Disagreement,
}

impl Strategy {
    /// CLI/report name: `"entropy"`, `"margin"`, `"least-confidence"`,
    /// `"disagreement"`.
    pub fn name(self) -> &'static str {
        match self {
            Strategy::Entropy => "entropy",
            Strategy::Margin => "margin",
            Strategy::LeastConfidence => "least-confidence",
            Strategy::Disagreement => "disagreement",
        }
    }

    /// Parse a strategy name (case-insensitive; `least_confidence`
    /// and `leastconfidence` are accepted spellings). `None` for
    /// anything else, so the CLI can print its own usage error.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "entropy" => Some(Strategy::Entropy),
            "margin" => Some(Strategy::Margin),
            "least-confidence" | "least_confidence" | "leastconfidence" => {
                Some(Strategy::LeastConfidence)
            }
            "disagreement" => Some(Strategy::Disagreement),
            _ => None,
        }
    }

    /// One-line definition, for CLI help / report notes.
    pub fn description(self) -> &'static str {
        match self {
            Strategy::Entropy => "Shannon entropy of the class probabilities (nats)",
            Strategy::Margin => "1 - (top1 - top2 probability margin)",
            Strategy::LeastConfidence => "1 - top1 probability",
            Strategy::Disagreement => "vote entropy of ensemble members' predicted classes",
        }
    }
}

/// Active-learning configuration. `ActiveConfig::default()` ranks the
/// whole pool by entropy with no top-k cut; override fields as
/// needed, e.g. `ActiveConfig::default().with_strategy(..).with_top_k(50)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActiveConfig {
    pub strategy: Strategy,
    /// How many top-ranked rows to select for labeling. `None`
    /// selects the whole ranked pool. Must be in
    /// `1..=MAX_ACTIVE_TOP_K` and no larger than the pool — asking
    /// for more rows than the pool holds is an error, not a silent
    /// clamp, so a typo'd `--top-k` cannot pass unnoticed.
    pub top_k: Option<usize>,
}

impl Default for ActiveConfig {
    fn default() -> Self {
        Self {
            strategy: Strategy::Entropy,
            top_k: None,
        }
    }
}

impl ActiveConfig {
    pub fn with_strategy(mut self, strategy: Strategy) -> Self {
        self.strategy = strategy;
        self
    }

    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = Some(top_k);
        self
    }

    /// Check the config-only ranges, with an error naming the
    /// offending value and its limit. The pool-size check happens in
    /// the entry points, once the pool is known.
    pub fn validate(&self) -> Result<()> {
        if let Some(top_k) = self.top_k {
            if top_k == 0 || top_k > MAX_ACTIVE_TOP_K {
                return shape_err(format!(
                    "active: top_k must be in 1..={MAX_ACTIVE_TOP_K}, got {top_k}"
                ));
            }
        }
        Ok(())
    }
}

/// Ensemble member disagreement for one row. All values are
/// heuristics (see module docs): vote entropy measures how split the
/// members' hard predictions are, probability variance how much
/// their soft probabilities spread.
#[derive(Debug, Clone, PartialEq)]
pub struct Disagreement {
    /// Members that voted.
    pub member_count: usize,
    /// Hard votes per class (`votes[class]` members predicted it;
    /// a member's vote is its argmax, earliest class wins a tie).
    pub votes: Vec<usize>,
    /// Shannon entropy (nats) of the vote distribution
    /// `votes / member_count`. 0 when all members agree; maximum
    /// `ln(min(members, classes))` when votes split evenly. This is
    /// the [`Strategy::Disagreement`] ranking score.
    pub vote_entropy: f64,
    /// `vote_entropy / ln(classes)`, in `[0, 1]` (0 when there is a
    /// single class, which the entry points reject earlier anyway).
    pub normalized_vote_entropy: f64,
    /// Mean over classes of the population variance (divide by
    /// member count) of that class's probability across members.
    pub mean_prob_variance: f64,
    /// Largest per-class probability variance across members.
    pub max_prob_variance: f64,
}

/// Uncertainty summary of one classification prediction. Every
/// number is finite; probabilities were validated and renormalized
/// before scoring (see [`PROB_SUM_TOLERANCE`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Uncertainty {
    /// Argmax class (earliest class wins a tie).
    pub predicted_class: usize,
    /// Probability of the predicted class.
    pub top_prob: f64,
    /// Second-largest class probability (0 for a 1-class row, which
    /// the scoring functions reject).
    pub second_prob: f64,
    /// Shannon entropy in nats, `0..=ln(classes)`.
    pub entropy: f64,
    /// `entropy / ln(classes)`, in `[0, 1]`: 1 is uniform. Comparable
    /// across class counts in range only — still not a calibrated
    /// error probability.
    pub normalized_entropy: f64,
    /// `top_prob - second_prob`, in `[0, 1]`: 1 is certain, 0 is a
    /// tie for first place.
    pub margin: f64,
    /// `1 - top_prob`, in `[0, 1]`.
    pub least_confidence: f64,
    /// Member disagreement, present only when scored from ensemble
    /// member probabilities ([`uncertainty_from_member_probabilities`]
    /// or an ensemble entry point with at least 2 members).
    pub disagreement: Option<Disagreement>,
}

impl Uncertainty {
    /// Ranking score for `strategy`: larger means more uncertain
    /// (margin is flipped to `1 - margin`). [`Strategy::Disagreement`]
    /// without member disagreement is an error naming the fix.
    pub fn score(&self, strategy: Strategy) -> Result<f64> {
        Ok(match strategy {
            Strategy::Entropy => self.entropy,
            Strategy::Margin => 1.0 - self.margin,
            Strategy::LeastConfidence => self.least_confidence,
            Strategy::Disagreement => match &self.disagreement {
                Some(disagreement) => disagreement.vote_entropy,
                None => {
                    return shape_err(
                        "active: disagreement strategy needs ensemble member \
                         probabilities (an ensemble model with at least 2 \
                         members); this prediction has none",
                    )
                }
            },
        })
    }
}

/// One ranked pool row from the pure probability ranking functions.
#[derive(Debug, Clone, PartialEq)]
pub struct RankedRow {
    /// Zero-based index into the input rows.
    pub index: usize,
    /// One-based rank, most uncertain first (ties by `index`).
    pub rank: usize,
    /// Strategy score; larger means more uncertain.
    pub score: f64,
    /// Class probabilities the score came from (renormalized; for
    /// ensembles, the mean of the member probabilities).
    pub probabilities: Vec<f64>,
    pub uncertainty: Uncertainty,
}

/// One ranked unlabeled CSV row in an [`ActiveReport`].
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveRow {
    /// Zero-based data-row index in the input CSV (header excluded).
    pub index: usize,
    /// One-based rank, most uncertain first (ties by `index`).
    pub rank: usize,
    /// Strategy score; larger means more uncertain.
    pub score: f64,
    /// Predicted class id (argmax; earliest class wins a tie).
    pub predicted_class: usize,
    /// Predicted class name.
    pub predicted_class_name: String,
    /// Class probabilities (mean member probabilities for ensembles).
    pub probabilities: Vec<f64>,
    pub uncertainty: Uncertainty,
    /// The row's original CSV fields, all columns in header order,
    /// exactly as parsed (quoted fields unescaped; re-quoted on
    /// output when needed).
    pub fields: Vec<String>,
}

/// Outcome of one active-learning run: the whole pool ranked most
/// uncertain first, with the top-k selection marked. Render with
/// [`ActiveReport::to_text`] for a terminal, [`ActiveReport::to_json`]
/// for machines, and write [`ActiveReport::selected_csv`] as the
/// labeling queue.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveReport {
    /// What scored the pool, e.g. `"mlp"`, `"ensemble (3 members)"`,
    /// `"mlp (model.gguf)"`.
    pub model: String,
    pub strategy: Strategy,
    /// Unlabeled pool rows scored.
    pub pool_rows: usize,
    /// Requested selection size (`None` = whole pool selected).
    pub top_k: Option<usize>,
    /// Input CSV header, all columns in order.
    pub header: Vec<String>,
    /// Feature names in model order.
    pub feature_names: Vec<String>,
    /// Class names in model order.
    pub class_names: Vec<String>,
    /// Every pool row, ranked most uncertain first.
    pub entries: Vec<ActiveRow>,
    /// Caveats a reader should see next to the scores (the heuristic
    /// warning, the strategy definition, …).
    pub notes: Vec<String>,
}

impl ActiveReport {
    /// Rows selected for labeling: the first `top_k` ranked entries
    /// (all of them when `top_k` is `None`).
    pub fn selected_rows(&self) -> &[ActiveRow] {
        let count = self.top_k.unwrap_or(self.entries.len());
        &self.entries[..count.min(self.entries.len())]
    }

    /// Selected rows as CSV text: the original header and **all**
    /// original columns/values, in ranked order — ready to label
    /// (fill in the label column) and feed back to training.
    pub fn selected_csv(&self) -> String {
        let mut out = String::new();
        out.push_str(&csv_record(&self.header));
        for row in self.selected_rows() {
            out.push_str(&csv_record(&row.fields));
        }
        out
    }

    /// [`Self::selected_csv`] plus appended inspection columns:
    /// `active_rank`, `uncertainty_score`, `predicted_class`,
    /// `entropy`, `margin`, `least_confidence`, `vote_entropy`,
    /// `mean_prob_variance` (the last two empty without ensemble
    /// disagreement). An error if the input header already uses one
    /// of those names, rather than emitting a duplicate column.
    pub fn selected_csv_with_scores(&self) -> Result<String> {
        const EXTRA: [&str; 8] = [
            "active_rank",
            "uncertainty_score",
            "predicted_class",
            "entropy",
            "margin",
            "least_confidence",
            "vote_entropy",
            "mean_prob_variance",
        ];
        for name in EXTRA {
            if self.header.iter().any(|column| column == name) {
                return shape_err(format!(
                    "active: input CSV already has a column named {name:?}; \
                     rename it or use selected_csv without score columns"
                ));
            }
        }
        let mut header = self.header.clone();
        header.extend(EXTRA.iter().map(|name| name.to_string()));
        let mut out = csv_record(&header);
        for row in self.selected_rows() {
            let mut fields = row.fields.clone();
            let (vote_entropy, variance) = match &row.uncertainty.disagreement {
                Some(disagreement) => (
                    format!("{:.6}", disagreement.vote_entropy),
                    format!("{:.6}", disagreement.mean_prob_variance),
                ),
                None => (String::new(), String::new()),
            };
            fields.push(row.rank.to_string());
            fields.push(format!("{:.6}", row.score));
            fields.push(row.predicted_class_name.clone());
            fields.push(format!("{:.6}", row.uncertainty.entropy));
            fields.push(format!("{:.6}", row.uncertainty.margin));
            fields.push(format!("{:.6}", row.uncertainty.least_confidence));
            fields.push(vote_entropy);
            fields.push(variance);
            out.push_str(&csv_record(&fields));
        }
        Ok(out)
    }

    /// Compact JSON rendering for CLI `--json` / FFI consumers.
    /// Shape: `{"model":…,"strategy":…,"pool_rows":…,"top_k":…|null,
    /// "feature_names":[…],"class_names":[…],"selected":[{index,
    /// rank, score, predicted_class, predicted_class_name,
    /// probabilities, entropy, normalized_entropy, margin,
    /// least_confidence, disagreement:{…}|null, fields:[…]}],
    /// "notes":[…]}`. Only the selected rows are included; every
    /// number is finite by construction.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"model\":");
        out.push_str(&json_escape(&self.model));
        out.push_str(",\"strategy\":");
        out.push_str(&json_escape(self.strategy.name()));
        out.push_str(",\"pool_rows\":");
        out.push_str(&self.pool_rows.to_string());
        out.push_str(",\"top_k\":");
        match self.top_k {
            Some(top_k) => out.push_str(&top_k.to_string()),
            None => out.push_str("null"),
        }
        out.push_str(",\"feature_names\":");
        out.push_str(&json_string_array(&self.feature_names));
        out.push_str(",\"class_names\":");
        out.push_str(&json_string_array(&self.class_names));
        out.push_str(",\"selected\":[");
        for (i, row) in self.selected_rows().iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&active_row_json(row));
        }
        out.push_str("],\"notes\":");
        out.push_str(&json_string_array(&self.notes));
        out.push('}');
        out
    }

    /// Human-readable report for a terminal: headline, the selected
    /// rows (rank, original row index, score, predicted class with
    /// its probability, entropy/margin), and notes.
    pub fn to_text(&self) -> String {
        let selected = self.selected_rows();
        let mut out = String::new();
        out.push_str(&format!(
            "active: model {}, strategy {} ({}), pool {} rows, selected {}\n",
            self.model,
            self.strategy.name(),
            self.strategy.description(),
            self.pool_rows,
            selected.len()
        ));
        out.push_str("rank  row    score     predicted            p(top)  entropy  margin\n");
        for row in selected {
            out.push_str(&format!(
                "{:<5} {:<6} {:<9.6} {:<20} {:<7.4} {:<8.4} {:.4}\n",
                row.rank,
                row.index,
                row.score,
                truncate(&row.predicted_class_name, 20),
                row.uncertainty.top_prob,
                row.uncertainty.entropy,
                row.uncertainty.margin
            ));
        }
        if !self.notes.is_empty() {
            out.push_str("notes:\n");
            for note in &self.notes {
                out.push_str(&format!("  - {note}\n"));
            }
        }
        out
    }
}

impl std::fmt::Display for ActiveReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_text())
    }
}

// ---------------------------------------------------------- entry points

/// Rank an unlabeled CSV pool with a saved model file, dispatching
/// by content: ensemble GGUF bundle, MLP GGUF, MLP JSON, or MLP
/// binary (the same dispatch as the CLI predict path).
/// Text/image/audio/forecast GGUF architectures and regression
/// models are clear errors — active learning here is tabular
/// classification only.
pub fn active_model_path(
    model_path: impl AsRef<Path>,
    csv_text: &str,
    config: &ActiveConfig,
) -> Result<ActiveReport> {
    let model_path = model_path.as_ref();
    let bytes = std::fs::read(model_path)?;
    if is_ensemble_gguf(&bytes) {
        let ensemble = load_ensemble_gguf_bytes(&bytes)?;
        let mut report = active_ensemble(&ensemble, csv_text, config)?;
        report.model = format!(
            "ensemble ({} members, {})",
            ensemble.len(),
            model_path.display()
        );
        return Ok(report);
    }
    if crate::gguf::is_gguf(&bytes) {
        let file = crate::gguf::parse_gguf_bytes(&bytes)?;
        match crate::gguf::architecture(&file) {
            Some("mmte-mlp") => {}
            Some(other) => {
                return shape_err(format!(
                    "active: {other:?} GGUF model is not a tabular MLP; active \
                     supports mmte-mlp and mmte-ensemble classification models"
                ));
            }
            None => {
                return shape_err("active: GGUF file has no general.architecture metadata");
            }
        }
    }
    let model = load_model_any(model_path)?;
    let mut report = active_model_file(&model, csv_text, config)?;
    report.model = format!("mlp ({})", model_path.display());
    Ok(report)
}

/// Rank an unlabeled CSV pool with a model from in-memory bytes:
/// ensemble GGUF bundle, MLP GGUF, or MLP JSON (sniffed by content).
/// Binary MMT1 bytes have no in-memory parser in
/// [`crate::checkpoint`]; they are an error pointing at
/// [`active_model_path`].
pub fn active_model_bytes(
    model_bytes: &[u8],
    csv_text: &str,
    config: &ActiveConfig,
) -> Result<ActiveReport> {
    if is_ensemble_gguf(model_bytes) {
        let ensemble = load_ensemble_gguf_bytes(model_bytes)?;
        let mut report = active_ensemble(&ensemble, csv_text, config)?;
        report.model = format!("ensemble GGUF bundle ({} members)", ensemble.len());
        return Ok(report);
    }
    if crate::gguf::is_gguf(model_bytes) {
        let file = crate::gguf::parse_gguf_bytes(model_bytes)?;
        return match crate::gguf::architecture(&file) {
            Some("mmte-mlp") => {
                let model = crate::gguf::mlp_from_gguf(&file)?;
                let mut report = active_model_file(&model, csv_text, config)?;
                report.model = "mlp (GGUF)".to_string();
                Ok(report)
            }
            Some(other) => shape_err(format!(
                "active: {other:?} GGUF model is not a tabular MLP; active \
                 supports mmte-mlp and mmte-ensemble classification models"
            )),
            None => shape_err("active: GGUF file has no general.architecture metadata"),
        };
    }
    if model_bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        let text = std::str::from_utf8(model_bytes)
            .map_err(|_| Error::Checkpoint("active: model JSON is not valid UTF-8".into()))?;
        let model = parse_model_json(text)?;
        let mut report = active_model_file(&model, csv_text, config)?;
        report.model = "mlp (JSON)".to_string();
        return Ok(report);
    }
    if model_bytes.starts_with(b"MMT1") {
        return shape_err(
            "active: binary (MMT1) model bytes cannot be parsed in memory; \
             use active_model_path, or save the model as .gguf/.json",
        );
    }
    shape_err(
        "active: unrecognized model bytes (expected an mmte-mlp or \
         mmte-ensemble GGUF, or model JSON)",
    )
}

/// Rank an unlabeled CSV pool with a saved classification
/// [`ModelFile`]: rows are standardized with the model's stored
/// mean/std, run through its MLP, and softmaxed — exactly the
/// predict path. [`Strategy::Disagreement`] is an error here (a
/// single model has no members to disagree).
pub fn active_model_file(
    model: &ModelFile,
    csv_text: &str,
    config: &ActiveConfig,
) -> Result<ActiveReport> {
    config.validate()?;
    if config.strategy == Strategy::Disagreement {
        return shape_err(
            "active: disagreement strategy needs an ensemble model with at \
             least 2 members; this is a single MLP (use entropy, margin, or \
             least-confidence)",
        );
    }
    let meta = ModelMeta::from_model_file(model)?;
    let pool = resolve_csv(&meta, csv_text)?;
    check_top_k(config, pool.rows.len())?;
    let mlp = model.to_mlp()?;
    check_finite_params(model)?;
    let mut scored = Vec::with_capacity(pool.rows.len());
    for chunk in pool.rows.chunks(PREDICT_CHUNK) {
        let logits = predict_model_file_rows(model, &mlp, chunk)?;
        for row in &logits {
            scored.push(uncertainty_from_logits_scored(row)?);
        }
    }
    finish("mlp".to_string(), &meta, pool, scored, config)
}

/// Rank an unlabeled CSV pool with an [`EnsembleModel`]: each member
/// standardizes with its own stored mean/std and softmaxes; the
/// reported probabilities are the mean of the member probabilities
/// (the same values `predict_proba_batch` returns, accumulated in
/// f64). With at least 2 members every row also carries member
/// [`Disagreement`]; [`Strategy::Disagreement`] requires that.
pub fn active_ensemble(
    model: &EnsembleModel,
    csv_text: &str,
    config: &ActiveConfig,
) -> Result<ActiveReport> {
    config.validate()?;
    model.validate()?;
    if config.strategy == Strategy::Disagreement && model.len() < 2 {
        return shape_err(format!(
            "active: disagreement strategy needs an ensemble with at least 2 \
             members; this ensemble has {} (use entropy, margin, or \
             least-confidence)",
            model.len()
        ));
    }
    let head = &model.members[0];
    let meta = ModelMeta::from_model_file(head)?;
    let pool = resolve_csv(&meta, csv_text)?;
    check_top_k(config, pool.rows.len())?;
    let mlps: Vec<Mlp> = model
        .members
        .iter()
        .map(|member| member.to_mlp())
        .collect::<Result<Vec<_>>>()?;

    // Per-row member probabilities, built member by member in chunks
    // so the flat batch handed to the tape stays bounded.
    let mut member_probs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); pool.rows.len()];
    for (member, mlp) in model.members.iter().zip(&mlps) {
        let mut offset = 0usize;
        for chunk in pool.rows.chunks(PREDICT_CHUNK) {
            let logits = predict_model_file_rows(member, mlp, chunk)?;
            for (i, row) in logits.iter().enumerate() {
                member_probs[offset + i].push(softmax_f32(row));
            }
            offset += chunk.len();
        }
    }
    let mut scored = Vec::with_capacity(pool.rows.len());
    for (index, members) in member_probs.iter().enumerate() {
        let summary =
            uncertainty_from_member_probabilities_scored(members).map_err(|e| match e {
                Error::ShapeMismatch(msg) => {
                    Error::ShapeMismatch(format!("active: pool row {index}: {msg}"))
                }
                other => other,
            })?;
        // A 1-member ensemble has no meaningful disagreement; drop
        // the always-zero summary so reports stay honest.
        let summary = if model.len() < 2 {
            Scored {
                uncertainty: Uncertainty {
                    disagreement: None,
                    ..summary.uncertainty
                },
                probabilities: summary.probabilities,
            }
        } else {
            summary
        };
        scored.push(summary);
    }
    finish(
        format!("ensemble ({} members)", model.len()),
        &meta,
        pool,
        scored,
        config,
    )
}

// ------------------------------------------------------- pure scoring

/// Shannon entropy (nats) of a class-probability row:
/// `-sum(p_i * ln p_i)`, with `0 * ln 0 = 0`. The row is validated
/// (2..=[`MAX_ACTIVE_CLASSES`] finite probabilities in `[0, 1]`,
/// summing to 1 within [`PROB_SUM_TOLERANCE`]) and renormalized.
/// Maximum `ln(classes)` (uniform), minimum 0 (one-hot).
pub fn entropy(probabilities: &[f64]) -> Result<f64> {
    Ok(entropy_of(&validate_probabilities(probabilities)?))
}

/// Margin `p(top1) - p(top2)` of a class-probability row, in
/// `[0, 1]`: 1 when one class has all the probability, 0 on a tie
/// for first place. Same validation as [`entropy`].
pub fn margin(probabilities: &[f64]) -> Result<f64> {
    let probs = validate_probabilities(probabilities)?;
    let (top, second) = top_two(&probs);
    Ok(top - second)
}

/// Least-confidence uncertainty `1 - p(top1)` of a
/// class-probability row, in `[0, 1]`. Same validation as
/// [`entropy`].
pub fn least_confidence(probabilities: &[f64]) -> Result<f64> {
    let probs = validate_probabilities(probabilities)?;
    Ok(1.0 - top_two(&probs).0)
}

/// Full [`Uncertainty`] summary of a class-probability row (no
/// ensemble disagreement). Same validation as [`entropy`].
pub fn uncertainty(probabilities: &[f64]) -> Result<Uncertainty> {
    let probs = validate_probabilities(probabilities)?;
    Ok(uncertainty_of(&probs, None))
}

/// [`Uncertainty`] from raw classification logits (softmaxed in
/// f64): the per-row scoring a `predict --uncertainty` flag wants
/// for a single model. Logits must be finite, 2..=[`MAX_ACTIVE_CLASSES`]
/// of them.
pub fn uncertainty_from_logits(logits: &[f32]) -> Result<Uncertainty> {
    Ok(uncertainty_from_logits_scored(logits)?.uncertainty)
}

/// Member [`Disagreement`] from one row's per-member class
/// probabilities (`member_probabilities[member][class]`, e.g. each
/// ensemble member's softmax output). Every member row is validated
/// like [`entropy`] and all must share the class count; at least 1
/// member is required (a single member trivially has zero
/// disagreement — the entry points require 2+ for the disagreement
/// strategy).
pub fn ensemble_disagreement(member_probabilities: &[Vec<f64>]) -> Result<Disagreement> {
    let members = validate_member_probabilities(member_probabilities)?;
    Ok(disagreement_of(&members))
}

/// [`Uncertainty`] of an ensemble prediction from one row's
/// per-member class probabilities: entropy/margin/least-confidence
/// of the **mean** member probabilities, plus member
/// [`Disagreement`]. Member rows are `f32`, matching
/// [`EnsembleModel::predict_proba`]-style outputs. This is the
/// per-row scoring a `predict --uncertainty` flag wants for an
/// ensemble.
pub fn uncertainty_from_member_probabilities(
    member_probabilities: &[Vec<f32>],
) -> Result<Uncertainty> {
    Ok(uncertainty_from_member_probabilities_scored(member_probabilities)?.uncertainty)
}

/// Rank class-probability rows most uncertain first under
/// `strategy` (ties by original row index, so the order is
/// deterministic). Rows are `f32`, matching model probability
/// outputs; each is validated and renormalized as in [`entropy`].
/// [`Strategy::Disagreement`] is an error — it needs member
/// probabilities ([`rank_ensemble_probabilities`]). An empty pool
/// ranks to an empty vector.
pub fn rank_probabilities(
    probability_rows: &[Vec<f32>],
    strategy: Strategy,
) -> Result<Vec<RankedRow>> {
    if strategy == Strategy::Disagreement {
        return shape_err(
            "active: disagreement strategy needs per-member probabilities; \
             use rank_ensemble_probabilities",
        );
    }
    check_pool_caps(probability_rows.len())?;
    let mut scored = Vec::with_capacity(probability_rows.len());
    for (index, row) in probability_rows.iter().enumerate() {
        let probs: Vec<f64> = row.iter().map(|&p| p as f64).collect();
        let probs = validate_probabilities(&probs).map_err(|e| row_error(index, e))?;
        scored.push(Scored {
            uncertainty: uncertainty_of(&probs, None),
            probabilities: probs,
        });
    }
    rank_scored(scored, strategy)
}

/// Rank ensemble predictions most uncertain first under `strategy`
/// (ties by original row index). `rows[row][member][class]` holds
/// each member's class probabilities for that pool row; reported
/// probabilities are the member mean and every row carries member
/// [`Disagreement`]. [`Strategy::Disagreement`] requires at least 2
/// members per row. An empty pool ranks to an empty vector.
pub fn rank_ensemble_probabilities(
    rows: &[Vec<Vec<f32>>],
    strategy: Strategy,
) -> Result<Vec<RankedRow>> {
    check_pool_caps(rows.len())?;
    let mut scored = Vec::with_capacity(rows.len());
    for (index, members) in rows.iter().enumerate() {
        if strategy == Strategy::Disagreement && members.len() < 2 {
            return shape_err(format!(
                "active: disagreement strategy needs at least 2 members per \
                 row; pool row {index} has {}",
                members.len()
            ));
        }
        scored.push(
            uncertainty_from_member_probabilities_scored(members)
                .map_err(|e| row_error(index, e))?,
        );
    }
    rank_scored(scored, strategy)
}

/// The top-`k` of an already ranked list (the active-learning
/// query): the first `k` entries, cloned. `k` must be in
/// `1..=ranked.len()` and at most [`MAX_ACTIVE_TOP_K`] — asking for
/// more than the pool holds is an error, not a silent clamp.
pub fn select_top_k<T: Clone>(ranked: &[T], k: usize) -> Result<Vec<T>> {
    if k == 0 || k > MAX_ACTIVE_TOP_K {
        return shape_err(format!(
            "active: top_k must be in 1..={MAX_ACTIVE_TOP_K}, got {k}"
        ));
    }
    if k > ranked.len() {
        return shape_err(format!(
            "active: top_k {k} exceeds the pool size {}",
            ranked.len()
        ));
    }
    Ok(ranked[..k].to_vec())
}

// ------------------------------------------------------------ internals

/// A scored row before ranking: probabilities plus their summary.
struct Scored {
    probabilities: Vec<f64>,
    uncertainty: Uncertainty,
}

fn uncertainty_from_logits_scored(logits: &[f32]) -> Result<Scored> {
    if logits.len() < 2 || logits.len() > MAX_ACTIVE_CLASSES {
        return shape_err(format!(
            "active: classification needs 2..={MAX_ACTIVE_CLASSES} logits, got {}",
            logits.len()
        ));
    }
    if let Some((class, &logit)) = logits.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return shape_err(format!(
            "active: logit for class {class} is not finite ({logit}); the model \
             diverged on this data"
        ));
    }
    let probs = softmax_f64(logits);
    Ok(Scored {
        uncertainty: uncertainty_of(&probs, None),
        probabilities: probs,
    })
}

fn uncertainty_from_member_probabilities_scored(
    member_probabilities: &[Vec<f32>],
) -> Result<Scored> {
    let members_f64: Vec<Vec<f64>> = member_probabilities
        .iter()
        .map(|row| row.iter().map(|&p| p as f64).collect())
        .collect();
    let members = validate_member_probabilities(&members_f64)?;
    let classes = members[0].len();
    let mut mean = vec![0.0f64; classes];
    for member in &members {
        for (sum, &prob) in mean.iter_mut().zip(member) {
            *sum += prob;
        }
    }
    for sum in &mut mean {
        *sum /= members.len() as f64;
    }
    let disagreement = disagreement_of(&members);
    Ok(Scored {
        uncertainty: uncertainty_of(&mean, Some(disagreement)),
        probabilities: mean,
    })
}

/// Validate a probability row and return it renormalized to sum
/// exactly to 1 (in f64).
fn validate_probabilities(probabilities: &[f64]) -> Result<Vec<f64>> {
    if probabilities.len() < 2 || probabilities.len() > MAX_ACTIVE_CLASSES {
        return shape_err(format!(
            "active: a probability row needs 2..={MAX_ACTIVE_CLASSES} classes, \
             got {}",
            probabilities.len()
        ));
    }
    for (class, &prob) in probabilities.iter().enumerate() {
        if !prob.is_finite() {
            return shape_err(format!(
                "active: probability for class {class} is not finite ({prob})"
            ));
        }
        if prob < 0.0 || prob > 1.0 + PROB_SUM_TOLERANCE {
            return shape_err(format!(
                "active: probability for class {class} is {prob}, outside \
                 [0, 1]; pass class probabilities, not logits or scores \
                 (see uncertainty_from_logits)"
            ));
        }
    }
    let sum: f64 = probabilities.iter().sum();
    if (sum - 1.0).abs() > PROB_SUM_TOLERANCE {
        return shape_err(format!(
            "active: probabilities sum to {sum}, expected 1 (tolerance \
             {PROB_SUM_TOLERANCE}); pass class probabilities, not logits or \
             scores (see uncertainty_from_logits)"
        ));
    }
    Ok(probabilities.iter().map(|&p| p / sum).collect())
}

/// Validate every member row and that they share the class count;
/// returns the renormalized rows.
fn validate_member_probabilities(member_probabilities: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    if member_probabilities.is_empty() || member_probabilities.len() > MAX_ACTIVE_MEMBERS {
        return shape_err(format!(
            "active: member probabilities need 1..={MAX_ACTIVE_MEMBERS} members, \
             got {}",
            member_probabilities.len()
        ));
    }
    let classes = member_probabilities[0].len();
    let mut members = Vec::with_capacity(member_probabilities.len());
    for (member, row) in member_probabilities.iter().enumerate() {
        if row.len() != classes {
            return shape_err(format!(
                "active: member {member} has {} class probabilities, expected \
                 {classes} like member 0",
                row.len()
            ));
        }
        members.push(validate_probabilities(row).map_err(|e| match e {
            Error::ShapeMismatch(msg) => {
                Error::ShapeMismatch(format!("active: member {member}: {msg}"))
            }
            other => other,
        })?);
    }
    Ok(members)
}

fn entropy_of(probs: &[f64]) -> f64 {
    // 0 * ln 0 is defined as 0; renormalized probs are in [0, 1],
    // so every term is >= 0 and the sum is finite.
    probs
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.ln())
        .sum()
}

/// Largest and second-largest values (second is 0 for a 1-wide row,
/// which validation rejects before this matters).
fn top_two(probs: &[f64]) -> (f64, f64) {
    let mut top = 0.0f64;
    let mut second = 0.0f64;
    for &prob in probs {
        if prob > top {
            second = top;
            top = prob;
        } else if prob > second {
            second = prob;
        }
    }
    (top, second)
}

/// Argmax, earliest class wins ties (same convention as evaluate).
fn argmax(probs: &[f64]) -> usize {
    let mut best = 0usize;
    for (class, &prob) in probs.iter().enumerate().skip(1) {
        if prob > probs[best] {
            best = class;
        }
    }
    best
}

fn uncertainty_of(probs: &[f64], disagreement: Option<Disagreement>) -> Uncertainty {
    let predicted_class = argmax(probs);
    let (top_prob, second_prob) = top_two(probs);
    let entropy = entropy_of(probs);
    let max_entropy = (probs.len() as f64).ln();
    Uncertainty {
        predicted_class,
        top_prob,
        second_prob,
        entropy,
        normalized_entropy: if max_entropy > 0.0 {
            entropy / max_entropy
        } else {
            0.0
        },
        margin: top_prob - second_prob,
        least_confidence: 1.0 - top_prob,
        disagreement,
    }
}

/// Disagreement of validated (renormalized, same-width) member rows.
fn disagreement_of(members: &[Vec<f64>]) -> Disagreement {
    let classes = members[0].len();
    let member_count = members.len();
    let mut votes = vec![0usize; classes];
    for member in members {
        votes[argmax(member)] += 1;
    }
    let vote_probs: Vec<f64> = votes
        .iter()
        .map(|&vote| vote as f64 / member_count as f64)
        .collect();
    let vote_entropy = entropy_of(&vote_probs);
    let max_entropy = (classes as f64).ln();

    let mut mean_prob_variance = 0.0f64;
    let mut max_prob_variance = 0.0f64;
    for class in 0..classes {
        let mean: f64 =
            members.iter().map(|member| member[class]).sum::<f64>() / member_count as f64;
        let variance: f64 = members
            .iter()
            .map(|member| {
                let diff = member[class] - mean;
                diff * diff
            })
            .sum::<f64>()
            / member_count as f64;
        mean_prob_variance += variance;
        if variance > max_prob_variance {
            max_prob_variance = variance;
        }
    }
    mean_prob_variance /= classes as f64;

    Disagreement {
        member_count,
        votes,
        vote_entropy,
        normalized_vote_entropy: if max_entropy > 0.0 {
            vote_entropy / max_entropy
        } else {
            0.0
        },
        mean_prob_variance,
        max_prob_variance,
    }
}

/// Sort scored rows most uncertain first (score descending, ties by
/// original index) and stamp ranks.
fn rank_scored(scored: Vec<Scored>, strategy: Strategy) -> Result<Vec<RankedRow>> {
    let mut rows: Vec<RankedRow> = Vec::with_capacity(scored.len());
    for (index, item) in scored.into_iter().enumerate() {
        let score = item.uncertainty.score(strategy)?;
        rows.push(RankedRow {
            index,
            rank: 0,
            score,
            probabilities: item.probabilities,
            uncertainty: item.uncertainty,
        });
    }
    rows.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.index.cmp(&b.index))
    });
    for (i, row) in rows.iter_mut().enumerate() {
        row.rank = i + 1;
    }
    Ok(rows)
}

fn check_pool_caps(rows: usize) -> Result<()> {
    if rows > MAX_ACTIVE_ROWS {
        return shape_err(format!(
            "active: pool has {rows} rows, limit is {MAX_ACTIVE_ROWS}"
        ));
    }
    Ok(())
}

fn check_top_k(config: &ActiveConfig, pool_rows: usize) -> Result<()> {
    if let Some(top_k) = config.top_k {
        if top_k > pool_rows {
            return shape_err(format!(
                "active: top_k {top_k} exceeds the pool size {pool_rows}"
            ));
        }
    }
    Ok(())
}

fn row_error(index: usize, error: Error) -> Error {
    match error {
        Error::ShapeMismatch(msg) => {
            Error::ShapeMismatch(format!("active: pool row {index}: {msg}"))
        }
        other => other,
    }
}

/// Numerically stable softmax in f64 (logits are finite; checked by
/// the caller).
fn softmax_f64(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
    let mut probs: Vec<f64> = logits
        .iter()
        .map(|&logit| (logit as f64 - max).exp())
        .collect();
    let sum: f64 = probs.iter().sum();
    // sum >= exp(0) = 1 for the max logit, so this never divides by 0.
    for prob in &mut probs {
        *prob /= sum;
    }
    probs
}

/// Softmax in f32, matching the ensemble module's member outputs.
/// Non-finite logits are caught later by probability validation.
fn softmax_f32(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|e| e / sum).collect()
}

// ------------------------------------------------------------- CSV input

/// Model metadata the CSV resolution needs, from a [`ModelFile`] or
/// an ensemble's first member (members agree on all of it).
struct ModelMeta {
    input_dim: usize,
    output_dim: usize,
    feature_names: Vec<String>,
    label_name: String,
    class_names: Vec<String>,
}

impl ModelMeta {
    fn from_model_file(model: &ModelFile) -> Result<Self> {
        if !model.classification {
            return shape_err(
                "active: model is a regression model; uncertainty sampling \
                 needs a classification model (class probabilities)",
            );
        }
        let input_dim = model.sizes.first().copied().unwrap_or(0);
        let output_dim = model.sizes.last().copied().unwrap_or(0);
        if model.sizes.len() < 2 || input_dim == 0 || output_dim == 0 {
            return shape_err(format!(
                "active: model sizes {:?} are not a usable MLP shape",
                model.sizes
            ));
        }
        if output_dim < 2 {
            return shape_err(format!(
                "active: classification model has {output_dim} output(s), need \
                 at least 2 classes"
            ));
        }
        if output_dim > MAX_ACTIVE_CLASSES {
            return shape_err(format!(
                "active: model has {output_dim} classes, limit is \
                 {MAX_ACTIVE_CLASSES}"
            ));
        }
        if input_dim > MAX_ACTIVE_FEATURES {
            return shape_err(format!(
                "active: model has {input_dim} features, limit is \
                 {MAX_ACTIVE_FEATURES}"
            ));
        }
        if !model.feature_names.is_empty() && model.feature_names.len() != input_dim {
            return shape_err(format!(
                "active: model stores {} feature names for {input_dim} features",
                model.feature_names.len()
            ));
        }
        if !model.class_names.is_empty() && model.class_names.len() != output_dim {
            return shape_err(format!(
                "active: model stores {} class names for {output_dim} classes",
                model.class_names.len()
            ));
        }
        if model.mean.len() != input_dim || model.std.len() != input_dim {
            return shape_err(format!(
                "active: model standardization has mean {} / std {} entries \
                 for {input_dim} features",
                model.mean.len(),
                model.std.len()
            ));
        }
        for (i, (&mean, &std)) in model.mean.iter().zip(&model.std).enumerate() {
            if !mean.is_finite() || !std.is_finite() || std == 0.0 {
                return shape_err(format!(
                    "active: model standardization for feature {i} is mean \
                     {mean} / std {std}, expected finite mean and finite \
                     non-zero std"
                ));
            }
        }
        Ok(Self {
            input_dim,
            output_dim,
            feature_names: model.feature_names.clone(),
            label_name: model.label_name.clone(),
            class_names: model.class_names.clone(),
        })
    }

    fn resolved_feature_names(&self, header: &[String]) -> Vec<String> {
        if !self.feature_names.is_empty() {
            return self.feature_names.clone();
        }
        header
            .iter()
            .filter(|name| name.as_str() != self.label_name.trim())
            .cloned()
            .collect()
    }

    fn resolved_class_names(&self) -> Vec<String> {
        if self.class_names.is_empty() {
            (0..self.output_dim).map(|i| i.to_string()).collect()
        } else {
            self.class_names.clone()
        }
    }
}

/// Unlabeled pool resolved against a model: feature rows in model
/// order plus every original record, preserved for output.
struct Pool {
    header: Vec<String>,
    feature_names: Vec<String>,
    rows: Vec<Vec<f32>>,
    records: Vec<Vec<String>>,
}

/// Parse unlabeled CSV text against model metadata: feature columns
/// in model order, all original fields preserved.
fn resolve_csv(meta: &ModelMeta, csv_text: &str) -> Result<Pool> {
    if csv_text.len() > MAX_ACTIVE_CSV_BYTES {
        return shape_err(format!(
            "active: pool CSV is {} bytes (limit {MAX_ACTIVE_CSV_BYTES})",
            csv_text.len()
        ));
    }
    let records = parse_csv(csv_text)?;
    if records.len() < 2 {
        return shape_err("active: pool CSV needs a header row and at least one data row");
    }
    let (header, body) = records.split_first().expect("checked length");
    check_header(header)?;

    let feature_names = meta.resolved_feature_names(header);
    if feature_names.len() != meta.input_dim {
        return shape_err(format!(
            "active: model expects {} feature(s) but the CSV provides {} \
             ({feature_names:?}); header is {header:?}",
            meta.input_dim,
            feature_names.len()
        ));
    }
    let feature_idx: Vec<usize> = feature_names
        .iter()
        .map(|name| column_index(header, name))
        .collect::<Result<_>>()?;

    if body.len() > MAX_ACTIVE_ROWS {
        return shape_err(format!(
            "active: pool CSV has {} rows, limit is {MAX_ACTIVE_ROWS}",
            body.len()
        ));
    }
    let cells = body.len() as u64 * feature_names.len() as u64;
    if cells > MAX_ACTIVE_CELLS as u64 {
        return shape_err(format!(
            "active: pool data has {cells} cells ({} rows x {} features), \
             limit is {MAX_ACTIVE_CELLS}",
            body.len(),
            feature_names.len()
        ));
    }

    let mut rows = Vec::with_capacity(body.len());
    for (row, record) in body.iter().enumerate() {
        let line = row + 2; // 1-based, header is line 1
        if record.len() != header.len() {
            return shape_err(format!(
                "active: csv line {line}: expected {} fields, got {}",
                header.len(),
                record.len()
            ));
        }
        let mut features = Vec::with_capacity(feature_idx.len());
        for (name, &idx) in feature_names.iter().zip(&feature_idx) {
            features.push(parse_csv_number(&record[idx], line, name)?);
        }
        rows.push(features);
    }

    Ok(Pool {
        header: header.clone(),
        feature_names,
        rows,
        records: body.to_vec(),
    })
}

fn check_header(header: &[String]) -> Result<()> {
    for (i, name) in header.iter().enumerate() {
        if name.trim().is_empty() {
            return shape_err(format!("active: pool CSV header column {} is empty", i + 1));
        }
        if header[..i].contains(name) {
            return shape_err(format!(
                "active: pool CSV header has duplicate column {name:?}"
            ));
        }
    }
    Ok(())
}

fn column_index(header: &[String], name: &str) -> Result<usize> {
    header.iter().position(|h| h == name).ok_or_else(|| {
        Error::ShapeMismatch(format!(
            "active: feature column {name:?} not found; header is {header:?}"
        ))
    })
}

fn parse_csv_number(value: &str, line: usize, column: &str) -> Result<f32> {
    let parsed: f32 = value.trim().parse().map_err(|_| {
        Error::ShapeMismatch(format!(
            "active: csv line {line}: column {column:?} value {value:?} is \
             not a number"
        ))
    })?;
    if !parsed.is_finite() {
        return shape_err(format!(
            "active: csv line {line}: column {column:?} value {value:?} is \
             not finite"
        ));
    }
    Ok(parsed)
}

/// Parse CSV text into records of string fields (header first).
/// Same semantics as [`crate::formats`]: quoted fields with embedded
/// commas/newlines and `""` escapes, CRLF, BOM, empty lines skipped,
/// unquoted fields trimmed. Kept local because active also needs the
/// raw records to write the selected rows back out.
fn parse_csv(text: &str) -> Result<Vec<Vec<String>>> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut records: Vec<Vec<String>> = Vec::new();
    let mut record: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut chars = text.chars().peekable();
    let mut in_quotes = false;
    let mut field_quoted = false;
    let mut field_has_non_ws = false;

    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    field.push('"');
                    chars.next();
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(c);
            }
        } else if c == '"' && !field_has_non_ws && !field_quoted {
            in_quotes = true;
            field_quoted = true;
            field.clear();
        } else if c == ',' {
            record.push(finish_field(&field, field_quoted));
            field.clear();
            field_quoted = false;
            field_has_non_ws = false;
        } else if c == '\n' || c == '\r' {
            if c == '\r' && chars.peek() == Some(&'\n') {
                chars.next();
            }
            record.push(finish_field(&field, field_quoted));
            field.clear();
            field_quoted = false;
            field_has_non_ws = false;
            if !(record.len() == 1 && record[0].is_empty()) {
                records.push(std::mem::take(&mut record));
            } else {
                record.clear();
            }
        } else {
            if !c.is_whitespace() {
                field_has_non_ws = true;
            }
            field.push(c);
        }
    }
    if in_quotes {
        return shape_err("active: csv: unterminated quoted field");
    }
    if !field.is_empty() || !record.is_empty() {
        record.push(finish_field(&field, field_quoted));
        if !(record.len() == 1 && record[0].is_empty()) {
            records.push(record);
        }
    }
    Ok(records)
}

fn finish_field(field: &str, quoted: bool) -> String {
    if quoted {
        field.to_string()
    } else {
        field.trim().to_string()
    }
}

/// One CSV record with a trailing newline, quoting fields that
/// contain a comma, quote, or newline (quotes doubled).
fn csv_record(fields: &[String]) -> String {
    let mut out = String::new();
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if field.contains([',', '"', '\n', '\r']) {
            out.push('"');
            out.push_str(&field.replace('"', "\"\""));
            out.push('"');
        } else {
            out.push_str(field);
        }
    }
    out.push('\n');
    out
}

// ------------------------------------------------------------ core finish

/// Shared tail of the model entry points: rank the scored pool and
/// assemble the report with its caveats.
fn finish(
    model: String,
    meta: &ModelMeta,
    pool: Pool,
    scored: Vec<Scored>,
    config: &ActiveConfig,
) -> Result<ActiveReport> {
    let class_names = meta.resolved_class_names();
    let pool_rows = pool.rows.len();
    let ranked = rank_scored(scored, config.strategy)?;
    let entries: Vec<ActiveRow> = ranked
        .into_iter()
        .map(|row| ActiveRow {
            index: row.index,
            rank: row.rank,
            score: row.score,
            predicted_class: row.uncertainty.predicted_class,
            predicted_class_name: class_names
                .get(row.uncertainty.predicted_class)
                .cloned()
                .unwrap_or_default(),
            probabilities: row.probabilities,
            uncertainty: row.uncertainty,
            fields: pool.records[row.index].clone(),
        })
        .collect();

    let mut notes = vec![
        format!(
            "strategy {}: {}; larger score = more uncertain, ties break by \
             original row index",
            config.strategy.name(),
            config.strategy.description()
        ),
        "uncertainty scores are heuristics, not calibrated probabilities of \
         error; a confidently wrong model scores its mistakes as certain"
            .to_string(),
    ];
    if config.strategy == Strategy::Disagreement {
        notes.push(
            "disagreement ranking uses vote entropy; per-class probability \
             variance is reported alongside but does not affect the order"
                .to_string(),
        );
    }
    if let Some(top_k) = config.top_k {
        if top_k < pool_rows {
            notes.push(format!(
                "selected the top {top_k} of {pool_rows} pool rows for labeling"
            ));
        }
    }

    Ok(ActiveReport {
        model,
        strategy: config.strategy,
        pool_rows,
        top_k: config.top_k,
        header: pool.header,
        feature_names: pool.feature_names,
        class_names,
        entries,
        notes,
    })
}

/// Standardize + forward one chunk of raw rows through a model file,
/// returning classification logits. Non-finite outputs are caught by
/// the caller's scoring validation.
fn predict_model_file_rows(
    model: &ModelFile,
    mlp: &Mlp,
    rows: &[Vec<f32>],
) -> Result<Vec<Vec<f32>>> {
    let input_dim = mlp.input_dim();
    let output_dim = mlp.output_dim();
    let mut flat = Vec::with_capacity(rows.len() * input_dim);
    for row in rows {
        flat.extend_from_slice(&model.standardize(row)?);
    }
    let predicted = mlp.predict(&flat, rows.len())?;
    Ok(predicted
        .chunks_exact(output_dim)
        .map(|row| row.to_vec())
        .collect())
}

fn check_finite_params(model: &ModelFile) -> Result<()> {
    if model
        .params
        .iter()
        .any(|param| param.data.iter().any(|value| !value.is_finite()))
    {
        return shape_err("active: model parameters contain non-finite values");
    }
    Ok(())
}

// ------------------------------------------------------------- rendering

fn active_row_json(row: &ActiveRow) -> String {
    let uncertainty = &row.uncertainty;
    let mut out = String::new();
    out.push_str("{\"index\":");
    out.push_str(&row.index.to_string());
    out.push_str(",\"rank\":");
    out.push_str(&row.rank.to_string());
    out.push_str(",\"score\":");
    out.push_str(&json_number(row.score));
    out.push_str(",\"predicted_class\":");
    out.push_str(&row.predicted_class.to_string());
    out.push_str(",\"predicted_class_name\":");
    out.push_str(&json_escape(&row.predicted_class_name));
    out.push_str(",\"probabilities\":[");
    for (i, prob) in row.probabilities.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_number(*prob));
    }
    out.push_str("],\"entropy\":");
    out.push_str(&json_number(uncertainty.entropy));
    out.push_str(",\"normalized_entropy\":");
    out.push_str(&json_number(uncertainty.normalized_entropy));
    out.push_str(",\"margin\":");
    out.push_str(&json_number(uncertainty.margin));
    out.push_str(",\"least_confidence\":");
    out.push_str(&json_number(uncertainty.least_confidence));
    out.push_str(",\"disagreement\":");
    match &uncertainty.disagreement {
        Some(disagreement) => {
            out.push_str("{\"member_count\":");
            out.push_str(&disagreement.member_count.to_string());
            out.push_str(",\"votes\":[");
            for (i, vote) in disagreement.votes.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&vote.to_string());
            }
            out.push_str("],\"vote_entropy\":");
            out.push_str(&json_number(disagreement.vote_entropy));
            out.push_str(",\"normalized_vote_entropy\":");
            out.push_str(&json_number(disagreement.normalized_vote_entropy));
            out.push_str(",\"mean_prob_variance\":");
            out.push_str(&json_number(disagreement.mean_prob_variance));
            out.push_str(",\"max_prob_variance\":");
            out.push_str(&json_number(disagreement.max_prob_variance));
            out.push('}');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"fields\":");
    out.push_str(&json_string_array(&row.fields));
    out.push('}');
    out
}

/// Finite f64 as a JSON number (scores are finite by construction;
/// the guard keeps the output valid JSON even if that ever breaks).
fn json_number(value: f64) -> String {
    if value.is_finite() {
        format!("{value}")
    } else {
        "null".to_string()
    }
}

fn json_string_array(values: &[String]) -> String {
    let items: Vec<String> = values.iter().map(|value| json_escape(value)).collect();
    format!("[{}]", items.join(","))
}

/// JSON string literal with the escapes JSON requires (same rules as
/// the evaluate module's escaper, kept local so this module stands
/// alone).
fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Truncate to `width` chars for the text table (char-boundary safe).
fn truncate(value: &str, width: usize) -> String {
    if value.chars().count() <= width {
        value.to_string()
    } else {
        value
            .chars()
            .take(width.saturating_sub(1))
            .collect::<String>()
            + "…"
    }
}

fn shape_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::ShapeMismatch(msg.into()))
}
