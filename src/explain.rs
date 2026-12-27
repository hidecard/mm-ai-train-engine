//! Permutation feature importance for tabular models ("explain").
//!
//! Given a trained model and a labelled dataset, this module measures
//! how much the model *relies* on each input feature: score the model
//! on the dataset as-is (the baseline), then, for each feature column
//! in turn, shuffle that column across rows — breaking its relationship
//! with the label while keeping its marginal distribution — and score
//! again. The drop in score is the feature's importance:
//!
//! - classification: `importance = baseline_accuracy - permuted_accuracy`
//! - regression: `importance = permuted_rmse - baseline_rmse`
//!
//! so a positive importance always means "the model got worse without
//! this feature" and larger is more important, for both tasks. Each
//! feature is shuffled [`ExplainConfig::repeats`] times (deterministic
//! per-feature/per-repeat seeds derived from [`ExplainConfig::seed`])
//! and the mean drop is reported, with the population standard
//! deviation across repeats as a stability indicator. Features come
//! back sorted by importance descending (ties by column index), each
//! with a `share`: its positive importance as a fraction of the total
//! positive importance, so shares sum to 1 whenever any feature
//! matters and are all 0 when none does.
//!
//! Entry points, from most to least specific:
//!
//! - [`permutation_importance_model_file`] — a saved
//!   [`crate::checkpoint::ModelFile`] on **raw** rows (its stored
//!   standardization and target un-standardization are applied, and
//!   its feature names are used). This is what a CLI
//!   `explain --model <file> --data <csv>` or an FFI JSON call wants.
//! - [`permutation_importance_ensemble`] — an
//!   [`crate::ensemble::EnsembleModel`] on raw rows, same conventions.
//! - [`permutation_importance_mlp`] — a bare [`Mlp`] on rows **as the
//!   network sees them** (standardize first if it was trained that
//!   way, mirroring [`crate::tune`] / [`crate::cv`]).
//! - [`permutation_importance_with_predictor`] — any batch predictor
//!   closure returning one output row per input row (class scores for
//!   classification, values for regression).
//!
//! Caveats worth surfacing to users: importance measures reliance of
//! *this* model on *this* dataset, not causality. Correlated features
//! split or mask each other's importance (shuffling one leaves its
//! twin intact), a constant column always scores exactly 0, and a
//! small negative importance is shuffle noise, not "harmful feature".
//! Prefer held-out rows the model did not train on; on training data
//! an overfit model can look reliant on noise it memorized.
//!
//! Everything is deterministic for a given seed and dataset, and work
//! is capped (see [`MAX_EXPLAIN_WORK`]) so a typo'd flag cannot launch
//! an unbounded run: the cost is one baseline pass plus
//! `features * repeats` permuted passes over the dataset.
//!
//! ```rust
//! use mm_ai_train_engine::data::Dataset;
//! use mm_ai_train_engine::explain::{
//!     permutation_importance_with_predictor, ExplainConfig,
//! };
//! use mm_ai_train_engine::rng::Rng;
//!
//! // y = 2 * x0; x1 is pure noise the predictor ignores.
//! let mut rng = Rng::new(7);
//! let mut inputs = Vec::new();
//! let mut targets = Vec::new();
//! for _ in 0..200 {
//!     let x0 = rng.uniform(-2.0, 2.0);
//!     inputs.push(vec![x0, rng.uniform(-2.0, 2.0)]);
//!     targets.push(vec![2.0 * x0]);
//! }
//! let dataset = Dataset::regression(inputs, targets).unwrap();
//! let result = permutation_importance_with_predictor(
//!     |rows: &[Vec<f32>]| Ok(rows.iter().map(|r| vec![2.0 * r[0]]).collect()),
//!     &dataset,
//!     &ExplainConfig::default(),
//! )
//! .unwrap();
//! assert_eq!(result.features[0].index, 0);
//! assert!(result.features[0].importance > 1.0);
//! assert_eq!(result.features[1].importance, 0.0);
//! ```

use crate::checkpoint::ModelFile;
use crate::data::Dataset;
use crate::ensemble::EnsembleModel;
use crate::error::{Error, Result};
use crate::nn::Mlp;
use crate::rng::Rng;

/// Maximum shuffle repeats per feature.
pub const MAX_REPEATS: usize = 100;
/// Maximum dataset rows accepted for one explain run.
pub const MAX_EXPLAIN_ROWS: usize = 1_000_000;
/// Maximum feature columns accepted for one explain run.
pub const MAX_EXPLAIN_FEATURES: usize = 4096;
/// Maximum dataset cells (`rows * features`) accepted. The permuted
/// working copy is one more dataset of this size (64 MiB of `f32` at
/// the cap), so this bounds memory independently of the work cap.
pub const MAX_EXPLAIN_CELLS: usize = 16 * 1024 * 1024;
/// Work budget in row-predictions: `rows * (1 + features * repeats)`
/// (baseline pass plus every permuted pass) must not exceed this. For
/// an ensemble each row-prediction is multiplied by the member count,
/// since every member predicts every row. At the default 10 repeats
/// this allows e.g. 10,000 rows x 19 features, or 1,000 rows x 199
/// features; reduce repeats or rows beyond that.
pub const MAX_EXPLAIN_WORK: u64 = 20_000_000;

/// Rows per predictor call in the MLP / model-file / ensemble
/// wrappers, bounding the flat batch handed to the tape. The generic
/// predictor entry point passes all rows at once and chunks itself if
/// it needs to.
const PREDICT_CHUNK: usize = 4096;

/// Explain configuration. `ExplainConfig::default()` is 10 repeats at
/// seed 42 with generated feature names (`feature_0`, …); override
/// fields as needed, e.g.
/// `ExplainConfig { repeats: 30, ..Default::default() }`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExplainConfig {
    /// Shuffles per feature, 1..=[`MAX_REPEATS`] (default 10). More
    /// repeats shrink the shuffle noise in each importance (watch
    /// [`FeatureImportance::std`]) at linear cost.
    pub repeats: usize,
    /// Seed for every column shuffle. Each (feature, repeat) pair
    /// derives its own shuffle seed from this, so results are
    /// reproducible and one feature's shuffles do not depend on how
    /// many features were explained before it.
    pub seed: u64,
    /// Feature names, one per column, used in the result (and its
    /// JSON). Empty means "use the model's stored names, or generate
    /// `feature_0…`"; a non-empty list must match the dataset width
    /// exactly and overrides any model-stored names.
    pub feature_names: Vec<String>,
}

impl Default for ExplainConfig {
    fn default() -> Self {
        Self {
            repeats: 10,
            seed: 42,
            feature_names: Vec::new(),
        }
    }
}

impl ExplainConfig {
    /// Set the shuffle repeats per feature (1..=[`MAX_REPEATS`]).
    pub fn with_repeats(mut self, repeats: usize) -> Self {
        self.repeats = repeats;
        self
    }

    /// Set the shuffle seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set explicit feature names (must match the dataset width).
    pub fn with_feature_names(mut self, feature_names: Vec<String>) -> Self {
        self.feature_names = feature_names;
        self
    }

    /// Check the config-only caps and ranges, with an error naming the
    /// offending value and its limit. Dataset-dependent checks (width
    /// vs. `feature_names`, work budget) happen in the explain calls.
    pub fn validate(&self) -> Result<()> {
        if self.repeats == 0 || self.repeats > MAX_REPEATS {
            return shape_err(format!(
                "explain: repeats must be in 1..={MAX_REPEATS}, got {}",
                self.repeats
            ));
        }
        for (i, name) in self.feature_names.iter().enumerate() {
            if name.is_empty() {
                return shape_err(format!("explain: feature name {i} is empty"));
            }
            if name.len() > 1024 {
                return shape_err(format!(
                    "explain: feature name {i} is {} bytes (limit 1024)",
                    name.len()
                ));
            }
        }
        Ok(())
    }
}

/// Primary metric an explain run reports, chosen by the dataset kind
/// (same convention as [`crate::cv::CvMetric`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExplainMetric {
    /// Classification accuracy in `[0, 1]`; higher is better.
    Accuracy,
    /// Regression root-mean-square error over all target values;
    /// lower is better.
    Rmse,
}

impl ExplainMetric {
    pub fn name(self) -> &'static str {
        match self {
            ExplainMetric::Accuracy => "accuracy",
            ExplainMetric::Rmse => "rmse",
        }
    }

    pub fn higher_is_better(self) -> bool {
        matches!(self, ExplainMetric::Accuracy)
    }
}

/// Importance of one feature column.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureImportance {
    /// Zero-based column index in the dataset / model input.
    pub index: usize,
    /// Feature name (config, model-stored, or generated `feature_i`).
    pub name: String,
    /// Mean score drop when this column is shuffled: accuracy points
    /// lost (classification) or RMSE gained (regression). Positive
    /// means the model relies on the feature; ~0 means it does not;
    /// a small negative value is shuffle noise.
    pub importance: f64,
    /// Population standard deviation of the per-repeat drops. Large
    /// relative to `importance` means "run more repeats before
    /// trusting the ranking".
    pub std: f64,
    /// `max(importance, 0)` as a fraction of the total positive
    /// importance across features, in `[0, 1]`. Shares sum to 1 when
    /// any feature has positive importance, and are all 0 otherwise.
    pub share: f64,
    /// Mean metric over the permuted repeats (accuracy or RMSE, same
    /// units as [`ExplainResult::baseline`]).
    pub permuted_metric_mean: f64,
    /// Metric for each repeat, in repeat order; length is
    /// [`ExplainResult::repeats`].
    pub permuted_metrics: Vec<f64>,
}

/// Outcome of one explain run: the baseline score plus every feature
/// sorted by importance descending.
#[derive(Debug, Clone, PartialEq)]
pub struct ExplainResult {
    /// Which metric `baseline` and the permuted metrics report.
    pub metric: ExplainMetric,
    /// Metric on the dataset as given, before any shuffling.
    pub baseline: f64,
    /// Dataset rows scored.
    pub rows: usize,
    /// Shuffles per feature that were run.
    pub repeats: usize,
    /// Seed the shuffles derived from.
    pub seed: u64,
    /// One entry per feature column, sorted by `importance`
    /// descending; ties keep the lower column index first.
    pub features: Vec<FeatureImportance>,
}

impl ExplainResult {
    pub fn is_classification(&self) -> bool {
        matches!(self.metric, ExplainMetric::Accuracy)
    }

    /// The most important feature, if the dataset had any columns
    /// (it always has at least one, so this is `Some` in practice).
    pub fn top(&self) -> Option<&FeatureImportance> {
        self.features.first()
    }

    /// Compact JSON rendering for CLI `--json` / FFI consumers:
    /// `{"metric":…,"higher_is_better":…,"baseline":…,"rows":…,
    /// "repeats":…,"seed":…,"features":[{"index":…,"name":…,
    /// "importance":…,"std":…,"share":…,"permuted_metric_mean":…,
    /// "permuted_metrics":[…]}, …]}` with features in result order.
    /// All numbers are finite by construction (non-finite predictions
    /// are an error, never a result).
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"metric\":");
        out.push_str(&json_escape(self.metric.name()));
        out.push_str(",\"higher_is_better\":");
        out.push_str(if self.metric.higher_is_better() {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"baseline\":");
        out.push_str(&json_number(self.baseline));
        out.push_str(",\"rows\":");
        out.push_str(&self.rows.to_string());
        out.push_str(",\"repeats\":");
        out.push_str(&self.repeats.to_string());
        out.push_str(",\"seed\":");
        out.push_str(&self.seed.to_string());
        out.push_str(",\"features\":[");
        for (i, feature) in self.features.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"index\":");
            out.push_str(&feature.index.to_string());
            out.push_str(",\"name\":");
            out.push_str(&json_escape(&feature.name));
            out.push_str(",\"importance\":");
            out.push_str(&json_number(feature.importance));
            out.push_str(",\"std\":");
            out.push_str(&json_number(feature.std));
            out.push_str(",\"share\":");
            out.push_str(&json_number(feature.share));
            out.push_str(",\"permuted_metric_mean\":");
            out.push_str(&json_number(feature.permuted_metric_mean));
            out.push_str(",\"permuted_metrics\":[");
            for (j, value) in feature.permuted_metrics.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                out.push_str(&json_number(*value));
            }
            out.push_str("]}");
        }
        out.push_str("]}");
        out
    }
}

/// Permutation importance of a bare [`Mlp`] on `dataset` rows **as the
/// network sees them** (no standardization is applied here). The
/// dataset kind picks the metric: classification datasets need a
/// model with at least 2 outputs and labels below that count;
/// regression datasets need `target_dim == model.output_dim()`.
/// Feature names come from `config`, or are generated.
pub fn permutation_importance_mlp(
    model: &Mlp,
    dataset: &Dataset,
    config: &ExplainConfig,
) -> Result<ExplainResult> {
    if model.input_dim() != dataset.input_dim() {
        return shape_err(format!(
            "explain: model expects {} features, dataset has {} columns",
            model.input_dim(),
            dataset.input_dim()
        ));
    }
    check_output_dim(model.output_dim(), dataset)?;
    explain_core(
        |rows| predict_mlp_rows(model, rows),
        dataset,
        config,
        None,
        1,
    )
}

/// Permutation importance of a saved [`ModelFile`] on **raw** dataset
/// rows: each row is standardized with the model's stored mean/std,
/// run through its MLP, and (for regression) un-standardized with the
/// stored target statistics before scoring — exactly the predict
/// path, so importance is in raw target units. The dataset kind must
/// match the model's task, and the model's feature names are used
/// unless `config` overrides them.
pub fn permutation_importance_model_file(
    model: &ModelFile,
    dataset: &Dataset,
    config: &ExplainConfig,
) -> Result<ExplainResult> {
    if model.classification != dataset.is_classification() {
        return shape_err(format!(
            "explain: model is a {} model but the dataset is {}",
            task_name(model.classification),
            task_name(dataset.is_classification())
        ));
    }
    let input_dim = model.sizes.first().copied().unwrap_or(0);
    if input_dim != dataset.input_dim() {
        return shape_err(format!(
            "explain: model expects {input_dim} features {:?}, dataset has {} columns",
            model.feature_names,
            dataset.input_dim()
        ));
    }
    if model.mean.len() != input_dim || model.std.len() != input_dim {
        return shape_err(format!(
            "explain: model standardization has mean {} / std {} entries for {input_dim} features",
            model.mean.len(),
            model.std.len()
        ));
    }
    for (i, (&mean, &std)) in model.mean.iter().zip(&model.std).enumerate() {
        if !mean.is_finite() || !std.is_finite() || std == 0.0 {
            return shape_err(format!(
                "explain: model standardization for feature {i} is mean {mean} / std {std}, \
                 expected finite mean and finite non-zero std"
            ));
        }
    }
    let output_dim = model.sizes.last().copied().unwrap_or(0);
    check_output_dim(output_dim, dataset)?;
    let mlp = model.to_mlp()?;
    let default_names = model_names(&model.feature_names, input_dim)?;
    explain_core(
        |rows| {
            let standardized: Vec<Vec<f32>> = rows
                .iter()
                .map(|row| model.standardize(row))
                .collect::<Result<_>>()?;
            let outputs = predict_mlp_rows(&mlp, &standardized)?;
            Ok(outputs
                .iter()
                .map(|row| model.display_outputs(row))
                .collect())
        },
        dataset,
        config,
        default_names.as_deref(),
        1,
    )
}

/// Permutation importance of an [`EnsembleModel`] on **raw** dataset
/// rows, scoring the members' averaged prediction (mean class
/// probabilities for classification, mean outputs for regression —
/// the same values its `predict_batch` returns). The dataset kind
/// must match the ensemble's task; feature names come from the
/// members unless `config` overrides them. Cost scales with the
/// member count and the work cap accounts for it.
pub fn permutation_importance_ensemble(
    model: &EnsembleModel,
    dataset: &Dataset,
    config: &ExplainConfig,
) -> Result<ExplainResult> {
    model.validate()?;
    let classification = model
        .classification()
        .expect("validated ensemble has a first member");
    if classification != dataset.is_classification() {
        return shape_err(format!(
            "explain: ensemble is a {} model but the dataset is {}",
            task_name(classification),
            task_name(dataset.is_classification())
        ));
    }
    let input_dim = model
        .input_dim()
        .expect("validated ensemble has an input dim");
    if input_dim != dataset.input_dim() {
        return shape_err(format!(
            "explain: ensemble expects {input_dim} features {:?}, dataset has {} columns",
            model.members[0].feature_names,
            dataset.input_dim()
        ));
    }
    let output_dim = model
        .output_dim()
        .expect("validated ensemble has an output dim");
    check_output_dim(output_dim, dataset)?;
    let default_names = model_names(&model.members[0].feature_names, input_dim)?;
    explain_core(
        |rows| {
            let mut outputs = Vec::with_capacity(rows.len());
            for chunk in rows.chunks(PREDICT_CHUNK) {
                outputs.extend(model.predict_batch(chunk)?);
            }
            Ok(outputs)
        },
        dataset,
        config,
        default_names.as_deref(),
        model.len(),
    )
}

/// Permutation importance for any batch predictor: `predict_batch`
/// receives feature rows and must return exactly one output row per
/// input row, all of the same width — class scores (argmax wins,
/// earliest class on a tie) for a classification dataset, predicted
/// values for a regression dataset (width must equal the target
/// dimension). It is called once for the baseline and
/// `features * repeats` times on permuted copies, always with the
/// full dataset; chunk internally if the predictor needs bounded
/// batches. Non-finite outputs are an error (the model diverged),
/// never a silently poisoned importance.
pub fn permutation_importance_with_predictor<F>(
    predict_batch: F,
    dataset: &Dataset,
    config: &ExplainConfig,
) -> Result<ExplainResult>
where
    F: FnMut(&[Vec<f32>]) -> Result<Vec<Vec<f32>>>,
{
    explain_core(predict_batch, dataset, config, None, 1)
}

/// Shared engine behind every entry point. `work_factor` multiplies
/// the row-prediction count for the work cap (ensemble members).
fn explain_core<F>(
    mut predict_batch: F,
    dataset: &Dataset,
    config: &ExplainConfig,
    default_names: Option<&[String]>,
    work_factor: usize,
) -> Result<ExplainResult>
where
    F: FnMut(&[Vec<f32>]) -> Result<Vec<Vec<f32>>>,
{
    config.validate()?;
    let names = resolve_names(config, default_names, dataset.input_dim())?;
    validate_dataset(dataset, config, work_factor)?;

    let rows = dataset.inputs();
    let baseline_predictions = predict_batch(rows)?;
    let output_dim = validate_predictions(&baseline_predictions, rows.len(), "baseline")?;
    check_output_dim(output_dim, dataset)?;
    let metric = if dataset.is_classification() {
        ExplainMetric::Accuracy
    } else {
        ExplainMetric::Rmse
    };
    let baseline = metric_of(&baseline_predictions, dataset);

    // One working copy, mutated column by column and restored after
    // each feature, so permuted passes allocate no fresh dataset.
    let mut working: Vec<Vec<f32>> = rows.to_vec();
    let mut features = Vec::with_capacity(dataset.input_dim());
    for index in 0..dataset.input_dim() {
        let column: Vec<f32> = rows.iter().map(|row| row[index]).collect();
        let mut permuted_metrics = Vec::with_capacity(config.repeats);
        for repeat in 0..config.repeats {
            let mut shuffled = column.clone();
            Rng::new(derive_seed(config.seed, index, repeat)).shuffle(&mut shuffled);
            for (row, &value) in working.iter_mut().zip(&shuffled) {
                row[index] = value;
            }
            let predictions = predict_batch(&working)?;
            let width = validate_predictions(
                &predictions,
                rows.len(),
                &format!("feature {index} ({}) repeat {repeat}", names[index]),
            )?;
            if width != output_dim {
                return shape_err(format!(
                    "explain: predictor returned width {width} for feature {index} repeat \
                     {repeat}, baseline width was {output_dim}"
                ));
            }
            permuted_metrics.push(metric_of(&predictions, dataset));
        }
        for (row, &value) in working.iter_mut().zip(&column) {
            row[index] = value;
        }

        let permuted_metric_mean =
            permuted_metrics.iter().sum::<f64>() / permuted_metrics.len() as f64;
        // Per-repeat drops, signed so positive = "worse without it"
        // for both metrics; std is over the drops (same spread as
        // over the permuted metrics themselves).
        let drops: Vec<f64> = permuted_metrics
            .iter()
            .map(|&permuted| drop_of(metric, baseline, permuted))
            .collect();
        let importance = normalize_zero(drops.iter().sum::<f64>() / drops.len() as f64);
        let variance = drops
            .iter()
            .map(|&drop| (drop - importance) * (drop - importance))
            .sum::<f64>()
            / drops.len() as f64;
        features.push(FeatureImportance {
            index,
            name: names[index].clone(),
            importance,
            std: variance.sqrt(),
            share: 0.0, // filled in below, once every importance is known
            permuted_metric_mean,
            permuted_metrics,
        });
    }

    let total_positive: f64 = features
        .iter()
        .map(|feature| feature.importance.max(0.0))
        .sum();
    if total_positive > 0.0 {
        for feature in &mut features {
            feature.share = feature.importance.max(0.0) / total_positive;
        }
    }
    // Importance descending; column index breaks ties so the order is
    // fully deterministic even when importances are exactly equal
    // (e.g. several constant columns at 0).
    features.sort_by(|a, b| {
        b.importance
            .partial_cmp(&a.importance)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.index.cmp(&b.index))
    });

    Ok(ExplainResult {
        metric,
        baseline,
        rows: rows.len(),
        repeats: config.repeats,
        seed: config.seed,
        features,
    })
}

fn task_name(classification: bool) -> &'static str {
    if classification {
        "classification"
    } else {
        "regression"
    }
}

/// Model-stored names if they cover every column, `None` (generate)
/// if the model stored none, and a clear error if they cover only
/// some columns — a half-named result would mislabel features.
fn model_names(names: &[String], input_dim: usize) -> Result<Option<Vec<String>>> {
    if names.is_empty() {
        Ok(None)
    } else if names.len() == input_dim {
        Ok(Some(names.to_vec()))
    } else {
        shape_err(format!(
            "explain: model stores {} feature names for {input_dim} features",
            names.len()
        ))
    }
}

/// Config names win, then model names, then generated `feature_i`.
fn resolve_names(
    config: &ExplainConfig,
    default_names: Option<&[String]>,
    input_dim: usize,
) -> Result<Vec<String>> {
    if !config.feature_names.is_empty() {
        if config.feature_names.len() != input_dim {
            return shape_err(format!(
                "explain: {} feature names for a dataset with {input_dim} columns",
                config.feature_names.len()
            ));
        }
        return Ok(config.feature_names.clone());
    }
    if let Some(names) = default_names {
        debug_assert_eq!(names.len(), input_dim);
        return Ok(names.to_vec());
    }
    Ok((0..input_dim).map(|i| format!("feature_{i}")).collect())
}

/// Dataset-side caps and finiteness, checked before any prediction so
/// a bad dataset fails fast with the offending value named.
fn validate_dataset(dataset: &Dataset, config: &ExplainConfig, work_factor: usize) -> Result<()> {
    let rows = dataset.len();
    let features = dataset.input_dim();
    if rows < 2 {
        return shape_err(format!(
            "explain: need at least 2 rows to permute a column, got {rows}"
        ));
    }
    if rows > MAX_EXPLAIN_ROWS {
        return shape_err(format!(
            "explain: {rows} rows exceeds the limit of {MAX_EXPLAIN_ROWS} rows"
        ));
    }
    if features > MAX_EXPLAIN_FEATURES {
        return shape_err(format!(
            "explain: {features} feature columns exceeds the limit of {MAX_EXPLAIN_FEATURES}"
        ));
    }
    let cells = rows as u64 * features as u64;
    if cells > MAX_EXPLAIN_CELLS as u64 {
        return shape_err(format!(
            "explain: dataset has {cells} cells ({rows} rows x {features} features), \
             limit is {MAX_EXPLAIN_CELLS}"
        ));
    }
    let work = (rows as u64)
        .checked_mul(1 + features as u64 * config.repeats as u64)
        .and_then(|work| work.checked_mul(work_factor.max(1) as u64));
    match work {
        Some(work) if work <= MAX_EXPLAIN_WORK => {}
        _ => {
            // Largest repeats that would fit, for an actionable error.
            let per_repeat = rows as u64 * features as u64 * work_factor.max(1) as u64;
            let budget = MAX_EXPLAIN_WORK.saturating_sub(rows as u64 * work_factor.max(1) as u64);
            let max_repeats = if per_repeat > 0 {
                budget / per_repeat
            } else {
                0
            };
            if max_repeats >= 1 {
                return shape_err(format!(
                    "explain: {rows} rows x {features} features x {} repeats exceeds the \
                     work limit of {MAX_EXPLAIN_WORK} row-predictions; use at most \
                     {max_repeats} repeats or fewer rows",
                    config.repeats
                ));
            }
            return shape_err(format!(
                "explain: {rows} rows x {features} features exceeds the work limit of \
                 {MAX_EXPLAIN_WORK} row-predictions even at 1 repeat; use fewer rows \
                 or features"
            ));
        }
    }
    for (r, row) in dataset.inputs().iter().enumerate() {
        if let Some(c) = row.iter().position(|v| !v.is_finite()) {
            return shape_err(format!(
                "explain: input row {r} column {c} is not finite ({})",
                row[c]
            ));
        }
    }
    for (r, row) in dataset.targets().iter().enumerate() {
        if let Some(c) = row.iter().position(|v| !v.is_finite()) {
            return shape_err(format!(
                "explain: target row {r} column {c} is not finite ({})",
                row[c]
            ));
        }
    }
    Ok(())
}

/// Output width vs. dataset kind: classification needs at least 2
/// class scores and every label below the class count; regression
/// needs one output per target column.
fn check_output_dim(output_dim: usize, dataset: &Dataset) -> Result<()> {
    if dataset.is_classification() {
        if output_dim < 2 {
            return shape_err(format!(
                "explain: classification needs a model with at least 2 outputs, got \
                 {output_dim} (use a regression dataset for single-output models)"
            ));
        }
        if let Some(&label) = dataset.labels().iter().find(|&&label| label >= output_dim) {
            return Err(Error::InvalidLabel {
                label,
                num_classes: output_dim,
            });
        }
    } else if output_dim != dataset.target_dim() {
        return shape_err(format!(
            "explain: model outputs {output_dim} values but the dataset has {} target columns",
            dataset.target_dim()
        ));
    }
    Ok(())
}

/// One output row per input row, uniform non-zero width, all finite.
/// Returns the width. `what` names the pass for the error message.
fn validate_predictions(predictions: &[Vec<f32>], rows: usize, what: &str) -> Result<usize> {
    if predictions.len() != rows {
        return shape_err(format!(
            "explain: predictor returned {} rows for the {what} pass, expected {rows}",
            predictions.len()
        ));
    }
    let width = predictions.first().map_or(0, |row| row.len());
    if width == 0 {
        return shape_err(format!(
            "explain: predictor returned empty output rows for the {what} pass"
        ));
    }
    for (r, row) in predictions.iter().enumerate() {
        if row.len() != width {
            return shape_err(format!(
                "explain: predictor output row {r} of the {what} pass has width {}, \
                 expected {width}",
                row.len()
            ));
        }
        if let Some(c) = row.iter().position(|v| !v.is_finite()) {
            return shape_err(format!(
                "explain: predictor output row {r} column {c} of the {what} pass is not \
                 finite ({}); the model diverged on this data",
                row[c]
            ));
        }
    }
    Ok(width)
}

/// Accuracy (argmax, earliest class wins ties) or RMSE over all
/// target values, accumulated in `f64`. Predictions are already
/// validated finite and shape-matched.
fn metric_of(predictions: &[Vec<f32>], dataset: &Dataset) -> f64 {
    if dataset.is_classification() {
        let mut correct = 0usize;
        for (row, &label) in predictions.iter().zip(dataset.labels()) {
            let mut best = 0usize;
            for (class, &score) in row.iter().enumerate().skip(1) {
                if score > row[best] {
                    best = class;
                }
            }
            if best == label {
                correct += 1;
            }
        }
        correct as f64 / predictions.len() as f64
    } else {
        let mut squared = 0.0f64;
        let mut count = 0usize;
        for (row, target) in predictions.iter().zip(dataset.targets()) {
            for (&predicted, &actual) in row.iter().zip(target) {
                let diff = predicted as f64 - actual as f64;
                squared += diff * diff;
                count += 1;
            }
        }
        (squared / count as f64).sqrt()
    }
}

/// Signed score drop for one permuted repeat: positive means the
/// permuted model did worse, whichever direction the metric runs.
fn drop_of(metric: ExplainMetric, baseline: f64, permuted: f64) -> f64 {
    if metric.higher_is_better() {
        baseline - permuted
    } else {
        permuted - baseline
    }
}

/// Flatten rows, run the MLP in bounded chunks, unflatten outputs.
fn predict_mlp_rows(model: &Mlp, rows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let input_dim = model.input_dim();
    let output_dim = model.output_dim();
    let mut outputs = Vec::with_capacity(rows.len());
    for chunk in rows.chunks(PREDICT_CHUNK) {
        let mut flat = Vec::with_capacity(chunk.len() * input_dim);
        for row in chunk {
            flat.extend_from_slice(row);
        }
        let predicted = model.predict(&flat, chunk.len())?;
        outputs.extend(predicted.chunks_exact(output_dim).map(|row| row.to_vec()));
    }
    Ok(outputs)
}

/// Per-(feature, repeat) shuffle seed: splitmix64 mixing of the run
/// seed with the coordinates, so shuffles are independent of feature
/// order/count and of each other, yet fully deterministic.
fn derive_seed(seed: u64, feature: usize, repeat: usize) -> u64 {
    let mut z = seed
        ^ (feature as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (repeat as u64)
            .wrapping_add(1)
            .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `-0.0` prints and compares awkwardly in reports/JSON; fold it to
/// `0.0` (exact-zero importances are common: constant/ignored columns).
fn normalize_zero(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value
    }
}

fn shape_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::ShapeMismatch(msg.into()))
}

/// JSON string literal with the escapes JSON requires (same rules as
/// the FFI layer's escaper, kept local so this module stands alone).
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

/// Finite `f64` as a JSON number. Plain `Display` never uses an
/// exponent, so a tiny importance would print hundreds of zeros;
/// switch to exponent form outside a readable range.
fn json_number(value: f64) -> String {
    debug_assert!(
        value.is_finite(),
        "explain results are finite by construction"
    );
    if value == 0.0 {
        return "0".to_string();
    }
    let magnitude = value.abs();
    if (1e-4..1e15).contains(&magnitude) {
        trim_number(format!("{value:.10}"))
    } else {
        let text = format!("{value:.6e}"); // e.g. "1.234568e-7"
        match text.split_once('e') {
            Some((mantissa, exponent)) => {
                format!("{}e{exponent}", trim_number(mantissa.to_string()))
            }
            None => text,
        }
    }
}

fn trim_number(mut text: String) -> String {
    if text.contains('.') {
        while text.ends_with('0') {
            text.pop();
        }
        if text.ends_with('.') {
            text.pop();
        }
    }
    if text == "-0" {
        "0".to_string()
    } else {
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derive_seed_is_deterministic_and_distinct() {
        assert_eq!(derive_seed(42, 0, 0), derive_seed(42, 0, 0));
        let seeds: Vec<u64> = (0..4)
            .flat_map(|feature| (0..4).map(move |repeat| derive_seed(42, feature, repeat)))
            .collect();
        let mut unique = seeds.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), seeds.len());
        assert_ne!(derive_seed(42, 0, 0), derive_seed(43, 0, 0));
    }

    #[test]
    fn json_number_formats_finite_values() {
        assert_eq!(json_number(0.0), "0");
        assert_eq!(json_number(-0.0), "0");
        assert_eq!(json_number(1.0), "1");
        assert_eq!(json_number(0.5), "0.5");
        assert_eq!(json_number(-2.25), "-2.25");
        assert_eq!(json_number(1e-7), "1e-7");
        assert_eq!(json_number(1.5e20), "1.5e20");
    }

    #[test]
    fn json_escape_covers_quotes_and_controls() {
        assert_eq!(json_escape("a\"b\\c\nd"), "\"a\\\"b\\\\c\\nd\"");
        assert_eq!(json_escape("\u{1}"), "\"\\u0001\"");
    }

    #[test]
    fn config_validation_names_limits() {
        assert!(ExplainConfig::default().validate().is_ok());
        let err = ExplainConfig::default()
            .with_repeats(0)
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err.contains("repeats"), "{err}");
        let err = ExplainConfig::default()
            .with_repeats(MAX_REPEATS + 1)
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err.contains(&MAX_REPEATS.to_string()), "{err}");
    }
}
