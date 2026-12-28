//! Model evaluation on labelled CSV data ("evaluate") plus feature
//! drift against a reference CSV.
//!
//! Given a trained tabular model and a labelled dataset, this module
//! scores the model once over the dataset and reports the standard
//! held-out metrics, all computed with own std-only code:
//!
//! - **classification**: accuracy, per-class precision / recall / F1
//!   with support, macro and support-weighted averages, the confusion
//!   matrix (counts and row-normalized), log loss, Brier score,
//!   calibration bins with expected calibration error (ECE), ROC AUC
//!   and PR AUC (average precision) — both rank/threshold based with
//!   tied scores grouped, per class one-vs-rest plus their macro
//!   average (for a binary model the macro one-vs-rest ROC AUC
//!   equals the usual binary AUC).
//! - **regression**: MAE / RMSE / R² per output and pooled overall.
//!   R² is `None` (reported `n/a`, JSON `null`) when the actual
//!   values are constant, since it is undefined there — never NaN.
//! - **drift** (optional reference CSV, e.g. the training data):
//!   per-feature reference/eval mean and population std, mean shift
//!   (raw and in reference-std units), and the population stability
//!   index (PSI) over quantile bins of the reference column. The
//!   usual PSI bands (`< 0.1` stable, `< 0.25` moderate, otherwise
//!   significant) are a rule of thumb from credit scoring, **not** a
//!   statistical test; reports label them as heuristic.
//!
//! Entry points, from most to least specific (mirroring
//! [`crate::explain`]):
//!
//! - [`evaluate_model_path`] — a saved model file (MLP GGUF / binary
//!   / JSON, or an ensemble GGUF bundle; dispatched by content, like
//!   the CLI predict path) on CSV text. This is what a CLI
//!   `evaluate --model <file> --data <csv>` wants.
//! - [`evaluate_model_bytes`] — the same from in-memory bytes (GGUF
//!   and JSON; the binary MMT1 format has no in-memory parser in
//!   [`crate::checkpoint`], so binary bytes are a clear error
//!   pointing at [`evaluate_model_path`]).
//! - [`evaluate_model_file`] / [`evaluate_ensemble`] — an already
//!   loaded [`ModelFile`] / [`EnsembleModel`] on CSV text; stored
//!   standardization (and regression target un-standardization) is
//!   applied, exactly the predict path.
//! - [`evaluate_with_predictor`] — any batch predictor closure on a
//!   [`Dataset`]: class scores (logits; softmaxed here) or, with
//!   [`EvaluateConfig::scores_are_probabilities`], class
//!   probabilities for classification, values for regression.
//! - Pure metric functions ([`classification_metrics`],
//!   [`regression_metrics`], [`confusion_matrix`], [`roc_auc`],
//!   [`average_precision`], [`brier_score`], [`brier_score_binary`],
//!   [`calibration_report`], [`population_stability_index`],
//!   [`feature_drift`]) for reuse and known-answer testing.
//!
//! CSV conventions: a header row is required; feature columns are
//! the model's stored feature names (in model order, extra CSV
//! columns ignored) or, when the model stores none, every column
//! except the label/target column(s) in header order. The label
//! column defaults to the model's stored label name (classification)
//! or output name(s) (regression; several targets are a
//! comma-separated `--label a,b` list). Classification labels are
//! matched to model classes **by name** (numeric class ids work when
//! the model classes are `"0"`, `"1"`, …); a CSV class the model
//! does not know is an error, while a model class absent from the
//! CSV is fine (support 0, its ROC/PR AUC `n/a`). A single-class
//! eval set is accepted: accuracy / log loss still compute, ROC
//! AUC is `n/a` because it needs both a positive and a negative
//! example, and PR AUC is 1 by construction for the one present
//! class (flagged in the report notes, not evidence of skill).
//!
//! Conventions worth knowing: precision/recall/F1 use
//! `zero_division = 0` (a class never predicted has precision 0, a
//! class with no support has recall 0) and macro averages include
//! every model class, absent ones included. Log loss clips the true
//! class probability at `1e-15`. The multiclass Brier score is the
//! mean over rows of the summed squared probability error
//! `sum_c (p_c - y_c)^2` (range 0..=2); the binary Brier score
//! reported alongside it for two-class models is the usual
//! `mean (p(positive) - y)^2` (range 0..=1, exactly half the
//! multiclass value, positive = the second class). PR AUC is
//! average precision — the step-function area
//! `sum (R_n - R_{n-1}) * P_n` over distinct score thresholds with
//! tied scores entering together, **not** a trapezoidal area under
//! an interpolated PR curve (which overstates it); its chance
//! baseline is the positive-class prevalence, not 0.5, and it is
//! `n/a` for a class with no positive examples (a class with only
//! positives scores 1 by construction, which says nothing about
//! discrimination). Calibration uses equal-width bins over [0, 1]
//! (default 10, last bin includes 1.0): the headline report is
//! top-label calibration — probability assigned to the predicted
//! class vs how often that prediction is correct — plus a
//! one-vs-rest report per class (for a binary model, the second
//! class's report is the usual positive-class reliability diagram).
//! ECE is the bin-count-weighted mean `|mean predicted - observed
//! frequency|`; empty bins report `n/a` / JSON `null`, never NaN.
//! Calibration numbers are descriptive of this eval set only: bins
//! with few examples are noisy, and ECE moves with the bin count
//! and edges, so small eval sets give unreliable ECE. Work and
//! memory are capped (see [`MAX_EVALUATE_ROWS`] and friends) so a
//! typo'd flag cannot launch
//! an unbounded run.
//!
//! ```rust
//! use mm_ai_train_engine::data::Dataset;
//! use mm_ai_train_engine::evaluate::{evaluate_with_predictor, EvaluateConfig};
//!
//! // Perfect predictor: scores favour the true class of `x0 > 0`.
//! let dataset = Dataset::classification(
//!     vec![vec![-1.0], vec![-2.0], vec![1.0], vec![2.0]],
//!     vec![0, 0, 1, 1],
//! )
//! .unwrap();
//! let report = evaluate_with_predictor(
//!     |rows: &[Vec<f32>]| Ok(rows.iter().map(|r| vec![-r[0], r[0]]).collect()),
//!     &dataset,
//!     &["neg".to_string(), "pos".to_string()],
//!     &["x".to_string()],
//!     &EvaluateConfig::default(),
//! )
//! .unwrap();
//! let metrics = report.classification.unwrap();
//! assert_eq!(metrics.accuracy, 1.0);
//! assert_eq!(metrics.roc_auc_macro_ovr, Some(1.0));
//! ```

use std::path::Path;

use crate::checkpoint::{load_model_any, parse_model_json, ModelFile};
use crate::data::Dataset;
use crate::ensemble::{is_ensemble_gguf, load_ensemble_gguf_bytes, EnsembleModel};
use crate::error::{Error, Result};
use crate::nn::Mlp;

/// Maximum dataset rows accepted for one evaluate run (eval or
/// reference CSV alike).
pub const MAX_EVALUATE_ROWS: usize = 1_000_000;
/// Maximum feature columns accepted for one evaluate run.
pub const MAX_EVALUATE_FEATURES: usize = 4096;
/// Maximum dataset cells (`rows * features`) accepted per CSV.
pub const MAX_EVALUATE_CELLS: usize = 16 * 1024 * 1024;
/// Maximum classes accepted (the confusion matrix is classes²).
pub const MAX_EVALUATE_CLASSES: usize = 1024;
/// Maximum regression outputs accepted.
pub const MAX_EVALUATE_OUTPUTS: usize = 1024;
/// Maximum CSV text size accepted per file (eval or reference).
pub const MAX_EVALUATE_CSV_BYTES: usize = 256 * 1024 * 1024;
/// Default PSI quantile bins (deciles of the reference column).
pub const DEFAULT_PSI_BINS: usize = 10;
/// Maximum PSI bins.
pub const MAX_PSI_BINS: usize = 50;
/// PSI proportions are floored at this value before the log ratio,
/// the standard smoothing so an empty bin stays finite.
pub const PSI_EPSILON: f64 = 1e-4;
/// Log-loss probability clip (sklearn's convention).
pub const LOG_LOSS_EPSILON: f64 = 1e-15;
/// Default calibration bins (equal-width over [0, 1]).
pub const DEFAULT_CALIBRATION_BINS: usize = 10;
/// Maximum calibration bins.
pub const MAX_CALIBRATION_BINS: usize = 50;

/// Rows per predictor call in the model-file / ensemble wrappers,
/// bounding the flat batch handed to the tape (same as explain).
const PREDICT_CHUNK: usize = 4096;

/// Evaluate configuration. `EvaluateConfig::default()` takes the
/// label column from the model, no drift reference, 10 PSI bins, 10
/// calibration bins, and treats predictor scores as logits;
/// override fields as needed,
/// e.g. `EvaluateConfig::default().with_label("label")`.
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluateConfig {
    /// Label column (classification) or comma-separated target
    /// columns (regression) in the eval CSV. `None` uses the model's
    /// stored label/output name(s); for
    /// [`evaluate_with_predictor`] it only labels the report
    /// (default `"label"` / `"target"`).
    pub label: Option<String>,
    /// Reference CSV text (e.g. the training data) for feature
    /// drift: same feature columns as the eval CSV, label column
    /// not required. `None` skips drift.
    pub reference_csv: Option<String>,
    /// PSI quantile bins over each reference column,
    /// 2..=[`MAX_PSI_BINS`] (default [`DEFAULT_PSI_BINS`]).
    pub psi_bins: usize,
    /// Calibration bins: equal-width bins over [0, 1] for the
    /// top-label and per-class one-vs-rest calibration reports,
    /// 2..=[`MAX_CALIBRATION_BINS`] (default
    /// [`DEFAULT_CALIBRATION_BINS`]). Classification only; more bins
    /// need proportionally more eval rows to mean anything.
    pub calibration_bins: usize,
    /// For [`evaluate_with_predictor`] classification only: the
    /// predictor already returns class probabilities instead of
    /// logits/scores. Rows are validated and renormalized. Ignored
    /// by the model entry points, which know their own outputs
    /// (MLP logits, ensemble mean probabilities).
    pub scores_are_probabilities: bool,
}

impl Default for EvaluateConfig {
    fn default() -> Self {
        Self {
            label: None,
            reference_csv: None,
            psi_bins: DEFAULT_PSI_BINS,
            calibration_bins: DEFAULT_CALIBRATION_BINS,
            scores_are_probabilities: false,
        }
    }
}

impl EvaluateConfig {
    /// Set the label/target column(s).
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Set the drift reference CSV text.
    pub fn with_reference_csv(mut self, reference_csv: impl Into<String>) -> Self {
        self.reference_csv = Some(reference_csv.into());
        self
    }

    /// Set the PSI bin count (2..=[`MAX_PSI_BINS`]).
    pub fn with_psi_bins(mut self, psi_bins: usize) -> Self {
        self.psi_bins = psi_bins;
        self
    }

    /// Set the calibration bin count (2..=[`MAX_CALIBRATION_BINS`]).
    pub fn with_calibration_bins(mut self, calibration_bins: usize) -> Self {
        self.calibration_bins = calibration_bins;
        self
    }

    /// Declare predictor outputs to be class probabilities.
    pub fn with_scores_are_probabilities(mut self, yes: bool) -> Self {
        self.scores_are_probabilities = yes;
        self
    }

    /// Check the config-only ranges, with an error naming the
    /// offending value and its limit.
    pub fn validate(&self) -> Result<()> {
        if self.psi_bins < 2 || self.psi_bins > MAX_PSI_BINS {
            return shape_err(format!(
                "evaluate: psi_bins must be in 2..={MAX_PSI_BINS}, got {}",
                self.psi_bins
            ));
        }
        if self.calibration_bins < 2 || self.calibration_bins > MAX_CALIBRATION_BINS {
            return shape_err(format!(
                "evaluate: calibration_bins must be in 2..={MAX_CALIBRATION_BINS}, got {}",
                self.calibration_bins
            ));
        }
        if let Some(label) = &self.label {
            if label.trim().is_empty() {
                return shape_err("evaluate: label column name is empty");
            }
        }
        if let Some(reference) = &self.reference_csv {
            if reference.trim().is_empty() {
                return shape_err("evaluate: reference CSV is empty");
            }
            if reference.len() > MAX_EVALUATE_CSV_BYTES {
                return shape_err(format!(
                    "evaluate: reference CSV is {} bytes (limit {MAX_EVALUATE_CSV_BYTES})",
                    reference.len()
                ));
            }
        }
        Ok(())
    }
}

/// Which task an evaluate run scored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaluateTask {
    Classification,
    Regression,
}

impl EvaluateTask {
    pub fn name(self) -> &'static str {
        match self {
            EvaluateTask::Classification => "classification",
            EvaluateTask::Regression => "regression",
        }
    }
}

/// Precision / recall / F1 for one class (`zero_division = 0`: a
/// class never predicted has precision 0, a class with no support
/// has recall 0, F1 is 0 when precision + recall is 0).
#[derive(Debug, Clone, PartialEq)]
pub struct ClassMetrics {
    pub name: String,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    /// True examples of this class in the eval data.
    pub support: u64,
    /// Examples predicted as this class.
    pub predicted: u64,
}

/// Precision / recall / F1 averaged over classes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetricAverages {
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
}

/// One equal-width calibration bin over `[lower, upper)` (the last
/// bin also includes `upper == 1.0`). `mean_predicted` /
/// `observed_frequency` are `None` for an empty bin — reported
/// `n/a`, JSON `null`, never NaN — because a bin with no examples
/// has no observed frequency to report.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationBin {
    pub lower: f64,
    pub upper: f64,
    /// Examples whose predicted probability fell in this bin.
    pub count: u64,
    /// Mean predicted probability in the bin (`None` if empty).
    pub mean_predicted: Option<f64>,
    /// Fraction of bin examples that were positive / correct
    /// (`None` if empty).
    pub observed_frequency: Option<f64>,
}

/// Calibration of predicted probabilities against observed
/// frequencies over equal-width bins (see [`calibration_report`]).
/// Descriptive of the eval set only: bins with few examples are
/// noisy, and ECE depends on the bin count and edges chosen.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationReport {
    /// Bins in ascending probability order; `bins.len()` is the bin
    /// count requested.
    pub bins: Vec<CalibrationBin>,
    /// Expected calibration error: bin-count-weighted mean of
    /// `|mean_predicted - observed_frequency|` over non-empty bins.
    pub ece: f64,
    /// Largest `|mean_predicted - observed_frequency|` over
    /// non-empty bins. Dominated by the smallest bins; read it
    /// next to the bin counts, not alone.
    pub maximum_calibration_error: f64,
    /// Examples scored (the ECE weighting denominator).
    pub samples: usize,
}

/// Classification metrics over one eval set. All numbers are finite;
/// undefined quantities (AUC without both sides present) are `None`,
/// never NaN.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassificationMetrics {
    pub class_names: Vec<String>,
    pub accuracy: f64,
    /// Mean `-ln p(true class)`, probabilities clipped at
    /// [`LOG_LOSS_EPSILON`]. `None` only from
    /// [`classification_metrics`] without probabilities; model
    /// evaluation always has them.
    pub log_loss: Option<f64>,
    /// Multiclass Brier score: mean over rows of
    /// `sum_c (p_c - y_c)^2`, range 0..=2 (0 is perfect). `None`
    /// only from [`classification_metrics`] without probabilities.
    pub brier_score: Option<f64>,
    /// Binary Brier score `mean (p(positive) - y)^2`, range 0..=1,
    /// present only for two-class models with probabilities
    /// (positive = the second class, index 1). Exactly half of
    /// `brier_score` there; `None` for any other class count.
    pub brier_score_binary: Option<f64>,
    /// Per-class one-vs-rest ROC AUC; `None` for a class with no
    /// positive or no negative example in the eval data.
    pub roc_auc_per_class: Vec<Option<f64>>,
    /// Macro average of the defined per-class AUCs (`None` when no
    /// class has a defined AUC, e.g. a single-class eval set). For
    /// binary models this equals the usual binary ROC AUC.
    pub roc_auc_macro_ovr: Option<f64>,
    /// How many per-class AUCs were defined (the macro denominator).
    pub roc_auc_classes_defined: usize,
    /// Per-class one-vs-rest PR AUC (average precision, tied scores
    /// grouped at one threshold; see [`average_precision`]). `None`
    /// for a class with no positive example in the eval data, or
    /// without probabilities. A class with only positives is
    /// `Some(1.0)` by construction. Chance baseline is the class
    /// prevalence, not 0.5.
    pub pr_auc_per_class: Vec<Option<f64>>,
    /// Macro average of the defined per-class PR AUCs (`None` when
    /// no class has a defined value, e.g. without probabilities).
    pub pr_auc_macro_ovr: Option<f64>,
    /// How many per-class PR AUCs were defined (macro denominator).
    pub pr_auc_classes_defined: usize,
    /// Top-label calibration: probability assigned to the predicted
    /// class vs how often that prediction is correct, over
    /// equal-width bins. `None` only without probabilities.
    pub calibration: Option<CalibrationReport>,
    /// Per-class one-vs-rest calibration (class probability vs
    /// class membership), same binning as `calibration`; entries
    /// are `None` only without probabilities. For a binary model,
    /// entry 1 is the usual positive-class reliability diagram.
    pub calibration_per_class: Vec<Option<CalibrationReport>>,
    pub per_class: Vec<ClassMetrics>,
    /// Unweighted mean over all classes, absent ones included.
    pub macro_avg: MetricAverages,
    /// Support-weighted mean over classes.
    pub weighted_avg: MetricAverages,
    /// `confusion[true][predicted]` counts.
    pub confusion: Vec<Vec<u64>>,
    /// Confusion counts divided by their row (true-class) total;
    /// rows with zero support are all 0.
    pub confusion_row_normalized: Vec<Vec<f64>>,
}

/// MAE / RMSE / R² for one regression output.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputMetrics {
    pub name: String,
    pub mae: f64,
    pub rmse: f64,
    /// `1 - SS_res / SS_tot`; `None` when the actual values are
    /// constant (`SS_tot = 0`), where R² is undefined.
    pub r2: Option<f64>,
    pub mean_actual: f64,
    pub mean_predicted: f64,
}

/// Regression metrics over one eval set: per output, plus pooled
/// overall values over every target value (the pooled R² uses the
/// pooled mean of all actual values).
#[derive(Debug, Clone, PartialEq)]
pub struct RegressionMetrics {
    pub outputs: Vec<OutputMetrics>,
    pub mae: f64,
    pub rmse: f64,
    pub r2: Option<f64>,
}

/// PSI band, by the usual rule-of-thumb thresholds. Heuristic only:
/// PSI has no significance level, and small samples inflate it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriftLevel {
    /// PSI < 0.1: little to no shift (heuristic).
    Stable,
    /// 0.1 <= PSI < 0.25: moderate shift (heuristic).
    Moderate,
    /// PSI >= 0.25: significant shift (heuristic).
    Significant,
}

impl DriftLevel {
    pub fn from_psi(psi: f64) -> Self {
        if psi < 0.1 {
            DriftLevel::Stable
        } else if psi < 0.25 {
            DriftLevel::Moderate
        } else {
            DriftLevel::Significant
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            DriftLevel::Stable => "stable",
            DriftLevel::Moderate => "moderate",
            DriftLevel::Significant => "significant",
        }
    }
}

/// Drift of one feature column, reference vs eval. Standard
/// deviations are population std (divide by n).
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureDrift {
    /// Zero-based column index in model feature order.
    pub index: usize,
    pub name: String,
    pub reference_mean: f64,
    pub reference_std: f64,
    pub eval_mean: f64,
    pub eval_std: f64,
    /// `eval_mean - reference_mean`, raw feature units.
    pub mean_shift: f64,
    /// Mean shift in reference-std units. `None` when the reference
    /// column is constant but the eval mean moved (the shift is
    /// then unbounded in std units); `Some(0.0)` when both are the
    /// same constant.
    pub mean_shift_std_units: Option<f64>,
    /// Population stability index over reference-quantile bins;
    /// 0 for identical distributions, growing with shift.
    pub psi: f64,
    pub level: DriftLevel,
}

/// Feature drift of the eval CSV against a reference CSV, features
/// sorted by PSI descending (ties by column index).
#[derive(Debug, Clone, PartialEq)]
pub struct DriftReport {
    pub reference_rows: usize,
    pub eval_rows: usize,
    /// PSI quantile bins requested (fewer effective bins when the
    /// reference column has repeated quantiles).
    pub bins: usize,
    pub features: Vec<FeatureDrift>,
    /// Largest per-feature PSI (0 when there are no features, which
    /// cannot happen through the evaluate entry points).
    pub max_psi: f64,
}

/// Outcome of one evaluate run: task metrics, optional drift, and
/// honest caveats in `notes` (absent classes, undefined AUC/R², the
/// PSI heuristic, …). Render with [`EvaluateReport::to_text`] for a
/// terminal or [`EvaluateReport::to_json`] for machines.
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluateReport {
    pub task: EvaluateTask,
    /// What was scored, e.g. `"mlp"`, `"ensemble (3 members)"`,
    /// `"mlp (model.gguf)"`, `"predictor"`.
    pub model: String,
    /// Eval rows scored.
    pub rows: usize,
    /// Label/target column name(s) the eval data used.
    pub label_column: String,
    /// Feature names in model order.
    pub feature_names: Vec<String>,
    /// Present iff `task` is classification.
    pub classification: Option<ClassificationMetrics>,
    /// Present iff `task` is regression.
    pub regression: Option<RegressionMetrics>,
    /// Present iff a reference CSV was provided.
    pub drift: Option<DriftReport>,
    /// Caveats a reader should see next to the numbers.
    pub notes: Vec<String>,
}

impl EvaluateReport {
    pub fn is_classification(&self) -> bool {
        matches!(self.task, EvaluateTask::Classification)
    }

    /// Compact JSON rendering for CLI `--json` / FFI consumers.
    /// Undefined metrics are `null`; every number is finite by
    /// construction (non-finite predictions are an error, never a
    /// result). Shape:
    /// `{"task":…,"model":…,"rows":…,"label_column":…,
    /// "feature_names":[…],"classification":{…}|null,
    /// "regression":{…}|null,"drift":{…}|null,"notes":[…]}`.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"task\":");
        out.push_str(&json_escape(self.task.name()));
        out.push_str(",\"model\":");
        out.push_str(&json_escape(&self.model));
        out.push_str(",\"rows\":");
        out.push_str(&self.rows.to_string());
        out.push_str(",\"label_column\":");
        out.push_str(&json_escape(&self.label_column));
        out.push_str(",\"feature_names\":");
        out.push_str(&json_string_array(&self.feature_names));
        out.push_str(",\"classification\":");
        match &self.classification {
            Some(metrics) => out.push_str(&classification_json(metrics)),
            None => out.push_str("null"),
        }
        out.push_str(",\"regression\":");
        match &self.regression {
            Some(metrics) => out.push_str(&regression_json(metrics)),
            None => out.push_str("null"),
        }
        out.push_str(",\"drift\":");
        match &self.drift {
            Some(drift) => out.push_str(&drift_json(drift)),
            None => out.push_str("null"),
        }
        out.push_str(",\"notes\":");
        out.push_str(&json_string_array(&self.notes));
        out.push('}');
        out
    }

    /// Human-readable report for a terminal: headline metrics,
    /// per-class/output table, confusion matrix (counts with row
    /// percentages), drift table when present, and notes. Undefined
    /// metrics print as `n/a` with the reason in the notes.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "evaluate: {} model {}, {} rows, label {:?}, {} features\n",
            self.task.name(),
            self.model,
            self.rows,
            self.label_column,
            self.feature_names.len()
        ));
        if let Some(metrics) = &self.classification {
            out.push_str(&classification_text(metrics));
        }
        if let Some(metrics) = &self.regression {
            out.push_str(&regression_text(metrics));
        }
        if let Some(drift) = &self.drift {
            out.push_str(&drift_text(drift));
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

impl std::fmt::Display for EvaluateReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_text())
    }
}

// ---------------------------------------------------------- entry points

/// Evaluate a saved model file on CSV text, dispatching by content:
/// ensemble GGUF bundle, MLP GGUF, MLP JSON, or MLP binary (the same
/// dispatch as the CLI predict path). Text/image/audio/forecast
/// GGUF architectures are a clear error — evaluate is tabular only.
pub fn evaluate_model_path(
    model_path: impl AsRef<Path>,
    csv_text: &str,
    config: &EvaluateConfig,
) -> Result<EvaluateReport> {
    let model_path = model_path.as_ref();
    let bytes = std::fs::read(model_path)?;
    if is_ensemble_gguf(&bytes) {
        let ensemble = load_ensemble_gguf_bytes(&bytes)?;
        let mut report = evaluate_ensemble(&ensemble, csv_text, config)?;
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
                    "evaluate: {other:?} GGUF model is not a tabular MLP; evaluate \
                     supports mmte-mlp and mmte-ensemble models"
                ));
            }
            None => {
                return shape_err("evaluate: GGUF file has no general.architecture metadata");
            }
        }
    }
    let model = load_model_any(model_path)?;
    let mut report = evaluate_model_file(&model, csv_text, config)?;
    report.model = format!("mlp ({})", model_path.display());
    Ok(report)
}

/// Evaluate a model from in-memory bytes on CSV text: ensemble GGUF
/// bundle, MLP GGUF, or MLP JSON (sniffed by content). Binary MMT1
/// bytes have no in-memory parser in [`crate::checkpoint`]; they
/// are an error pointing at [`evaluate_model_path`].
pub fn evaluate_model_bytes(
    model_bytes: &[u8],
    csv_text: &str,
    config: &EvaluateConfig,
) -> Result<EvaluateReport> {
    if is_ensemble_gguf(model_bytes) {
        let ensemble = load_ensemble_gguf_bytes(model_bytes)?;
        let mut report = evaluate_ensemble(&ensemble, csv_text, config)?;
        report.model = format!("ensemble GGUF bundle ({} members)", ensemble.len());
        return Ok(report);
    }
    if crate::gguf::is_gguf(model_bytes) {
        let file = crate::gguf::parse_gguf_bytes(model_bytes)?;
        return match crate::gguf::architecture(&file) {
            Some("mmte-mlp") => {
                let model = crate::gguf::mlp_from_gguf(&file)?;
                let mut report = evaluate_model_file(&model, csv_text, config)?;
                report.model = "mlp (GGUF)".to_string();
                Ok(report)
            }
            Some(other) => shape_err(format!(
                "evaluate: {other:?} GGUF model is not a tabular MLP; evaluate \
                 supports mmte-mlp and mmte-ensemble models"
            )),
            None => shape_err("evaluate: GGUF file has no general.architecture metadata"),
        };
    }
    if model_bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        let text = std::str::from_utf8(model_bytes)
            .map_err(|_| Error::Checkpoint("evaluate: model JSON is not valid UTF-8".into()))?;
        let model = parse_model_json(text)?;
        let mut report = evaluate_model_file(&model, csv_text, config)?;
        report.model = "mlp (JSON)".to_string();
        return Ok(report);
    }
    if model_bytes.starts_with(b"MMT1") {
        return shape_err(
            "evaluate: binary (MMT1) model bytes cannot be parsed in memory; \
             use evaluate_model_path, or save the model as .gguf/.json",
        );
    }
    shape_err(
        "evaluate: unrecognized model bytes (expected an mmte-mlp or \
         mmte-ensemble GGUF, or model JSON)",
    )
}

/// Evaluate a saved [`ModelFile`] on CSV text: rows are standardized
/// with the model's stored mean/std, run through its MLP, and (for
/// regression) un-standardized with the stored target statistics —
/// exactly the predict path. Feature/label/class names come from
/// the model unless the CSV/config conventions in the module docs
/// say otherwise.
pub fn evaluate_model_file(
    model: &ModelFile,
    csv_text: &str,
    config: &EvaluateConfig,
) -> Result<EvaluateReport> {
    config.validate()?;
    let meta = ModelMeta::from_model_file(model)?;
    let data = resolve_csv(&meta, csv_text, config)?;
    let mlp = model.to_mlp()?;
    let predictions = predict_model_file_rows(model, &mlp, &data.rows)?;
    finish(FinishInput {
        task: meta.task(),
        model: "mlp".to_string(),
        data,
        predictions,
        scores_are_probabilities: false,
        config,
    })
}

/// Evaluate an [`EnsembleModel`] on CSV text, scoring the members'
/// averaged prediction (mean class probabilities for classification,
/// mean outputs for regression — the same values its `predict_batch`
/// returns).
pub fn evaluate_ensemble(
    model: &EnsembleModel,
    csv_text: &str,
    config: &EvaluateConfig,
) -> Result<EvaluateReport> {
    config.validate()?;
    model.validate()?;
    let head = &model.members[0];
    let meta = ModelMeta::from_model_file(head)?;
    let data = resolve_csv(&meta, csv_text, config)?;
    let mut predictions = Vec::with_capacity(data.rows.len());
    for chunk in data.rows.chunks(PREDICT_CHUNK) {
        predictions.extend(model.predict_batch(chunk)?);
    }
    finish(FinishInput {
        task: meta.task(),
        model: format!("ensemble ({} members)", model.len()),
        data,
        predictions,
        // Ensemble classification outputs are already mean
        // probabilities; regression outputs are plain values.
        scores_are_probabilities: meta.classification,
        config,
    })
}

/// Evaluate any batch predictor on a [`Dataset`]: `predict_batch`
/// receives feature rows and must return exactly one output row per
/// input row, all of the same width — class scores/logits for a
/// classification dataset (softmaxed here; set
/// [`EvaluateConfig::scores_are_probabilities`] if it already
/// returns probabilities), predicted values for a regression
/// dataset (width must equal the target dimension). It is called
/// once with the full dataset; chunk internally if it needs bounded
/// batches. Non-finite outputs are an error (the model diverged),
/// never a silently poisoned metric.
///
/// `output_names` are the class names (classification; empty
/// generates `"0"`, `"1"`, …) or output names (regression; empty
/// generates `"output"` / `"output_i"`). `feature_names` labels the
/// report and selects the reference-CSV columns for drift (empty
/// generates `feature_0`, …). Classification dataset labels are
/// class ids into `output_names`.
pub fn evaluate_with_predictor<F>(
    mut predict_batch: F,
    dataset: &Dataset,
    output_names: &[String],
    feature_names: &[String],
    config: &EvaluateConfig,
) -> Result<EvaluateReport>
where
    F: FnMut(&[Vec<f32>]) -> Result<Vec<Vec<f32>>>,
{
    config.validate()?;
    let classification = dataset.is_classification();
    let feature_names = resolve_feature_names(feature_names, dataset.input_dim())?;
    validate_rows(dataset.inputs(), "evaluate dataset")?;
    if classification {
        if let Some(&label) = dataset.labels().iter().max() {
            if label >= MAX_EVALUATE_CLASSES {
                return shape_err(format!(
                    "evaluate: class label {label} exceeds the limit of \
                     {MAX_EVALUATE_CLASSES} classes"
                ));
            }
        }
    } else {
        validate_rows(dataset.targets(), "evaluate targets")?;
        if dataset.target_dim() > MAX_EVALUATE_OUTPUTS {
            return shape_err(format!(
                "evaluate: {} target columns exceeds the limit of \
                 {MAX_EVALUATE_OUTPUTS} outputs",
                dataset.target_dim()
            ));
        }
    }
    let predictions = predict_batch(dataset.inputs())?;
    let label_column = config.label.clone().unwrap_or_else(|| {
        if classification {
            "label".to_string()
        } else {
            "target".to_string()
        }
    });
    let reference_rows = match &config.reference_csv {
        Some(text) => Some(resolve_reference_csv(text, &feature_names)?),
        None => None,
    };
    finish(FinishInput {
        task: if classification {
            EvaluateTask::Classification
        } else {
            EvaluateTask::Regression
        },
        model: "predictor".to_string(),
        data: ResolvedData {
            rows: dataset.inputs().to_vec(),
            labels: if classification {
                Some(dataset.labels().to_vec())
            } else {
                None
            },
            targets: if classification {
                None
            } else {
                Some(dataset.targets().to_vec())
            },
            feature_names,
            label_column,
            output_names: output_names.to_vec(),
            reference_rows,
            notes: Vec::new(),
        },
        predictions,
        scores_are_probabilities: config.scores_are_probabilities,
        config,
    })
}

// ------------------------------------------------------------- CSV input

/// Model metadata the CSV resolution needs, from a [`ModelFile`] or
/// an ensemble's first member (members agree on all of it).
struct ModelMeta {
    classification: bool,
    input_dim: usize,
    output_dim: usize,
    feature_names: Vec<String>,
    label_name: String,
    class_names: Vec<String>,
    output_names: Vec<String>,
}

impl ModelMeta {
    fn from_model_file(model: &ModelFile) -> Result<Self> {
        let input_dim = model.sizes.first().copied().unwrap_or(0);
        let output_dim = model.sizes.last().copied().unwrap_or(0);
        if model.sizes.len() < 2 || input_dim == 0 || output_dim == 0 {
            return shape_err(format!(
                "evaluate: model sizes {:?} are not a usable MLP shape",
                model.sizes
            ));
        }
        if model.classification && output_dim < 2 {
            return shape_err(format!(
                "evaluate: classification model has {output_dim} output(s), need at \
                 least 2 classes"
            ));
        }
        if model.classification && output_dim > MAX_EVALUATE_CLASSES {
            return shape_err(format!(
                "evaluate: model has {output_dim} classes, limit is \
                 {MAX_EVALUATE_CLASSES}"
            ));
        }
        if !model.classification && output_dim > MAX_EVALUATE_OUTPUTS {
            return shape_err(format!(
                "evaluate: model has {output_dim} outputs, limit is \
                 {MAX_EVALUATE_OUTPUTS}"
            ));
        }
        if !model.feature_names.is_empty() && model.feature_names.len() != input_dim {
            return shape_err(format!(
                "evaluate: model stores {} feature names for {input_dim} features",
                model.feature_names.len()
            ));
        }
        if model.classification
            && !model.class_names.is_empty()
            && model.class_names.len() != output_dim
        {
            return shape_err(format!(
                "evaluate: model stores {} class names for {output_dim} classes",
                model.class_names.len()
            ));
        }
        if !model.classification
            && !model.output_names.is_empty()
            && model.output_names.len() != output_dim
        {
            return shape_err(format!(
                "evaluate: model stores {} output names for {output_dim} outputs",
                model.output_names.len()
            ));
        }
        if model.mean.len() != input_dim || model.std.len() != input_dim {
            return shape_err(format!(
                "evaluate: model standardization has mean {} / std {} entries for \
                 {input_dim} features",
                model.mean.len(),
                model.std.len()
            ));
        }
        for (i, (&mean, &std)) in model.mean.iter().zip(&model.std).enumerate() {
            if !mean.is_finite() || !std.is_finite() || std == 0.0 {
                return shape_err(format!(
                    "evaluate: model standardization for feature {i} is mean {mean} / \
                     std {std}, expected finite mean and finite non-zero std"
                ));
            }
        }
        Ok(Self {
            classification: model.classification,
            input_dim,
            output_dim,
            feature_names: model.feature_names.clone(),
            label_name: model.label_name.clone(),
            class_names: model.class_names.clone(),
            output_names: model.output_names.clone(),
        })
    }

    fn task(&self) -> EvaluateTask {
        if self.classification {
            EvaluateTask::Classification
        } else {
            EvaluateTask::Regression
        }
    }
}

/// Eval data resolved against a model (or a predictor dataset):
/// feature rows in model order plus labels or targets.
struct ResolvedData {
    rows: Vec<Vec<f32>>,
    labels: Option<Vec<usize>>,
    targets: Option<Vec<Vec<f32>>>,
    feature_names: Vec<String>,
    label_column: String,
    /// Class names (classification) or output names (regression);
    /// may be empty from the predictor entry point, resolved in
    /// `finish` once the prediction width is known.
    output_names: Vec<String>,
    reference_rows: Option<Vec<Vec<f32>>>,
    notes: Vec<String>,
}

/// Parse eval CSV text against model metadata: feature columns in
/// model order, label/target column(s) from config or the model,
/// classification labels remapped to model class ids by name.
fn resolve_csv(meta: &ModelMeta, csv_text: &str, config: &EvaluateConfig) -> Result<ResolvedData> {
    if csv_text.len() > MAX_EVALUATE_CSV_BYTES {
        return shape_err(format!(
            "evaluate: eval CSV is {} bytes (limit {MAX_EVALUATE_CSV_BYTES})",
            csv_text.len()
        ));
    }
    let records = parse_csv(csv_text)?;
    let (header, body) = split_header(&records, "eval")?;
    check_header(header, "eval")?;

    // Label/target columns.
    let label_columns: Vec<String> = if meta.classification {
        let label = config
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(meta.label_name.trim());
        if label.is_empty() {
            return shape_err(
                "evaluate: no label column given and the model carries no label \
                 name; pass --label <column>",
            );
        }
        vec![label.to_string()]
    } else if let Some(label) = &config.label {
        let columns: Vec<String> = label
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if columns.len() != meta.output_dim {
            return shape_err(format!(
                "evaluate: model has {} output(s) but --label names {} target \
                 column(s) ({label:?}); name one column per output, comma-separated",
                meta.output_dim,
                columns.len()
            ));
        }
        columns
    } else if meta.output_names.len() == meta.output_dim {
        meta.output_names.clone()
    } else if meta.output_dim == 1 && !meta.label_name.trim().is_empty() {
        vec![meta.label_name.trim().to_string()]
    } else {
        return shape_err(format!(
            "evaluate: model has {} output(s) and carries no output names; pass \
             --label <column> (comma-separated for several outputs)",
            meta.output_dim
        ));
    };
    let label_idx: Vec<usize> = label_columns
        .iter()
        .map(|name| column_index(header, name, "label"))
        .collect::<Result<_>>()?;

    // Feature columns: model names in model order, else every
    // non-label column in header order.
    let feature_names: Vec<String> = if !meta.feature_names.is_empty() {
        meta.feature_names.clone()
    } else {
        header
            .iter()
            .filter(|name| !label_columns.contains(name))
            .cloned()
            .collect()
    };
    if feature_names.len() != meta.input_dim {
        return shape_err(format!(
            "evaluate: model expects {} feature(s) but the CSV provides {} \
             ({:?}); header is {header:?}",
            meta.input_dim,
            feature_names.len(),
            feature_names
        ));
    }
    if let Some(shared) = feature_names
        .iter()
        .find(|name| label_columns.contains(name))
    {
        return shape_err(format!(
            "evaluate: column {shared:?} is both a model feature and the \
             label/target column"
        ));
    }
    let feature_idx: Vec<usize> = feature_names
        .iter()
        .map(|name| column_index(header, name, "feature"))
        .collect::<Result<_>>()?;

    check_row_caps(body.len(), feature_names.len(), "eval")?;

    // Class names: model's, or generated ids "0", "1", ….
    let class_names: Vec<String> = if meta.classification {
        if meta.class_names.is_empty() {
            (0..meta.output_dim).map(|i| i.to_string()).collect()
        } else {
            meta.class_names.clone()
        }
    } else {
        Vec::new()
    };

    let mut rows = Vec::with_capacity(body.len());
    let mut labels = Vec::with_capacity(body.len());
    let mut targets = Vec::with_capacity(body.len());
    for (row, record) in body.iter().enumerate() {
        let line = row + 2; // 1-based, header is line 1
        if record.len() != header.len() {
            return shape_err(format!(
                "evaluate: csv line {line}: expected {} fields, got {}",
                header.len(),
                record.len()
            ));
        }
        let mut features = Vec::with_capacity(feature_idx.len());
        for (name, &idx) in feature_names.iter().zip(&feature_idx) {
            features.push(parse_csv_number(&record[idx], line, name)?);
        }
        rows.push(features);
        if meta.classification {
            let raw = record[label_idx[0]].trim();
            if raw.is_empty() {
                return shape_err(format!(
                    "evaluate: csv line {line}: empty value in label column {:?}",
                    label_columns[0]
                ));
            }
            let id = class_names.iter().position(|c| c == raw).ok_or_else(|| {
                Error::ShapeMismatch(format!(
                    "evaluate: csv line {line}: class {raw:?} is not a model class \
                     ({})",
                    class_names.join(", ")
                ))
            })?;
            labels.push(id);
        } else {
            let mut target = Vec::with_capacity(label_idx.len());
            for (name, &idx) in label_columns.iter().zip(&label_idx) {
                target.push(parse_csv_number(&record[idx], line, name)?);
            }
            targets.push(target);
        }
    }

    let mut notes = Vec::new();
    if meta.classification {
        let mut present = vec![false; meta.output_dim];
        for &label in &labels {
            present[label] = true;
        }
        let present_count = present.iter().filter(|&&p| p).count();
        if present_count == 1 {
            let only = &class_names[present.iter().position(|&p| p).unwrap_or(0)];
            notes.push(format!(
                "eval data contains a single class ({only:?}); ROC AUC is n/a \
                 because it needs both a positive and a negative example"
            ));
        } else if present_count < meta.output_dim {
            let absent: Vec<&str> = class_names
                .iter()
                .zip(&present)
                .filter(|(_, &p)| !p)
                .map(|(name, _)| name.as_str())
                .collect();
            notes.push(format!(
                "model class(es) absent from the eval data: {} (support 0; their \
                 per-class ROC/PR AUC is n/a and macro averages include them)",
                absent.join(", ")
            ));
        }
    }

    let reference_rows = match &config.reference_csv {
        Some(text) => Some(resolve_reference_csv(text, &feature_names)?),
        None => None,
    };

    Ok(ResolvedData {
        rows,
        labels: if meta.classification {
            Some(labels)
        } else {
            None
        },
        targets: if meta.classification {
            None
        } else {
            Some(targets)
        },
        feature_names,
        label_column: label_columns.join(","),
        output_names: if meta.classification {
            class_names
        } else if meta.output_names.len() == meta.output_dim {
            meta.output_names.clone()
        } else {
            label_columns.clone()
        },
        reference_rows,
        notes,
    })
}

/// Reference CSV rows in eval feature order (label column not
/// required; extra columns ignored).
fn resolve_reference_csv(text: &str, feature_names: &[String]) -> Result<Vec<Vec<f32>>> {
    let records = parse_csv(text)?;
    let (header, body) = split_header(&records, "reference")?;
    check_header(header, "reference")?;
    let feature_idx: Vec<usize> = feature_names
        .iter()
        .map(|name| column_index(header, name, "reference feature"))
        .collect::<Result<_>>()?;
    check_row_caps(body.len(), feature_names.len(), "reference")?;
    let mut rows = Vec::with_capacity(body.len());
    for (row, record) in body.iter().enumerate() {
        let line = row + 2;
        if record.len() != header.len() {
            return shape_err(format!(
                "evaluate: reference csv line {line}: expected {} fields, got {}",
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
    Ok(rows)
}

fn split_header<'a>(
    records: &'a [Vec<String>],
    what: &str,
) -> Result<(&'a [String], &'a [Vec<String>])> {
    if records.len() < 2 {
        return shape_err(format!(
            "evaluate: {what} CSV needs a header row and at least one data row"
        ));
    }
    Ok((&records[0], &records[1..]))
}

fn check_header(header: &[String], what: &str) -> Result<()> {
    for (i, name) in header.iter().enumerate() {
        if name.trim().is_empty() {
            return shape_err(format!(
                "evaluate: {what} CSV header column {} is empty",
                i + 1
            ));
        }
        if header[..i].contains(name) {
            return shape_err(format!(
                "evaluate: {what} CSV header has duplicate column {name:?}"
            ));
        }
    }
    Ok(())
}

fn column_index(header: &[String], name: &str, what: &str) -> Result<usize> {
    header.iter().position(|h| h == name).ok_or_else(|| {
        Error::ShapeMismatch(format!(
            "evaluate: {what} column {name:?} not found; header is {header:?}"
        ))
    })
}

fn parse_csv_number(value: &str, line: usize, column: &str) -> Result<f32> {
    let parsed: f32 = value.trim().parse().map_err(|_| {
        Error::ShapeMismatch(format!(
            "evaluate: csv line {line}: column {column:?} value {value:?} is not a number"
        ))
    })?;
    if !parsed.is_finite() {
        return shape_err(format!(
            "evaluate: csv line {line}: column {column:?} value {value:?} is not finite"
        ));
    }
    Ok(parsed)
}

fn check_row_caps(rows: usize, features: usize, what: &str) -> Result<()> {
    if rows > MAX_EVALUATE_ROWS {
        return shape_err(format!(
            "evaluate: {what} CSV has {rows} rows, limit is {MAX_EVALUATE_ROWS}"
        ));
    }
    if features > MAX_EVALUATE_FEATURES {
        return shape_err(format!(
            "evaluate: {features} feature columns exceeds the limit of \
             {MAX_EVALUATE_FEATURES}"
        ));
    }
    let cells = rows as u64 * features as u64;
    if cells > MAX_EVALUATE_CELLS as u64 {
        return shape_err(format!(
            "evaluate: {what} data has {cells} cells ({rows} rows x {features} \
             features), limit is {MAX_EVALUATE_CELLS}"
        ));
    }
    Ok(())
}

/// Parse CSV text into records of string fields (header first).
/// Same semantics as [`crate::formats`]: quoted fields with embedded
/// commas/newlines and `""` escapes, CRLF, BOM, empty lines skipped,
/// unquoted fields trimmed. Kept local because evaluate also needs
/// the raw label strings (including a single-class eval set, which
/// the training loaders reject).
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
        return shape_err("evaluate: csv: unterminated quoted field");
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

// ------------------------------------------------------------ core finish

struct FinishInput<'a> {
    task: EvaluateTask,
    model: String,
    data: ResolvedData,
    predictions: Vec<Vec<f32>>,
    scores_are_probabilities: bool,
    config: &'a EvaluateConfig,
}

/// Shared tail of every entry point: validate predictions, compute
/// task metrics and optional drift, assemble the report.
fn finish(input: FinishInput<'_>) -> Result<EvaluateReport> {
    let FinishInput {
        task,
        model,
        data,
        predictions,
        scores_are_probabilities,
        config,
    } = input;
    let rows = data.rows.len();
    let width = validate_predictions(&predictions, rows)?;
    let mut notes = data.notes.clone();

    let (classification, regression) = match task {
        EvaluateTask::Classification => {
            if width < 2 {
                return shape_err(format!(
                    "evaluate: classification needs a model with at least 2 outputs, \
                     got {width} (use a regression dataset for single-output models)"
                ));
            }
            if width > MAX_EVALUATE_CLASSES {
                return shape_err(format!(
                    "evaluate: {width} classes exceeds the limit of \
                     {MAX_EVALUATE_CLASSES}"
                ));
            }
            let labels = data.labels.as_deref().unwrap_or(&[]);
            if labels.len() != rows {
                return shape_err("evaluate: internal label count mismatch");
            }
            if let Some(&label) = labels.iter().find(|&&label| label >= width) {
                return Err(Error::InvalidLabel {
                    label,
                    num_classes: width,
                });
            }
            let class_names = if data.output_names.is_empty() {
                (0..width).map(|i| i.to_string()).collect()
            } else if data.output_names.len() == width {
                data.output_names.clone()
            } else {
                return shape_err(format!(
                    "evaluate: {} class names for a model with {width} classes",
                    data.output_names.len()
                ));
            };
            let probabilities: Vec<Vec<f64>> = predictions
                .iter()
                .map(|row| {
                    if scores_are_probabilities {
                        normalize_probabilities(row)
                    } else {
                        Ok(softmax_f64(row))
                    }
                })
                .collect::<Result<_>>()?;
            let predicted: Vec<usize> = probabilities.iter().map(|row| argmax(row)).collect();
            let metrics = classification_metrics_with_calibration_bins(
                labels,
                &predicted,
                Some(&probabilities),
                &class_names,
                config.calibration_bins,
            )?;
            if metrics.roc_auc_macro_ovr.is_none()
                && !notes.iter().any(|note| note.contains("ROC AUC is n/a"))
            {
                notes.push(
                    "ROC AUC is n/a: no class has both a positive and a negative \
                     example in the eval data"
                        .to_string(),
                );
            }
            let present_classes = metrics
                .per_class
                .iter()
                .filter(|class| class.support > 0)
                .count();
            if present_classes == 1 {
                notes.push(
                    "PR AUC (average precision) is 1 by construction for the only \
                     class present and n/a for the rest; it is not evidence of \
                     discrimination on single-class data, and calibration \
                     observed frequencies are degenerate (every example is the \
                     same class)"
                        .to_string(),
                );
            } else if metrics.pr_auc_classes_defined < metrics.class_names.len()
                && !notes
                    .iter()
                    .any(|note| note.contains("absent from the eval data"))
            {
                notes.push(
                    "PR AUC (average precision) is n/a for class(es) with no \
                     positive example; the macro average covers defined \
                     classes only"
                        .to_string(),
                );
            }
            // Heuristic threshold, labelled as such: below ~100 rows
            // most of the default 10 bins hold a handful of examples.
            if rows < 100 {
                notes.push(format!(
                    "calibration ECE/bins are based on only {rows} rows; bins \
                     with few examples are noisy and ECE is unreliable at this \
                     sample size (descriptive of this eval set only)"
                ));
            }
            (Some(metrics), None)
        }
        EvaluateTask::Regression => {
            let targets = data.targets.as_deref().unwrap_or(&[]);
            if targets.len() != rows {
                return shape_err("evaluate: internal target count mismatch");
            }
            let target_dim = targets.first().map_or(0, |row| row.len());
            if width != target_dim {
                return shape_err(format!(
                    "evaluate: model outputs {width} value(s) but the eval data has \
                     {target_dim} target column(s)"
                ));
            }
            let output_names = if data.output_names.is_empty() {
                if width == 1 {
                    vec!["output".to_string()]
                } else {
                    (0..width).map(|i| format!("output_{i}")).collect()
                }
            } else if data.output_names.len() == width {
                data.output_names.clone()
            } else {
                return shape_err(format!(
                    "evaluate: {} output names for a model with {width} outputs",
                    data.output_names.len()
                ));
            };
            let actual: Vec<Vec<f64>> = targets
                .iter()
                .map(|row| row.iter().map(|&v| v as f64).collect())
                .collect();
            let predicted: Vec<Vec<f64>> = predictions
                .iter()
                .map(|row| row.iter().map(|&v| v as f64).collect())
                .collect();
            let metrics = regression_metrics(&actual, &predicted, &output_names)?;
            for output in &metrics.outputs {
                if output.r2.is_none() {
                    notes.push(format!(
                        "R² is n/a for output {:?}: the actual values are constant, \
                         so R² is undefined",
                        output.name
                    ));
                }
            }
            (None, Some(metrics))
        }
    };

    let drift = match &data.reference_rows {
        Some(reference_rows) => {
            let features = feature_drift(
                reference_rows,
                &data.rows,
                &data.feature_names,
                config.psi_bins,
            )?;
            let max_psi = features.iter().map(|f| f.psi).fold(0.0f64, f64::max);
            notes.push(
                "drift PSI bands (<0.1 stable, <0.25 moderate, >=0.25 significant) \
                 are a rule-of-thumb heuristic, not a statistical test; small \
                 reference/eval samples inflate PSI"
                    .to_string(),
            );
            Some(DriftReport {
                reference_rows: reference_rows.len(),
                eval_rows: rows,
                bins: config.psi_bins,
                features,
                max_psi,
            })
        }
        None => None,
    };

    Ok(EvaluateReport {
        task,
        model,
        rows,
        label_column: data.label_column,
        feature_names: data.feature_names,
        classification,
        regression,
        drift,
        notes,
    })
}

/// Standardize raw rows with the model's stored statistics, run the
/// MLP in bounded chunks, un-standardize regression outputs.
fn predict_model_file_rows(
    model: &ModelFile,
    mlp: &Mlp,
    rows: &[Vec<f32>],
) -> Result<Vec<Vec<f32>>> {
    let input_dim = mlp.input_dim();
    let output_dim = mlp.output_dim();
    let mut outputs = Vec::with_capacity(rows.len());
    for chunk in rows.chunks(PREDICT_CHUNK) {
        let mut flat = Vec::with_capacity(chunk.len() * input_dim);
        for row in chunk {
            flat.extend_from_slice(&model.standardize(row)?);
        }
        let predicted = mlp.predict(&flat, chunk.len())?;
        outputs.extend(
            predicted
                .chunks_exact(output_dim)
                .map(|row| model.display_outputs(row)),
        );
    }
    Ok(outputs)
}

fn resolve_feature_names(names: &[String], input_dim: usize) -> Result<Vec<String>> {
    if names.is_empty() {
        return Ok((0..input_dim).map(|i| format!("feature_{i}")).collect());
    }
    if names.len() != input_dim {
        return shape_err(format!(
            "evaluate: {} feature names for a dataset with {input_dim} columns",
            names.len()
        ));
    }
    for (i, name) in names.iter().enumerate() {
        if name.is_empty() {
            return shape_err(format!("evaluate: feature name {i} is empty"));
        }
    }
    Ok(names.to_vec())
}

/// Dataset-side caps and finiteness for the predictor entry point
/// (CSV entry points check while parsing).
fn validate_rows(rows: &[Vec<f32>], what: &str) -> Result<()> {
    if rows.is_empty() {
        return shape_err(format!("evaluate: {what} is empty"));
    }
    let width = rows[0].len();
    if width == 0 {
        return shape_err(format!("evaluate: {what} rows must be non-empty"));
    }
    if rows.iter().any(|row| row.len() != width) {
        return shape_err(format!("evaluate: {what} has ragged rows"));
    }
    check_row_caps(rows.len(), width, what)?;
    for (r, row) in rows.iter().enumerate() {
        if let Some(c) = row.iter().position(|v| !v.is_finite()) {
            return shape_err(format!(
                "evaluate: {what} row {r} column {c} is not finite ({})",
                row[c]
            ));
        }
    }
    Ok(())
}

/// One output row per input row, uniform non-zero width, all finite.
/// Returns the width.
fn validate_predictions(predictions: &[Vec<f32>], rows: usize) -> Result<usize> {
    if predictions.len() != rows {
        return shape_err(format!(
            "evaluate: predictor returned {} rows, expected {rows}",
            predictions.len()
        ));
    }
    let width = predictions.first().map_or(0, |row| row.len());
    if width == 0 {
        return shape_err("evaluate: predictor returned empty output rows");
    }
    for (r, row) in predictions.iter().enumerate() {
        if row.len() != width {
            return shape_err(format!(
                "evaluate: predictor output row {r} has width {}, expected {width}",
                row.len()
            ));
        }
        if let Some(c) = row.iter().position(|v| !v.is_finite()) {
            return shape_err(format!(
                "evaluate: predictor output row {r} column {c} is not finite ({}); \
                 the model diverged on this data",
                row[c]
            ));
        }
    }
    Ok(width)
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

/// Validate a probability row (finite — checked earlier —,
/// non-negative, positive sum) and renormalize it to sum to 1.
fn normalize_probabilities(row: &[f32]) -> Result<Vec<f64>> {
    let mut probs = Vec::with_capacity(row.len());
    for &value in row {
        if value < 0.0 {
            return shape_err(format!(
                "evaluate: probability {value} is negative; scores_are_probabilities \
                 expects class probabilities in [0, 1]"
            ));
        }
        probs.push(value as f64);
    }
    let sum: f64 = probs.iter().sum();
    if !(sum > 0.0) || !sum.is_finite() {
        return shape_err(
            "evaluate: probability row sums to zero; scores_are_probabilities \
             expects class probabilities",
        );
    }
    for prob in &mut probs {
        *prob /= sum;
    }
    Ok(probs)
}

/// Argmax, earliest class wins ties (same convention as explain).
fn argmax(row: &[f64]) -> usize {
    let mut best = 0usize;
    for (class, &score) in row.iter().enumerate().skip(1) {
        if score > row[best] {
            best = class;
        }
    }
    best
}

// ---------------------------------------------------------- pure metrics

/// Confusion matrix `counts[true][predicted]` for `num_classes`
/// classes. Labels and predictions must be class ids below
/// `num_classes` and equally long.
pub fn confusion_matrix(
    labels: &[usize],
    predicted: &[usize],
    num_classes: usize,
) -> Result<Vec<Vec<u64>>> {
    if num_classes == 0 || num_classes > MAX_EVALUATE_CLASSES {
        return shape_err(format!(
            "evaluate: num_classes must be in 1..={MAX_EVALUATE_CLASSES}, got \
             {num_classes}"
        ));
    }
    if labels.len() != predicted.len() {
        return shape_err(format!(
            "evaluate: {} labels but {} predictions",
            labels.len(),
            predicted.len()
        ));
    }
    let mut counts = vec![vec![0u64; num_classes]; num_classes];
    for (&label, &pred) in labels.iter().zip(predicted) {
        if label >= num_classes {
            return Err(Error::InvalidLabel { label, num_classes });
        }
        if pred >= num_classes {
            return Err(Error::InvalidLabel {
                label: pred,
                num_classes,
            });
        }
        counts[label][pred] += 1;
    }
    Ok(counts)
}

/// Classification metrics from true labels, predicted labels, and
/// optionally class probabilities (one row per example, width =
/// class count; rows are renormalized), with
/// [`DEFAULT_CALIBRATION_BINS`] calibration bins. Without
/// probabilities, log loss, Brier score, ROC/PR AUC and calibration
/// are `None`. `class_names` defines the class set
/// (1..=[`MAX_EVALUATE_CLASSES`]); macro averages include every
/// named class. See the module docs for the zero-division,
/// absent-class, Brier/PR-AUC/calibration conventions.
pub fn classification_metrics(
    labels: &[usize],
    predicted: &[usize],
    probabilities: Option<&[Vec<f64>]>,
    class_names: &[String],
) -> Result<ClassificationMetrics> {
    classification_metrics_with_calibration_bins(
        labels,
        predicted,
        probabilities,
        class_names,
        DEFAULT_CALIBRATION_BINS,
    )
}

/// [`classification_metrics`] with a chosen calibration bin count
/// (2..=[`MAX_CALIBRATION_BINS`], equal-width over [0, 1]).
pub fn classification_metrics_with_calibration_bins(
    labels: &[usize],
    predicted: &[usize],
    probabilities: Option<&[Vec<f64>]>,
    class_names: &[String],
    calibration_bins: usize,
) -> Result<ClassificationMetrics> {
    if calibration_bins < 2 || calibration_bins > MAX_CALIBRATION_BINS {
        return shape_err(format!(
            "evaluate: calibration_bins must be in 2..={MAX_CALIBRATION_BINS}, got \
             {calibration_bins}"
        ));
    }
    let num_classes = class_names.len();
    if labels.is_empty() {
        return shape_err("evaluate: no labels to score");
    }
    let confusion = confusion_matrix(labels, predicted, num_classes)?;
    let rows = labels.len() as f64;
    let correct: u64 = (0..num_classes).map(|c| confusion[c][c]).sum();
    let accuracy = correct as f64 / rows;

    let mut per_class = Vec::with_capacity(num_classes);
    for class in 0..num_classes {
        let tp = confusion[class][class] as f64;
        let support: u64 = confusion[class].iter().sum();
        let predicted_count: u64 = (0..num_classes).map(|r| confusion[r][class]).sum();
        let precision = if predicted_count > 0 {
            tp / predicted_count as f64
        } else {
            0.0
        };
        let recall = if support > 0 {
            tp / support as f64
        } else {
            0.0
        };
        let f1 = if precision + recall > 0.0 {
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        };
        per_class.push(ClassMetrics {
            name: class_names[class].clone(),
            precision,
            recall,
            f1,
            support,
            predicted: predicted_count,
        });
    }
    let macro_avg = MetricAverages {
        precision: per_class.iter().map(|c| c.precision).sum::<f64>() / num_classes as f64,
        recall: per_class.iter().map(|c| c.recall).sum::<f64>() / num_classes as f64,
        f1: per_class.iter().map(|c| c.f1).sum::<f64>() / num_classes as f64,
    };
    let weighted_avg = MetricAverages {
        precision: per_class
            .iter()
            .map(|c| c.precision * c.support as f64)
            .sum::<f64>()
            / rows,
        recall: per_class
            .iter()
            .map(|c| c.recall * c.support as f64)
            .sum::<f64>()
            / rows,
        f1: per_class
            .iter()
            .map(|c| c.f1 * c.support as f64)
            .sum::<f64>()
            / rows,
    };
    let confusion_row_normalized: Vec<Vec<f64>> = confusion
        .iter()
        .map(|row| {
            let total: u64 = row.iter().sum();
            if total == 0 {
                vec![0.0; num_classes]
            } else {
                row.iter()
                    .map(|&count| count as f64 / total as f64)
                    .collect()
            }
        })
        .collect();

    let (
        log_loss,
        brier,
        brier_binary,
        roc_auc_per_class,
        pr_auc_per_class,
        calibration,
        calibration_per_class,
    ) = match probabilities {
        Some(probabilities) => {
            let probs = validate_probabilities(probabilities, labels.len(), num_classes)?;
            let log_loss = probs
                .iter()
                .zip(labels)
                .map(|(row, &label)| -row[label].max(LOG_LOSS_EPSILON).ln())
                .sum::<f64>()
                / rows;
            // Multiclass Brier: mean summed squared probability
            // error; binary form (second class positive) is half.
            let brier = probs
                .iter()
                .zip(labels)
                .map(|(row, &label)| {
                    row.iter()
                        .enumerate()
                        .map(|(class, &prob)| {
                            let target = if class == label { 1.0 } else { 0.0 };
                            (prob - target) * (prob - target)
                        })
                        .sum::<f64>()
                })
                .sum::<f64>()
                / rows;
            let brier_binary = if num_classes == 2 {
                Some(
                    probs
                        .iter()
                        .zip(labels)
                        .map(|(row, &label)| {
                            let target = if label == 1 { 1.0 } else { 0.0 };
                            (row[1] - target) * (row[1] - target)
                        })
                        .sum::<f64>()
                        / rows,
                )
            } else {
                None
            };
            let mut aucs = Vec::with_capacity(num_classes);
            let mut pr_aucs = Vec::with_capacity(num_classes);
            let mut calibrations = Vec::with_capacity(num_classes);
            for class in 0..num_classes {
                let scores: Vec<f64> = probs.iter().map(|row| row[class]).collect();
                let positive: Vec<bool> = labels.iter().map(|&label| label == class).collect();
                aucs.push(roc_auc(&scores, &positive)?);
                pr_aucs.push(average_precision(&scores, &positive)?);
                calibrations.push(Some(calibration_report(
                    &scores,
                    &positive,
                    calibration_bins,
                )?));
            }
            // Top-label calibration: probability of the predicted
            // class vs whether that prediction is correct. (In the
            // evaluate entry points `predicted` is the argmax, so
            // this is the usual confidence calibration.)
            let confidence: Vec<f64> = probs
                .iter()
                .zip(predicted)
                .map(|(row, &pred)| row[pred])
                .collect();
            let correct: Vec<bool> = labels
                .iter()
                .zip(predicted)
                .map(|(&label, &pred)| label == pred)
                .collect();
            let calibration = calibration_report(&confidence, &correct, calibration_bins)?;
            (
                Some(log_loss),
                Some(brier),
                brier_binary,
                aucs,
                pr_aucs,
                Some(calibration),
                calibrations,
            )
        }
        None => (
            None,
            None,
            None,
            vec![None; num_classes],
            vec![None; num_classes],
            None,
            vec![None; num_classes],
        ),
    };
    let defined: Vec<f64> = roc_auc_per_class.iter().filter_map(|&auc| auc).collect();
    let roc_auc_macro_ovr = if defined.is_empty() {
        None
    } else {
        Some(defined.iter().sum::<f64>() / defined.len() as f64)
    };
    let pr_defined: Vec<f64> = pr_auc_per_class.iter().filter_map(|&auc| auc).collect();
    let pr_auc_macro_ovr = if pr_defined.is_empty() {
        None
    } else {
        Some(pr_defined.iter().sum::<f64>() / pr_defined.len() as f64)
    };

    Ok(ClassificationMetrics {
        class_names: class_names.to_vec(),
        accuracy,
        log_loss,
        brier_score: brier,
        brier_score_binary: brier_binary,
        roc_auc_classes_defined: defined.len(),
        roc_auc_per_class,
        roc_auc_macro_ovr,
        pr_auc_classes_defined: pr_defined.len(),
        pr_auc_per_class,
        pr_auc_macro_ovr,
        calibration,
        calibration_per_class,
        per_class,
        macro_avg,
        weighted_avg,
        confusion,
        confusion_row_normalized,
    })
}

/// Probability rows for the pure metrics API: right shape, finite,
/// non-negative, positive sum; renormalized copies come back.
fn validate_probabilities(
    probabilities: &[Vec<f64>],
    rows: usize,
    num_classes: usize,
) -> Result<Vec<Vec<f64>>> {
    if probabilities.len() != rows {
        return shape_err(format!(
            "evaluate: {} probability rows for {rows} labels",
            probabilities.len()
        ));
    }
    let mut out = Vec::with_capacity(rows);
    for (r, row) in probabilities.iter().enumerate() {
        if row.len() != num_classes {
            return shape_err(format!(
                "evaluate: probability row {r} has width {}, expected {num_classes}",
                row.len()
            ));
        }
        for (c, &value) in row.iter().enumerate() {
            if !value.is_finite() || value < 0.0 {
                return shape_err(format!(
                    "evaluate: probability row {r} column {c} is {value}, expected a \
                     finite value in [0, 1]"
                ));
            }
        }
        let sum: f64 = row.iter().sum();
        if !(sum > 0.0) {
            return shape_err(format!("evaluate: probability row {r} sums to zero"));
        }
        out.push(row.iter().map(|&value| value / sum).collect());
    }
    Ok(out)
}

/// Binary ROC AUC by the rank (Mann-Whitney U) method with average
/// ranks for tied scores — own implementation, O(n log n). Scores
/// are any finite ranking values (probabilities or logits; only
/// their order matters). Returns `Ok(None)` when there is no
/// positive or no negative example, where AUC is undefined.
pub fn roc_auc(scores: &[f64], positive: &[bool]) -> Result<Option<f64>> {
    if scores.len() != positive.len() {
        return shape_err(format!(
            "evaluate: {} scores but {} positive flags",
            scores.len(),
            positive.len()
        ));
    }
    if let Some((i, &score)) = scores.iter().enumerate().find(|(_, s)| !s.is_finite()) {
        return shape_err(format!("evaluate: score {i} is not finite ({score})"));
    }
    let n_pos = positive.iter().filter(|&&p| p).count();
    let n_neg = positive.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return Ok(None);
    }
    // Sort by score ascending; equal scores share the average of the
    // 1-based ranks they span, which is exactly the tie handling the
    // Mann-Whitney form needs (a tied pos/neg pair counts 1/2).
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        scores[a]
            .partial_cmp(&scores[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut rank_sum_pos = 0.0f64;
    let mut i = 0usize;
    while i < order.len() {
        let mut j = i + 1;
        while j < order.len() && scores[order[j]] == scores[order[i]] {
            j += 1;
        }
        // Ranks i+1 ..= j (1-based), average = (i + 1 + j) / 2.
        let average_rank = (i + 1 + j) as f64 / 2.0;
        for &index in &order[i..j] {
            if positive[index] {
                rank_sum_pos += average_rank;
            }
        }
        i = j;
    }
    let auc =
        (rank_sum_pos - n_pos as f64 * (n_pos + 1) as f64 / 2.0) / (n_pos as f64 * n_neg as f64);
    Ok(Some(auc))
}

/// PR AUC as average precision: the step-function area
/// `sum (R_n - R_{n-1}) * P_n` over distinct score thresholds in
/// descending order, where `P_n`/`R_n` are precision/recall after
/// every example scoring at least the threshold is counted
/// positive. Tied scores enter together at one threshold — the
/// same tie discipline as [`roc_auc`]'s average ranks — so the
/// result never depends on the order of tied examples. This is
/// sklearn's `average_precision_score`, **not** a trapezoidal area
/// under an interpolated precision-recall curve (interpolation
/// overstates PR AUC). Scores are any finite ranking values.
///
/// Returns `Ok(None)` when there is no positive example, where
/// average precision is undefined. With only positives it is
/// `Some(1.0)` by construction. The chance baseline (all scores
/// tied) is the positive prevalence, not 0.5.
pub fn average_precision(scores: &[f64], positive: &[bool]) -> Result<Option<f64>> {
    if scores.len() != positive.len() {
        return shape_err(format!(
            "evaluate: {} scores but {} positive flags",
            scores.len(),
            positive.len()
        ));
    }
    if let Some((i, &score)) = scores.iter().enumerate().find(|(_, s)| !s.is_finite()) {
        return shape_err(format!("evaluate: score {i} is not finite ({score})"));
    }
    let n_pos = positive.iter().filter(|&&p| p).count();
    if n_pos == 0 {
        return Ok(None);
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let (mut tp, mut fp) = (0u64, 0u64);
    let mut prev_recall = 0.0f64;
    let mut ap = 0.0f64;
    let mut i = 0usize;
    while i < order.len() {
        // One threshold per distinct score: the whole tied group
        // enters before precision/recall are read.
        let mut j = i + 1;
        while j < order.len() && scores[order[j]] == scores[order[i]] {
            j += 1;
        }
        for &index in &order[i..j] {
            if positive[index] {
                tp += 1;
            } else {
                fp += 1;
            }
        }
        let precision = tp as f64 / (tp + fp) as f64;
        let recall = tp as f64 / n_pos as f64;
        ap += (recall - prev_recall) * precision;
        prev_recall = recall;
        i = j;
    }
    Ok(Some(ap))
}

/// Multiclass Brier score: mean over rows of the summed squared
/// probability error `sum_c (p_c - y_c)^2`, range 0..=2 (0 is a
/// perfect confident prediction, 2 a perfectly confident wrong
/// one). Probability rows are validated and renormalized, like
/// [`classification_metrics`]. For the 0..=1 binary form see
/// [`brier_score_binary`].
pub fn brier_score(labels: &[usize], probabilities: &[Vec<f64>]) -> Result<f64> {
    if labels.is_empty() {
        return shape_err("evaluate: no labels to score");
    }
    let num_classes = probabilities.first().map_or(0, |row| row.len());
    if num_classes == 0 {
        return shape_err("evaluate: probability rows must be non-empty");
    }
    if let Some(&label) = labels.iter().find(|&&label| label >= num_classes) {
        return Err(Error::InvalidLabel { label, num_classes });
    }
    let probs = validate_probabilities(probabilities, labels.len(), num_classes)?;
    let total: f64 = probs
        .iter()
        .zip(labels)
        .map(|(row, &label)| {
            row.iter()
                .enumerate()
                .map(|(class, &prob)| {
                    let target = if class == label { 1.0 } else { 0.0 };
                    (prob - target) * (prob - target)
                })
                .sum::<f64>()
        })
        .sum();
    Ok(total / labels.len() as f64)
}

/// Binary Brier score: `mean (p - y)^2` for predicted positive
/// probabilities `scores` (each in [0, 1]) against `positive`
/// flags, range 0..=1. On a two-class probability matrix this is
/// exactly half of [`brier_score`].
pub fn brier_score_binary(scores: &[f64], positive: &[bool]) -> Result<f64> {
    validate_probability_scores(scores, positive)?;
    let total: f64 = scores
        .iter()
        .zip(positive)
        .map(|(&score, &is_positive)| {
            let target = if is_positive { 1.0 } else { 0.0 };
            (score - target) * (score - target)
        })
        .sum();
    Ok(total / scores.len() as f64)
}

/// Calibration bins + ECE for predicted probabilities `scores`
/// (each in [0, 1]) against `positive` flags: `bins` equal-width
/// bins over [0, 1] (`[i/bins, (i+1)/bins)`, the last bin also
/// includes 1.0), each reporting its count, mean predicted
/// probability and observed positive frequency (`None` when
/// empty). ECE is the count-weighted mean absolute gap between
/// the two; see [`CalibrationReport`]. Descriptive only — bins
/// with few examples are noisy and ECE depends on the binning.
pub fn calibration_report(
    scores: &[f64],
    positive: &[bool],
    bins: usize,
) -> Result<CalibrationReport> {
    if bins < 2 || bins > MAX_CALIBRATION_BINS {
        return shape_err(format!(
            "evaluate: calibration bins must be in 2..={MAX_CALIBRATION_BINS}, got {bins}"
        ));
    }
    validate_probability_scores(scores, positive)?;
    let mut counts = vec![0u64; bins];
    let mut predicted_sums = vec![0.0f64; bins];
    let mut positive_counts = vec![0u64; bins];
    for (&score, &is_positive) in scores.iter().zip(positive) {
        // score == 1.0 lands in the last bin, not one past it.
        let bin = ((score * bins as f64) as usize).min(bins - 1);
        counts[bin] += 1;
        predicted_sums[bin] += score;
        if is_positive {
            positive_counts[bin] += 1;
        }
    }
    let samples = scores.len();
    let mut ece = 0.0f64;
    let mut maximum = 0.0f64;
    let mut report_bins = Vec::with_capacity(bins);
    for bin in 0..bins {
        let count = counts[bin];
        let (mean_predicted, observed_frequency) = if count > 0 {
            let mean = predicted_sums[bin] / count as f64;
            let observed = positive_counts[bin] as f64 / count as f64;
            let gap = (mean - observed).abs();
            ece += count as f64 / samples as f64 * gap;
            maximum = maximum.max(gap);
            (Some(mean), Some(observed))
        } else {
            (None, None)
        };
        report_bins.push(CalibrationBin {
            lower: bin as f64 / bins as f64,
            upper: (bin + 1) as f64 / bins as f64,
            count,
            mean_predicted,
            observed_frequency,
        });
    }
    Ok(CalibrationReport {
        bins: report_bins,
        ece,
        maximum_calibration_error: maximum,
        samples,
    })
}

/// Shared validation for the binary probability metrics: equally
/// long, non-empty, every score a finite probability in [0, 1].
fn validate_probability_scores(scores: &[f64], positive: &[bool]) -> Result<()> {
    if scores.len() != positive.len() {
        return shape_err(format!(
            "evaluate: {} scores but {} positive flags",
            scores.len(),
            positive.len()
        ));
    }
    if scores.is_empty() {
        return shape_err("evaluate: no scores to evaluate");
    }
    for (i, &score) in scores.iter().enumerate() {
        if !score.is_finite() || !(0.0..=1.0).contains(&score) {
            return shape_err(format!(
                "evaluate: score {i} is {score}, expected a probability in [0, 1]"
            ));
        }
    }
    Ok(())
}

/// Regression metrics from actual and predicted value rows.
/// `output_names` may be empty (names are generated) or must match
/// the row width. R² is `None` for a constant actual column (and
/// for the pooled value when every actual value is the same).
pub fn regression_metrics(
    actual: &[Vec<f64>],
    predicted: &[Vec<f64>],
    output_names: &[String],
) -> Result<RegressionMetrics> {
    if actual.is_empty() {
        return shape_err("evaluate: no actual values to score");
    }
    if actual.len() != predicted.len() {
        return shape_err(format!(
            "evaluate: {} actual rows but {} predicted rows",
            actual.len(),
            predicted.len()
        ));
    }
    let width = actual[0].len();
    if width == 0 || width > MAX_EVALUATE_OUTPUTS {
        return shape_err(format!(
            "evaluate: output width must be in 1..={MAX_EVALUATE_OUTPUTS}, got {width}"
        ));
    }
    let names: Vec<String> = if output_names.is_empty() {
        if width == 1 {
            vec!["output".to_string()]
        } else {
            (0..width).map(|i| format!("output_{i}")).collect()
        }
    } else if output_names.len() == width {
        output_names.to_vec()
    } else {
        return shape_err(format!(
            "evaluate: {} output names for width {width}",
            output_names.len()
        ));
    };
    for (r, (actual_row, predicted_row)) in actual.iter().zip(predicted).enumerate() {
        if actual_row.len() != width || predicted_row.len() != width {
            return shape_err(format!(
                "evaluate: row {r} has actual width {} / predicted width {}, \
                 expected {width}",
                actual_row.len(),
                predicted_row.len()
            ));
        }
        for (c, (&a, &p)) in actual_row.iter().zip(predicted_row).enumerate() {
            if !a.is_finite() || !p.is_finite() {
                return shape_err(format!(
                    "evaluate: row {r} column {c} is not finite (actual {a}, \
                     predicted {p})"
                ));
            }
        }
    }

    let rows = actual.len() as f64;
    let mut outputs = Vec::with_capacity(width);
    let (mut pooled_abs, mut pooled_sq, mut pooled_count) = (0.0f64, 0.0f64, 0usize);
    let pooled_mean_actual: f64 =
        actual.iter().flat_map(|row| row.iter()).sum::<f64>() / (rows * width as f64);
    let mut pooled_ss_tot = 0.0f64;
    for column in 0..width {
        let mean_actual: f64 = actual.iter().map(|row| row[column]).sum::<f64>() / rows;
        let mean_predicted: f64 = predicted.iter().map(|row| row[column]).sum::<f64>() / rows;
        let (mut abs_sum, mut sq_sum, mut ss_tot) = (0.0f64, 0.0f64, 0.0f64);
        for (actual_row, predicted_row) in actual.iter().zip(predicted) {
            let diff = predicted_row[column] - actual_row[column];
            abs_sum += diff.abs();
            sq_sum += diff * diff;
            let centered = actual_row[column] - mean_actual;
            ss_tot += centered * centered;
            let pooled_centered = actual_row[column] - pooled_mean_actual;
            pooled_ss_tot += pooled_centered * pooled_centered;
        }
        pooled_abs += abs_sum;
        pooled_sq += sq_sum;
        pooled_count += actual.len();
        outputs.push(OutputMetrics {
            name: names[column].clone(),
            mae: abs_sum / rows,
            rmse: (sq_sum / rows).sqrt(),
            r2: if ss_tot > 0.0 {
                Some(1.0 - sq_sum / ss_tot)
            } else {
                None
            },
            mean_actual,
            mean_predicted,
        });
    }
    Ok(RegressionMetrics {
        outputs,
        mae: pooled_abs / pooled_count as f64,
        rmse: (pooled_sq / pooled_count as f64).sqrt(),
        r2: if pooled_ss_tot > 0.0 {
            Some(1.0 - pooled_sq / pooled_ss_tot)
        } else {
            None
        },
    })
}

// ------------------------------------------------------------------ drift

/// Population stability index of `actual` against `reference`:
/// quantile bins (edges from the reference column, duplicates
/// removed), `PSI = sum (a% - r%) * ln(a% / r%)` with proportions
/// floored at [`PSI_EPSILON`]. Identical samples give exactly 0.
/// A constant reference uses a single edge at the constant, so any
/// eval mass away from it scores large, as it should.
pub fn population_stability_index(reference: &[f64], actual: &[f64], bins: usize) -> Result<f64> {
    if bins < 2 || bins > MAX_PSI_BINS {
        return shape_err(format!(
            "evaluate: psi bins must be in 2..={MAX_PSI_BINS}, got {bins}"
        ));
    }
    if reference.is_empty() || actual.is_empty() {
        return shape_err("evaluate: PSI needs non-empty reference and actual samples");
    }
    for (what, sample) in [("reference", reference), ("actual", actual)] {
        if let Some((i, &value)) = sample.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return shape_err(format!(
                "evaluate: {what} value {i} is not finite ({value})"
            ));
        }
    }
    let mut sorted = reference.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut edges: Vec<f64> = Vec::new();
    for i in 1..bins {
        // i-th quantile edge; index arithmetic only, no interpolation,
        // so edges are always observed reference values.
        let index = i * sorted.len() / bins;
        let edge = sorted[index.min(sorted.len() - 1)];
        if edges.last() != Some(&edge) {
            edges.push(edge);
        }
    }
    if edges.is_empty() {
        // Constant reference: one edge at the constant itself.
        edges.push(sorted[0]);
    }
    let bin_of = |value: f64| edges.iter().filter(|&&edge| value > edge).count();
    let mut reference_counts = vec![0u64; edges.len() + 1];
    for &value in reference {
        reference_counts[bin_of(value)] += 1;
    }
    let mut actual_counts = vec![0u64; edges.len() + 1];
    for &value in actual {
        actual_counts[bin_of(value)] += 1;
    }
    let mut psi = 0.0f64;
    for (&reference_count, &actual_count) in reference_counts.iter().zip(&actual_counts) {
        let reference_prop = (reference_count as f64 / reference.len() as f64).max(PSI_EPSILON);
        let actual_prop = (actual_count as f64 / actual.len() as f64).max(PSI_EPSILON);
        psi += (actual_prop - reference_prop) * (actual_prop / reference_prop).ln();
    }
    // PSI is a sum of (a-r)*ln(a/r) terms, each >= 0 mathematically;
    // clamp a possible -0.0 / rounding dust at exactly 0.
    Ok(if psi <= 0.0 { 0.0 } else { psi })
}

/// Per-feature drift of `eval_rows` against `reference_rows` (both
/// raw feature rows in the same column order, `feature_names` one
/// per column), sorted by PSI descending. See [`FeatureDrift`] and
/// the module docs for definitions and the heuristic bands.
pub fn feature_drift(
    reference_rows: &[Vec<f32>],
    eval_rows: &[Vec<f32>],
    feature_names: &[String],
    bins: usize,
) -> Result<Vec<FeatureDrift>> {
    if bins < 2 || bins > MAX_PSI_BINS {
        return shape_err(format!(
            "evaluate: psi bins must be in 2..={MAX_PSI_BINS}, got {bins}"
        ));
    }
    validate_rows(reference_rows, "reference data")?;
    validate_rows(eval_rows, "eval data")?;
    let width = reference_rows[0].len();
    if eval_rows[0].len() != width {
        return shape_err(format!(
            "evaluate: reference data has {width} features but eval data has {}",
            eval_rows[0].len()
        ));
    }
    if feature_names.len() != width {
        return shape_err(format!(
            "evaluate: {} feature names for {width} feature columns",
            feature_names.len()
        ));
    }
    let mut features = Vec::with_capacity(width);
    for column in 0..width {
        let reference: Vec<f64> = reference_rows
            .iter()
            .map(|row| row[column] as f64)
            .collect();
        let eval: Vec<f64> = eval_rows.iter().map(|row| row[column] as f64).collect();
        let (reference_mean, reference_std) = mean_std(&reference);
        let (eval_mean, eval_std) = mean_std(&eval);
        let mean_shift = eval_mean - reference_mean;
        let mean_shift_std_units = if reference_std > 0.0 {
            Some(mean_shift / reference_std)
        } else if mean_shift == 0.0 {
            Some(0.0)
        } else {
            None
        };
        let psi = population_stability_index(&reference, &eval, bins)?;
        features.push(FeatureDrift {
            index: column,
            name: feature_names[column].clone(),
            reference_mean,
            reference_std,
            eval_mean,
            eval_std,
            mean_shift,
            mean_shift_std_units,
            psi,
            level: DriftLevel::from_psi(psi),
        });
    }
    features.sort_by(|a, b| {
        b.psi
            .partial_cmp(&a.psi)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.index.cmp(&b.index))
    });
    Ok(features)
}

/// Mean and population std (divide by n), accumulated in f64.
fn mean_std(values: &[f64]) -> (f64, f64) {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|&value| (value - mean) * (value - mean))
        .sum::<f64>()
        / values.len() as f64;
    (mean, variance.sqrt())
}

// -------------------------------------------------------------- rendering

fn classification_text(metrics: &ClassificationMetrics) -> String {
    let mut out = String::new();
    out.push_str(&format!("accuracy: {:.4}\n", metrics.accuracy));
    match metrics.log_loss {
        Some(log_loss) => out.push_str(&format!("log loss: {log_loss:.4}\n")),
        None => out.push_str("log loss: n/a\n"),
    }
    match metrics.brier_score {
        Some(brier) => out.push_str(&format!(
            "Brier score (multiclass, mean summed squared prob. error, 0..2): {brier:.4}\n"
        )),
        None => out.push_str("Brier score: n/a\n"),
    }
    if let Some(brier_binary) = metrics.brier_score_binary {
        // Binary only; positive class is the second class.
        let positive = metrics.class_names.get(1).map_or("1", String::as_str);
        out.push_str(&format!(
            "Brier score (binary, positive class {positive:?}, 0..1): {brier_binary:.4}\n"
        ));
    }
    match metrics.roc_auc_macro_ovr {
        Some(auc) => out.push_str(&format!(
            "ROC AUC (macro one-vs-rest, {}/{} classes defined): {auc:.4}\n",
            metrics.roc_auc_classes_defined,
            metrics.class_names.len()
        )),
        None => out.push_str("ROC AUC (macro one-vs-rest): n/a\n"),
    }
    match metrics.pr_auc_macro_ovr {
        Some(auc) => out.push_str(&format!(
            "PR AUC (average precision, macro one-vs-rest, {}/{} classes defined; \
             chance baseline = class prevalence): {auc:.4}\n",
            metrics.pr_auc_classes_defined,
            metrics.class_names.len()
        )),
        None => out.push_str("PR AUC (average precision, macro one-vs-rest): n/a\n"),
    }
    match &metrics.calibration {
        Some(calibration) => {
            out.push_str(&format!(
                "calibration ECE (top-label, {} equal-width bins; descriptive, \
                 small bins are noisy): {:.4} (max bin gap {:.4})\n",
                calibration.bins.len(),
                calibration.ece,
                calibration.maximum_calibration_error
            ));
            if metrics.class_names.len() == 2 {
                if let Some(Some(positive_calibration)) = metrics.calibration_per_class.get(1) {
                    let positive = &metrics.class_names[1];
                    out.push_str(&format!(
                        "calibration ECE (positive class {positive:?}, one-vs-rest): \
                         {:.4} (max bin gap {:.4})\n",
                        positive_calibration.ece, positive_calibration.maximum_calibration_error
                    ));
                }
            }
            out.push_str(
                "calibration bins (top-label: predicted-class probability vs \
                 correctness):\n",
            );
            out.push_str(&format!(
                "  {:<14} {:>9} {:>15} {:>19}\n",
                "bin", "count", "mean predicted", "observed frequency"
            ));
            let last = calibration.bins.len() - 1;
            for (i, bin) in calibration.bins.iter().enumerate() {
                let close = if i == last { ']' } else { ')' };
                let range = format!(
                    "[{}, {}{}",
                    trim_number(format!("{:.4}", bin.lower)),
                    trim_number(format!("{:.4}", bin.upper)),
                    close
                );
                let mean = match bin.mean_predicted {
                    Some(mean) => format!("{mean:.4}"),
                    None => "n/a".to_string(),
                };
                let observed = match bin.observed_frequency {
                    Some(observed) => format!("{observed:.4}"),
                    None => "n/a".to_string(),
                };
                out.push_str(&format!(
                    "  {range:<14} {:>9} {mean:>15} {observed:>19}\n",
                    bin.count
                ));
            }
        }
        None => out.push_str("calibration ECE: n/a\n"),
    }
    let name_width = metrics
        .class_names
        .iter()
        .map(|name| display_width(name))
        .max()
        .unwrap_or(0)
        .clamp(12, 24);
    out.push_str("per-class:\n");
    out.push_str(&format!(
        "  {:<width$} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}\n",
        "class",
        "precision",
        "recall",
        "f1",
        "support",
        "predicted",
        "roc_auc",
        "pr_auc",
        "calib_ece",
        width = name_width
    ));
    for (i, class) in metrics.per_class.iter().enumerate() {
        let cell = |value: Option<f64>| match value {
            Some(value) => format!("{value:.4}"),
            None => "n/a".to_string(),
        };
        out.push_str(&format!(
            "  {:<width$} {:>9.4} {:>9.4} {:>9.4} {:>9} {:>9} {:>9} {:>9} {:>9}\n",
            truncate_display(&class.name, name_width),
            class.precision,
            class.recall,
            class.f1,
            class.support,
            class.predicted,
            cell(metrics.roc_auc_per_class.get(i).copied().flatten()),
            cell(metrics.pr_auc_per_class.get(i).copied().flatten()),
            cell(
                metrics
                    .calibration_per_class
                    .get(i)
                    .and_then(|report| report.as_ref())
                    .map(|report| report.ece)
            ),
            width = name_width
        ));
    }
    for (label, averages) in [
        ("macro avg", &metrics.macro_avg),
        ("weighted avg", &metrics.weighted_avg),
    ] {
        out.push_str(&format!(
            "  {:<width$} {:>9.4} {:>9.4} {:>9.4}\n",
            label,
            averages.precision,
            averages.recall,
            averages.f1,
            width = name_width
        ));
    }
    // Confusion matrix: counts with row percentages. Column width
    // fits the widest cell or (truncated) class name.
    let cells: Vec<Vec<String>> = metrics
        .confusion
        .iter()
        .zip(&metrics.confusion_row_normalized)
        .map(|(counts, normalized)| {
            counts
                .iter()
                .zip(normalized)
                .map(|(&count, &share)| format!("{count} ({:.1}%)", share * 100.0))
                .collect()
        })
        .collect();
    let cell_width = cells
        .iter()
        .flat_map(|row| row.iter())
        .map(|cell| cell.len())
        .chain(
            metrics
                .class_names
                .iter()
                .map(|name| display_width(name).min(16)),
        )
        .max()
        .unwrap_or(0);
    out.push_str("confusion matrix (rows = true, cols = predicted; count and row %):\n");
    out.push_str(&format!("  {:<name_width$}", ""));
    for name in &metrics.class_names {
        out.push_str(&format!(
            " {:>cell_width$}",
            truncate_display(name, cell_width)
        ));
    }
    out.push('\n');
    for (row, cells_row) in cells.iter().enumerate() {
        out.push_str(&format!(
            "  {:<name_width$}",
            truncate_display(&metrics.class_names[row], name_width)
        ));
        for cell in cells_row {
            out.push_str(&format!(" {cell:>cell_width$}"));
        }
        out.push('\n');
    }
    out
}

fn regression_text(metrics: &RegressionMetrics) -> String {
    let mut out = String::new();
    let name_width = metrics
        .outputs
        .iter()
        .map(|output| display_width(&output.name))
        .max()
        .unwrap_or(0)
        .clamp(12, 24);
    out.push_str("per-output:\n");
    out.push_str(&format!(
        "  {:<width$} {:>12} {:>12} {:>12} {:>14} {:>14}\n",
        "output",
        "MAE",
        "RMSE",
        "R²",
        "mean actual",
        "mean predicted",
        width = name_width
    ));
    for output in &metrics.outputs {
        let r2 = match output.r2 {
            Some(r2) => format!("{r2:.4}"),
            None => "n/a".to_string(),
        };
        out.push_str(&format!(
            "  {:<width$} {:>12.4} {:>12.4} {:>12} {:>14.4} {:>14.4}\n",
            truncate_display(&output.name, name_width),
            output.mae,
            output.rmse,
            r2,
            output.mean_actual,
            output.mean_predicted,
            width = name_width
        ));
    }
    let pooled_r2 = match metrics.r2 {
        Some(r2) => format!("{r2:.4}"),
        None => "n/a".to_string(),
    };
    out.push_str(&format!(
        "overall (pooled): MAE {:.4}  RMSE {:.4}  R² {}\n",
        metrics.mae, metrics.rmse, pooled_r2
    ));
    out
}

fn drift_text(drift: &DriftReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "feature drift vs reference ({} reference rows, {} eval rows, {} PSI bins; \
         PSI bands are a heuristic rule of thumb):\n",
        drift.reference_rows, drift.eval_rows, drift.bins
    ));
    let name_width = drift
        .features
        .iter()
        .map(|feature| display_width(&feature.name))
        .max()
        .unwrap_or(0)
        .clamp(12, 24);
    out.push_str(&format!(
        "  {:<width$} {:>22} {:>22} {:>12} {:>12} {:>8} {:<11}\n",
        "feature",
        "reference mean+-std",
        "eval mean+-std",
        "mean shift",
        "shift/ref-std",
        "PSI",
        "level",
        width = name_width
    ));
    for feature in &drift.features {
        let shift_units = match feature.mean_shift_std_units {
            Some(units) => format!("{units:+.3}"),
            None => "n/a".to_string(),
        };
        out.push_str(&format!(
            "  {:<width$} {:>22} {:>22} {:>+12.4} {:>12} {:>8.4} {:<11}\n",
            truncate_display(&feature.name, name_width),
            format!(
                "{:.4} +- {:.4}",
                feature.reference_mean, feature.reference_std
            ),
            format!("{:.4} +- {:.4}", feature.eval_mean, feature.eval_std),
            feature.mean_shift,
            shift_units,
            feature.psi,
            feature.level.name(),
            width = name_width
        ));
    }
    out
}

/// Display width in chars (names may be non-ASCII, e.g. Myanmar).
fn display_width(text: &str) -> usize {
    text.chars().count()
}

/// Truncate to `width` chars with a trailing `~` when cut.
fn truncate_display(text: &str, width: usize) -> String {
    if display_width(text) <= width {
        return text.to_string();
    }
    if width == 0 {
        return String::new();
    }
    let mut out: String = text.chars().take(width - 1).collect();
    out.push('~');
    out
}

fn classification_json(metrics: &ClassificationMetrics) -> String {
    let mut out = String::new();
    out.push_str("{\"class_names\":");
    out.push_str(&json_string_array(&metrics.class_names));
    out.push_str(",\"accuracy\":");
    out.push_str(&json_number(metrics.accuracy));
    out.push_str(",\"log_loss\":");
    out.push_str(&json_opt_number(metrics.log_loss));
    out.push_str(",\"brier_score\":");
    out.push_str(&json_opt_number(metrics.brier_score));
    out.push_str(",\"brier_score_binary\":");
    out.push_str(&json_opt_number(metrics.brier_score_binary));
    out.push_str(",\"roc_auc_macro_ovr\":");
    out.push_str(&json_opt_number(metrics.roc_auc_macro_ovr));
    out.push_str(",\"roc_auc_classes_defined\":");
    out.push_str(&metrics.roc_auc_classes_defined.to_string());
    out.push_str(",\"roc_auc_per_class\":[");
    for (i, auc) in metrics.roc_auc_per_class.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_opt_number(*auc));
    }
    out.push_str("],\"pr_auc_macro_ovr\":");
    out.push_str(&json_opt_number(metrics.pr_auc_macro_ovr));
    out.push_str(",\"pr_auc_classes_defined\":");
    out.push_str(&metrics.pr_auc_classes_defined.to_string());
    out.push_str(",\"pr_auc_per_class\":[");
    for (i, auc) in metrics.pr_auc_per_class.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_opt_number(*auc));
    }
    out.push_str("],\"calibration\":");
    match &metrics.calibration {
        Some(calibration) => out.push_str(&calibration_json(
            calibration,
            Some(
                "top-label: predicted-class probability vs correctness; \
                 descriptive of this eval set only, bins with few examples \
                 are noisy and ECE depends on bin count/edges",
            ),
        )),
        None => out.push_str("null"),
    }
    out.push_str(",\"calibration_per_class\":[");
    for (i, calibration) in metrics.calibration_per_class.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match calibration {
            // Basis (one-vs-rest class probability vs membership)
            // is the field name; repeating it per class would bloat
            // many-class reports.
            Some(calibration) => out.push_str(&calibration_json(calibration, None)),
            None => out.push_str("null"),
        }
    }
    out.push_str("],\"per_class\":[");
    for (i, class) in metrics.per_class.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        out.push_str(&json_escape(&class.name));
        out.push_str(",\"precision\":");
        out.push_str(&json_number(class.precision));
        out.push_str(",\"recall\":");
        out.push_str(&json_number(class.recall));
        out.push_str(",\"f1\":");
        out.push_str(&json_number(class.f1));
        out.push_str(",\"support\":");
        out.push_str(&class.support.to_string());
        out.push_str(",\"predicted\":");
        out.push_str(&class.predicted.to_string());
        out.push('}');
    }
    out.push_str("],\"macro_avg\":");
    out.push_str(&averages_json(&metrics.macro_avg));
    out.push_str(",\"weighted_avg\":");
    out.push_str(&averages_json(&metrics.weighted_avg));
    out.push_str(",\"confusion_matrix\":[");
    for (i, row) in metrics.confusion.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('[');
        for (j, count) in row.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&count.to_string());
        }
        out.push(']');
    }
    out.push_str("],\"confusion_row_normalized\":[");
    for (i, row) in metrics.confusion_row_normalized.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('[');
        for (j, share) in row.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&json_number(*share));
        }
        out.push(']');
    }
    out.push_str("]}");
    out
}

/// One calibration report as JSON; empty bins are `null` mean /
/// observed frequency. `basis` (top-label report only) states what
/// the probabilities and outcomes are, with the small-bin caveat.
fn calibration_json(calibration: &CalibrationReport, basis: Option<&str>) -> String {
    let mut out = String::from("{");
    if let Some(basis) = basis {
        out.push_str("\"basis\":");
        out.push_str(&json_escape(basis));
        out.push(',');
    }
    out.push_str("\"samples\":");
    out.push_str(&calibration.samples.to_string());
    out.push_str(",\"ece\":");
    out.push_str(&json_number(calibration.ece));
    out.push_str(",\"maximum_calibration_error\":");
    out.push_str(&json_number(calibration.maximum_calibration_error));
    out.push_str(",\"bins\":[");
    for (i, bin) in calibration.bins.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"lower\":");
        out.push_str(&json_number(bin.lower));
        out.push_str(",\"upper\":");
        out.push_str(&json_number(bin.upper));
        out.push_str(",\"count\":");
        out.push_str(&bin.count.to_string());
        out.push_str(",\"mean_predicted\":");
        out.push_str(&json_opt_number(bin.mean_predicted));
        out.push_str(",\"observed_frequency\":");
        out.push_str(&json_opt_number(bin.observed_frequency));
        out.push('}');
    }
    out.push_str("]}");
    out
}

fn averages_json(averages: &MetricAverages) -> String {
    format!(
        "{{\"precision\":{},\"recall\":{},\"f1\":{}}}",
        json_number(averages.precision),
        json_number(averages.recall),
        json_number(averages.f1)
    )
}

fn regression_json(metrics: &RegressionMetrics) -> String {
    let mut out = String::new();
    out.push_str("{\"outputs\":[");
    for (i, output) in metrics.outputs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        out.push_str(&json_escape(&output.name));
        out.push_str(",\"mae\":");
        out.push_str(&json_number(output.mae));
        out.push_str(",\"rmse\":");
        out.push_str(&json_number(output.rmse));
        out.push_str(",\"r2\":");
        out.push_str(&json_opt_number(output.r2));
        out.push_str(",\"mean_actual\":");
        out.push_str(&json_number(output.mean_actual));
        out.push_str(",\"mean_predicted\":");
        out.push_str(&json_number(output.mean_predicted));
        out.push('}');
    }
    out.push_str("],\"mae\":");
    out.push_str(&json_number(metrics.mae));
    out.push_str(",\"rmse\":");
    out.push_str(&json_number(metrics.rmse));
    out.push_str(",\"r2\":");
    out.push_str(&json_opt_number(metrics.r2));
    out.push('}');
    out
}

fn drift_json(drift: &DriftReport) -> String {
    let mut out = String::new();
    out.push_str("{\"reference_rows\":");
    out.push_str(&drift.reference_rows.to_string());
    out.push_str(",\"eval_rows\":");
    out.push_str(&drift.eval_rows.to_string());
    out.push_str(",\"bins\":");
    out.push_str(&drift.bins.to_string());
    out.push_str(",\"max_psi\":");
    out.push_str(&json_number(drift.max_psi));
    out.push_str(
        ",\"psi_thresholds\":\"heuristic rule of thumb: <0.1 stable, \
         <0.25 moderate, >=0.25 significant (not a statistical test)\"",
    );
    out.push_str(",\"features\":[");
    for (i, feature) in drift.features.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"index\":");
        out.push_str(&feature.index.to_string());
        out.push_str(",\"name\":");
        out.push_str(&json_escape(&feature.name));
        out.push_str(",\"reference_mean\":");
        out.push_str(&json_number(feature.reference_mean));
        out.push_str(",\"reference_std\":");
        out.push_str(&json_number(feature.reference_std));
        out.push_str(",\"eval_mean\":");
        out.push_str(&json_number(feature.eval_mean));
        out.push_str(",\"eval_std\":");
        out.push_str(&json_number(feature.eval_std));
        out.push_str(",\"mean_shift\":");
        out.push_str(&json_number(feature.mean_shift));
        out.push_str(",\"mean_shift_std_units\":");
        out.push_str(&json_opt_number(feature.mean_shift_std_units));
        out.push_str(",\"psi\":");
        out.push_str(&json_number(feature.psi));
        out.push_str(",\"level\":");
        out.push_str(&json_escape(feature.level.name()));
        out.push('}');
    }
    out.push_str("]}");
    out
}

fn shape_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::ShapeMismatch(msg.into()))
}

/// JSON string literal with the escapes JSON requires (same rules as
/// the explain module's escaper, kept local so this module stands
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

fn json_string_array(values: &[String]) -> String {
    let mut out = String::from("[");
    for (i, value) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_escape(value));
    }
    out.push(']');
    out
}

/// Finite `f64` as a JSON number (same formatting as explain).
fn json_number(value: f64) -> String {
    debug_assert!(
        value.is_finite(),
        "evaluate results are finite by construction"
    );
    if value == 0.0 {
        return "0".to_string();
    }
    let magnitude = value.abs();
    if (1e-4..1e15).contains(&magnitude) {
        trim_number(format!("{value:.10}"))
    } else {
        let text = format!("{value:.6e}");
        match text.split_once('e') {
            Some((mantissa, exponent)) => {
                format!("{}e{exponent}", trim_number(mantissa.to_string()))
            }
            None => text,
        }
    }
}

fn json_opt_number(value: Option<f64>) -> String {
    match value {
        Some(value) => json_number(value),
        None => "null".to_string(),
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
    fn roc_auc_ties_and_extremes() {
        // Perfect separation, reversed, all tied.
        assert_eq!(
            roc_auc(&[0.1, 0.2, 0.8, 0.9], &[false, false, true, true]).unwrap(),
            Some(1.0)
        );
        assert_eq!(
            roc_auc(&[0.8, 0.9, 0.1, 0.2], &[false, false, true, true]).unwrap(),
            Some(0.0)
        );
        assert_eq!(
            roc_auc(&[0.5, 0.5, 0.5], &[false, true, true]).unwrap(),
            Some(0.5)
        );
        // Positives {0.5, 0.9}, negatives {0.5, 0.1}: pairs score
        // 1/2 + 1 + 1 + 1 = 3.5 of 4.
        assert_eq!(
            roc_auc(&[0.5, 0.1, 0.5, 0.9], &[false, false, true, true]).unwrap(),
            Some(0.875)
        );
        assert_eq!(roc_auc(&[0.1, 0.2], &[true, true]).unwrap(), None);
        assert!(roc_auc(&[f64::NAN], &[true]).is_err());
        assert!(roc_auc(&[0.1], &[true, false]).is_err());
    }

    #[test]
    fn psi_identical_is_zero_and_shift_is_large() {
        let reference: Vec<f64> = (0..1000).map(|i| i as f64 / 100.0).collect();
        assert_eq!(
            population_stability_index(&reference, &reference, 10).unwrap(),
            0.0
        );
        let shifted: Vec<f64> = reference.iter().map(|v| v + 5.0).collect();
        let psi = population_stability_index(&reference, &shifted, 10).unwrap();
        assert!(psi > 0.25, "shifted PSI {psi}");
        // Constant reference: same constant 0, moved constant large.
        assert_eq!(
            population_stability_index(&[1.0; 50], &[1.0; 50], 10).unwrap(),
            0.0
        );
        let psi = population_stability_index(&[1.0; 50], &[2.0; 50], 10).unwrap();
        assert!(psi > 1.0, "constant-shift PSI {psi}");
        assert!(population_stability_index(&[], &[1.0], 10).is_err());
        assert!(population_stability_index(&[1.0], &[1.0], 1).is_err());
    }

    #[test]
    fn config_validation_names_limits() {
        assert!(EvaluateConfig::default().validate().is_ok());
        let err = EvaluateConfig::default()
            .with_psi_bins(1)
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err.contains("psi_bins"), "{err}");
        assert!(EvaluateConfig::default()
            .with_label("  ")
            .validate()
            .is_err());
    }

    #[test]
    fn csv_parser_matches_formats_semantics() {
        let records = parse_csv("\u{feff}a,b\r\n\"x,y\",\"q\"\"z\"\n\n1, 2 \n").unwrap();
        assert_eq!(
            records,
            vec![
                vec!["a".to_string(), "b".to_string()],
                vec!["x,y".to_string(), "q\"z".to_string()],
                vec!["1".to_string(), "2".to_string()],
            ]
        );
        assert!(parse_csv("a\n\"unterminated").is_err());
    }
}
