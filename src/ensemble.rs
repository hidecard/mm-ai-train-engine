//! Model ensembles (bagging) for tabular MLPs.
//!
//! An [`EnsembleModel`] is a small set of independently trained
//! single-hidden-layer [`Mlp`] members, each stored as a full
//! [`crate::checkpoint::ModelFile`]. Members differ by their seed (weight init
//! + batch shuffling) and, when [`EnsembleConfig::bootstrap`] is on, by
//! a bootstrap resample of the training rows (bagging). Classification
//! resamples are *stratified* — each class is resampled within itself,
//! keeping every class present in every member — while regression
//! resamples draw from all rows. Everything is deterministic for a
//! given [`EnsembleConfig::seed`].
//!
//! Prediction averages the members: mean softmax probability per class
//! for classification, mean (un-standardized) output for regression.
//! Each member applies its own stored standardization, so members with
//! different mean/std or target stats still combine correctly on raw
//! input rows.
//!
//! [`train_ensemble`] trains on the dataset **as given**, exactly like
//! [`crate::tune`]: if the caller standardized features/targets (as the
//! `train` CLI command does), pass the standardized dataset and carry
//! the same statistics in the [`EnsembleTemplate`], so predict applies
//! the identical transform to raw rows.
//!
//! ## GGUF bundle layout
//!
//! [`save_ensemble_gguf`] writes ONE GGUF v3 file (see [`crate::gguf`])
//! with `general.architecture = "mmte-ensemble"`:
//!
//! - shared metadata: `general.name` and `mmte.label_name` (label
//!   name), `mmte.task` (`"classification"` / `"regression"`),
//!   `mmte.ensemble_count`, `mmte.feature_names`, `mmte.class_names`,
//!   `mmte.output_names`;
//! - per-member metadata under `mmte.member{i}.`: `sizes` (u32 array),
//!   `activation`, `standardization.mean` / `.std`,
//!   `target_standardization.mean` / `.std` (f32 arrays),
//!   `final_loss` (f64), `has_final_accuracy` (bool),
//!   `final_accuracy` (f64);
//! - tensors: member `i`'s parameters prefixed `member{i}.`, e.g.
//!   `member0.layer0.weight`, `member1.layer1.bias`, stored as plain
//!   F32 by default so a save/load round-trip is bit-exact (Q8_0 /
//!   Q4_0 re-export is opt-in and lossy).
//!
//! Loading validates the whole bundle: architecture, member count
//! (1..=[`MAX_MEMBERS`]), every metadata field's type, the exact tensor
//! set and shapes each member's `sizes` imply, no extra tensors, finite
//! weights/statistics, and that all members agree on task, input/output
//! dimensions, feature names, label name, class names, and output
//! names. Members may differ in hidden width, activation,
//! standardization, target stats, and final metrics.
//!
//! [`is_ensemble_gguf`] is the cheap dispatch helper for predict: it
//! scans only the GGUF metadata header for
//! `general.architecture = "mmte-ensemble"` without parsing tensors.
//!
//! Serving paths (web bot, Telegram bot, app FFI) should build a
//! [`PreparedEnsemble`] once via [`EnsembleModel::prepare`]: it
//! validates the bundle and builds every member MLP up front, so a
//! request only runs inference. [`ensemble_gguf_bytes_quantized`] /
//! [`requantize_ensemble_gguf_bytes`] re-export a bundle with Q8_0 /
//! Q4_0 member tensors (lossy; see those functions for the honest
//! eligibility rule).

use std::collections::BTreeMap;
use std::path::Path;

use crate::checkpoint::{create_parent_dirs, ModelFile};
use crate::data::Dataset;
use crate::error::{shape_err, Error, Result};
use crate::gguf::{
    parse_gguf_bytes, write_gguf_bytes_quantized, GgufFile, MetaValue, Quantization,
};
use crate::nn::{Activation, Mlp, Param};
use crate::rng::Rng;
use crate::tune::{train_with_params, TrialParams, MAX_BATCH_SIZE, MAX_EPOCHS, MAX_HIDDEN, MAX_LR};

/// Maximum number of ensemble members (training config and GGUF bundle).
pub const MAX_MEMBERS: usize = 16;
/// Maximum total parameter count across all members. Matches the GGUF
/// parser's total-tensor cap, so any bundle this module saves can be
/// loaded back.
pub const MAX_ENSEMBLE_PARAMS: usize = 256 * 1024 * 1024;

/// `general.architecture` value of an ensemble GGUF bundle.
pub const ENSEMBLE_ARCHITECTURE: &str = "mmte-ensemble";

/// Training configuration for [`train_ensemble`]. Every member is a
/// single-hidden-layer MLP `[input_dim, hidden, output_dim]` trained
/// with AdamW, exactly like one [`crate::tune`] trial.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnsembleConfig {
    /// Number of members, 1..=[`MAX_MEMBERS`].
    pub members: usize,
    /// Hidden-layer width of every member, 1..=[`crate::tune::MAX_HIDDEN`].
    pub hidden: usize,
    /// AdamW learning rate, finite and in `(0, crate::tune::MAX_LR]`.
    pub lr: f32,
    /// Epochs per member, 1..=[`crate::tune::MAX_EPOCHS`].
    pub epochs: usize,
    /// Mini-batch size, 1..=[`crate::tune::MAX_BATCH_SIZE`].
    pub batch_size: usize,
    /// Base seed; member `i` derives its init/shuffle/bootstrap seeds
    /// from it, so the whole ensemble is reproducible.
    pub seed: u64,
    /// Train each member on a bootstrap resample (bagging) instead of
    /// the full dataset. Classification resamples are stratified per
    /// class; regression resamples draw from all rows.
    pub bootstrap: bool,
    /// Hidden-layer activation for every member.
    pub activation: Activation,
}

impl Default for EnsembleConfig {
    fn default() -> Self {
        Self {
            members: 5,
            hidden: 32,
            lr: 0.01,
            epochs: 100,
            batch_size: 32,
            seed: 42,
            bootstrap: true,
            activation: Activation::Relu,
        }
    }
}

impl EnsembleConfig {
    /// Check every cap and range, with an error naming the offending
    /// value and its limit. [`train_ensemble`] calls this first.
    pub fn validate(&self) -> Result<()> {
        if self.members == 0 || self.members > MAX_MEMBERS {
            return shape_err(format!(
                "ensemble: members must be in 1..={MAX_MEMBERS}, got {}",
                self.members
            ));
        }
        if self.hidden == 0 || self.hidden > MAX_HIDDEN {
            return shape_err(format!(
                "ensemble: hidden size must be in 1..={MAX_HIDDEN}, got {}",
                self.hidden
            ));
        }
        if !self.lr.is_finite() || self.lr <= 0.0 || self.lr > MAX_LR {
            return shape_err(format!(
                "ensemble: learning rate must be finite and in (0, {MAX_LR}], got {}",
                self.lr
            ));
        }
        if self.epochs == 0 || self.epochs > MAX_EPOCHS {
            return shape_err(format!(
                "ensemble: epochs must be in 1..={MAX_EPOCHS}, got {}",
                self.epochs
            ));
        }
        if self.batch_size == 0 || self.batch_size > MAX_BATCH_SIZE {
            return shape_err(format!(
                "ensemble: batch_size must be in 1..={MAX_BATCH_SIZE}, got {}",
                self.batch_size
            ));
        }
        Ok(())
    }
}

/// Metadata copied into every member [`ModelFile`] by
/// [`train_ensemble`]: names plus the standardization statistics that
/// were applied to the dataset before training.
///
/// Empty fields get defaults: feature names `feature_0…`, class names
/// `"0"`, `"1"`, …, regression output names `output_0…` (a single
/// output is just `"output"`), identity feature standardization
/// (mean 0, std 1), and no target standardization. Non-empty fields
/// must match the dataset's dimensions exactly.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EnsembleTemplate {
    pub feature_names: Vec<String>,
    pub label_name: String,
    /// Classification only; length must equal the class count.
    pub class_names: Vec<String>,
    /// Regression only; length must equal the target dimension.
    pub output_names: Vec<String>,
    /// Per-feature standardization mean (empty = zeros).
    pub mean: Vec<f32>,
    /// Per-feature standardization std (empty = ones; never zero).
    pub std: Vec<f32>,
    /// Regression target standardization (both empty = none).
    pub target_mean: Vec<f32>,
    pub target_std: Vec<f32>,
}

impl EnsembleTemplate {
    /// Take the metadata (names + standardization) from an existing
    /// model file, e.g. one a plain `train` run produced on the same
    /// data setup. Architecture, weights, and metrics are not copied.
    pub fn from_model_file(model: &ModelFile) -> Self {
        Self {
            feature_names: model.feature_names.clone(),
            label_name: model.label_name.clone(),
            class_names: model.class_names.clone(),
            output_names: model.output_names.clone(),
            mean: model.mean.clone(),
            std: model.std.clone(),
            target_mean: model.target_mean.clone(),
            target_std: model.target_std.clone(),
        }
    }
}

/// A trained ensemble: 1..=[`MAX_MEMBERS`] member model files that
/// agree on task, dimensions, and names (see module docs).
///
/// `members` is public for inspection (inspect/CLI rendering), but
/// every operation re-validates, so a hand-assembled or mutated
/// ensemble fails with a clear error instead of predicting garbage.
/// Prefer [`EnsembleModel::new`] to validate at construction time.
#[derive(Debug, Clone)]
pub struct EnsembleModel {
    pub members: Vec<ModelFile>,
}

impl EnsembleModel {
    /// Wrap member model files, validating the whole ensemble.
    pub fn new(members: Vec<ModelFile>) -> Result<Self> {
        let model = Self { members };
        model.validate()?;
        Ok(model)
    }

    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Total parameter count across all members.
    pub fn param_count(&self) -> usize {
        self.members.iter().map(|m| m.param_count()).sum()
    }

    /// `Some(true)` classification / `Some(false)` regression, taken
    /// from the first member; `None` for an (invalid) empty ensemble.
    /// Full agreement across members is checked by [`Self::validate`],
    /// which every predict/save call runs.
    pub fn classification(&self) -> Option<bool> {
        self.members.first().map(|m| m.classification)
    }

    /// Input dimension from the first member, if any.
    pub fn input_dim(&self) -> Option<usize> {
        self.members.first().and_then(|m| m.sizes.first().copied())
    }

    /// Output dimension (class count or target width) from the first
    /// member, if any.
    pub fn output_dim(&self) -> Option<usize> {
        self.members.first().and_then(|m| m.sizes.last().copied())
    }

    /// Check the ensemble invariants: member count in
    /// 1..=[`MAX_MEMBERS`], total params within
    /// [`MAX_ENSEMBLE_PARAMS`], each member a well-formed MLP model
    /// file (sizes, parameter names/shapes, finite weights and
    /// statistics, non-zero stds), and all members agreeing on task,
    /// input/output dimensions, feature names, label name, class
    /// names, and output names.
    pub fn validate(&self) -> Result<()> {
        if self.members.is_empty() || self.members.len() > MAX_MEMBERS {
            return shape_err(format!(
                "ensemble: member count must be in 1..={MAX_MEMBERS}, got {}",
                self.members.len()
            ));
        }
        let mut total_params = 0usize;
        for (i, member) in self.members.iter().enumerate() {
            validate_member(i, member)?;
            total_params = match total_params.checked_add(member.param_count()) {
                Some(n) if n <= MAX_ENSEMBLE_PARAMS => n,
                _ => {
                    return shape_err(format!(
                        "ensemble: total parameters exceed the limit of \
                         {MAX_ENSEMBLE_PARAMS} across {} members",
                        self.members.len()
                    ))
                }
            };
        }
        let first = &self.members[0];
        for (i, member) in self.members.iter().enumerate().skip(1) {
            let mismatch = if member.classification != first.classification {
                Some("task")
            } else if member.sizes.first() != first.sizes.first() {
                Some("input dimension")
            } else if member.sizes.last() != first.sizes.last() {
                Some("output dimension")
            } else if member.feature_names != first.feature_names {
                Some("feature names")
            } else if member.label_name != first.label_name {
                Some("label name")
            } else if member.class_names != first.class_names {
                Some("class names")
            } else if member.output_names != first.output_names {
                Some("output names")
            } else {
                None
            };
            if let Some(what) = mismatch {
                return shape_err(format!(
                    "ensemble: member {i} {what} does not match member 0"
                ));
            }
        }
        Ok(())
    }

    /// Mean softmax class probabilities for one **raw** feature row
    /// (each member standardizes with its own stored mean/std first).
    /// Classification ensembles only.
    pub fn predict_proba(&self, row: &[f32]) -> Result<Vec<f32>> {
        let mut rows = self.predict_rows(&[row.to_vec()], true)?;
        Ok(rows.pop().expect("one row in, one row out"))
    }

    /// [`Self::predict_proba`] for many raw rows.
    pub fn predict_proba_batch(&self, rows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        self.predict_rows(rows, true)
    }

    /// Averaged prediction for one **raw** feature row: mean softmax
    /// class probabilities for classification (same as
    /// [`Self::predict_proba`]), mean un-standardized outputs for
    /// regression.
    pub fn predict(&self, row: &[f32]) -> Result<Vec<f32>> {
        let mut rows = self.predict_rows(&[row.to_vec()], false)?;
        Ok(rows.pop().expect("one row in, one row out"))
    }

    /// [`Self::predict`] for many raw rows.
    pub fn predict_batch(&self, rows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        self.predict_rows(rows, false)
    }

    /// Predicted class index (argmax of the mean probabilities;
    /// earliest class wins a tie). Classification ensembles only.
    pub fn predict_class(&self, row: &[f32]) -> Result<usize> {
        let probs = self.predict_proba(row)?;
        let mut best = 0usize;
        for (class, &prob) in probs.iter().enumerate().skip(1) {
            if prob > probs[best] {
                best = class;
            }
        }
        Ok(best)
    }

    /// Validate once and build every member MLP, for serving paths
    /// that predict many rows (web/Telegram bots, app FFI). The
    /// prepared form predicts identically to this model.
    pub fn prepare(self) -> Result<PreparedEnsemble> {
        PreparedEnsemble::new(self)
    }

    fn predict_rows(&self, rows: &[Vec<f32>], proba_only: bool) -> Result<Vec<Vec<f32>>> {
        self.validate()?;
        let mlps: Vec<Mlp> = self
            .members
            .iter()
            .map(|member| member.to_mlp())
            .collect::<Result<Vec<_>>>()?;
        predict_rows_with(&self.members, &mlps, rows, proba_only)
    }
}

/// An [`EnsembleModel`] validated once with member MLPs built once —
/// the serving form. Names are resolved at construction (empty
/// feature/class/output name lists get the same defaults training
/// uses: `feature_i`, `"0"`, `"1"`, …, `output` / `output_i`), so
/// bot UIs never render an unnamed feature or class.
#[derive(Debug, Clone)]
pub struct PreparedEnsemble {
    model: EnsembleModel,
    mlps: Vec<Mlp>,
    feature_names: Vec<String>,
    class_names: Vec<String>,
    output_names: Vec<String>,
}

impl PreparedEnsemble {
    /// Validate `model` and build its member MLPs.
    pub fn new(model: EnsembleModel) -> Result<Self> {
        model.validate()?;
        let mlps: Vec<Mlp> = model
            .members
            .iter()
            .map(|member| member.to_mlp())
            .collect::<Result<Vec<_>>>()?;
        let first = &model.members[0];
        let input_dim = first.sizes[0];
        let output_dim = *first.sizes.last().expect("validated sizes");
        let feature_names = if first.feature_names.is_empty() {
            (0..input_dim).map(|i| format!("feature_{i}")).collect()
        } else {
            first.feature_names.clone()
        };
        let class_names = if first.classification && first.class_names.is_empty() {
            (0..output_dim).map(|i| i.to_string()).collect()
        } else {
            first.class_names.clone()
        };
        let output_names = if !first.classification && first.output_names.is_empty() {
            if output_dim == 1 {
                vec!["output".to_string()]
            } else {
                (0..output_dim).map(|i| format!("output_{i}")).collect()
            }
        } else {
            first.output_names.clone()
        };
        Ok(Self {
            model,
            mlps,
            feature_names,
            class_names,
            output_names,
        })
    }

    /// The validated ensemble (members, metrics, standardization).
    pub fn model(&self) -> &EnsembleModel {
        &self.model
    }

    pub fn len(&self) -> usize {
        self.model.len()
    }

    pub fn is_empty(&self) -> bool {
        self.model.is_empty()
    }

    /// True for classification, false for regression.
    pub fn classification(&self) -> bool {
        self.model.members[0].classification
    }

    pub fn input_dim(&self) -> usize {
        self.model.members[0].sizes[0]
    }

    pub fn output_dim(&self) -> usize {
        *self.model.members[0].sizes.last().expect("validated sizes")
    }

    pub fn param_count(&self) -> usize {
        self.model.param_count()
    }

    /// Resolved feature names (never empty; see type docs).
    pub fn feature_names(&self) -> &[String] {
        &self.feature_names
    }

    /// Resolved class names; empty for regression.
    pub fn class_names(&self) -> &[String] {
        &self.class_names
    }

    /// Resolved output names; empty for classification.
    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    /// Label name from the bundle (may be empty).
    pub fn label_name(&self) -> &str {
        &self.model.members[0].label_name
    }

    /// Mean softmax class probabilities for one raw row.
    /// Classification ensembles only.
    pub fn predict_proba(&self, row: &[f32]) -> Result<Vec<f32>> {
        let mut rows = predict_rows_with(&self.model.members, &self.mlps, &[row.to_vec()], true)?;
        Ok(rows.pop().expect("one row in, one row out"))
    }

    /// Averaged prediction for one raw row: mean class probabilities
    /// for classification, mean un-standardized outputs for regression.
    pub fn predict(&self, row: &[f32]) -> Result<Vec<f32>> {
        let mut rows = predict_rows_with(&self.model.members, &self.mlps, &[row.to_vec()], false)?;
        Ok(rows.pop().expect("one row in, one row out"))
    }

    /// [`Self::predict`] for many raw rows.
    pub fn predict_batch(&self, rows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        predict_rows_with(&self.model.members, &self.mlps, rows, false)
    }

    /// Predicted class index (argmax of the mean probabilities;
    /// earliest class wins a tie). Classification ensembles only.
    pub fn predict_class(&self, row: &[f32]) -> Result<usize> {
        let probs = self.predict_proba(row)?;
        let mut best = 0usize;
        for (class, &prob) in probs.iter().enumerate().skip(1) {
            if prob > probs[best] {
                best = class;
            }
        }
        Ok(best)
    }
}

/// Shared averaging core. Callers must have validated `members`
/// (count, agreement, finite weights/stats) and built `mlps` from
/// them in order; row shape/finiteness is checked here.
fn predict_rows_with(
    members: &[ModelFile],
    mlps: &[Mlp],
    rows: &[Vec<f32>],
    proba_only: bool,
) -> Result<Vec<Vec<f32>>> {
    let first = &members[0];
    if proba_only && !first.classification {
        return shape_err(
            "ensemble: predict_proba is for classification ensembles; \
                 this is a regression ensemble (use predict)",
        );
    }
    let input_dim = first.sizes[0];
    let output_dim = *first.sizes.last().expect("validated sizes");
    for (r, row) in rows.iter().enumerate() {
        if row.len() != input_dim {
            return shape_err(format!(
                "ensemble: row {r} has {} values, expected {input_dim} features {:?}",
                row.len(),
                first.feature_names
            ));
        }
        if row.iter().any(|v| !v.is_finite()) {
            return shape_err(format!("ensemble: row {r} contains non-finite values"));
        }
    }
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    // Accumulate in f64 so the mean of up to 16 members does not
    // lose precision to f32 rounding at each step.
    let mut sums = vec![vec![0.0f64; output_dim]; rows.len()];
    for (i, (member, mlp)) in members.iter().zip(mlps).enumerate() {
        let standardized: Vec<f32> = rows
            .iter()
            .map(|row| member.standardize(row))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect();
        let outputs = mlp.predict(&standardized, rows.len())?;
        for (r, chunk) in outputs.chunks(output_dim).enumerate() {
            if chunk.iter().any(|v| !v.is_finite()) {
                return shape_err(format!(
                    "ensemble: member {i} produced non-finite output for row {r} \
                         (input magnitude too large for the stored weights?)"
                ));
            }
            let values = if member.classification {
                softmax(chunk)
            } else {
                member.display_outputs(chunk)
            };
            for (sum, value) in sums[r].iter_mut().zip(values) {
                *sum += value as f64;
            }
        }
    }
    let count = members.len() as f64;
    Ok(sums
        .into_iter()
        .map(|row| row.into_iter().map(|v| (v / count) as f32).collect())
        .collect())
}

/// Validate one member model file on its own (cross-member agreement
/// is [`EnsembleModel::validate`]'s job).
fn validate_member(index: usize, member: &ModelFile) -> Result<()> {
    let bad = |msg: String| shape_err(format!("ensemble: member {index}: {msg}"));
    if member.sizes.len() < 2 || member.sizes.contains(&0) {
        return bad(format!(
            "sizes must be at least [input, output] with no zeros, got {:?}",
            member.sizes
        ));
    }
    let input_dim = member.sizes[0];
    let output_dim = *member.sizes.last().expect("sizes non-empty");
    if !member.feature_names.is_empty() && member.feature_names.len() != input_dim {
        return bad(format!(
            "{} feature names for input dimension {input_dim}",
            member.feature_names.len()
        ));
    }
    if member.mean.len() != input_dim || member.std.len() != input_dim {
        return bad(format!(
            "standardization mean/std lengths {}/{} do not match input dimension {input_dim}",
            member.mean.len(),
            member.std.len()
        ));
    }
    if member.mean.iter().any(|v| !v.is_finite())
        || member.std.iter().any(|v| !v.is_finite() || *v == 0.0)
    {
        return bad("standardization mean/std must be finite with non-zero std".into());
    }
    if member.classification {
        if output_dim < 2 {
            return bad(format!(
                "classification output dimension must be at least 2, got {output_dim}"
            ));
        }
        if !member.class_names.is_empty() && member.class_names.len() != output_dim {
            return bad(format!(
                "{} class names for {output_dim} classes",
                member.class_names.len()
            ));
        }
        if !member.output_names.is_empty() {
            return bad("classification member must not carry output names".into());
        }
        if !member.target_mean.is_empty() || !member.target_std.is_empty() {
            return bad("classification member must not carry target standardization".into());
        }
    } else {
        if !member.class_names.is_empty() {
            return bad("regression member must not carry class names".into());
        }
        if !member.output_names.is_empty() && member.output_names.len() != output_dim {
            return bad(format!(
                "{} output names for output dimension {output_dim}",
                member.output_names.len()
            ));
        }
        let target_ok = (member.target_mean.is_empty() && member.target_std.is_empty())
            || (member.target_mean.len() == output_dim && member.target_std.len() == output_dim);
        if !target_ok {
            return bad(format!(
                "target standardization mean/std lengths {}/{} must both be empty or \
                 both match output dimension {output_dim}",
                member.target_mean.len(),
                member.target_std.len()
            ));
        }
        if member.target_mean.iter().any(|v| !v.is_finite())
            || member
                .target_std
                .iter()
                .any(|v| !v.is_finite() || *v == 0.0)
        {
            return bad("target standardization must be finite with non-zero std".into());
        }
    }
    if member.final_loss.is_nan() {
        return bad("final_loss is NaN".into());
    }
    if let Some(accuracy) = member.final_accuracy {
        if !accuracy.is_finite() {
            return bad(format!("final_accuracy {accuracy} is not finite"));
        }
    }
    // Architecture vs parameter names/shapes, exactly as predict uses.
    member.to_mlp().map_err(|e| match e {
        Error::Checkpoint(msg) => Error::ShapeMismatch(format!("ensemble: member {index}: {msg}")),
        other => other,
    })?;
    if member
        .params
        .iter()
        .any(|p| p.data.iter().any(|v| !v.is_finite()))
    {
        return bad("parameters contain non-finite values".into());
    }
    Ok(())
}

/// Numerically stable softmax (logits are finite; checked by caller).
fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|e| e / sum).collect()
}

/// Train an ensemble on `dataset` (already standardized by the caller
/// if `template` carries non-identity statistics — see module docs).
///
/// Member `i` trains with a seed derived from `config.seed` and `i`,
/// on either the full dataset or a bootstrap resample of it
/// ([`EnsembleConfig::bootstrap`]). Each member's `final_loss` is its
/// final-epoch mean training loss; classification members also record
/// `final_accuracy` on the full dataset. A member whose training
/// diverges to a non-finite loss fails the whole call with a clear
/// error rather than shipping a broken member.
pub fn train_ensemble(
    dataset: &Dataset,
    config: &EnsembleConfig,
    template: &EnsembleTemplate,
) -> Result<EnsembleModel> {
    config.validate()?;
    let classification = dataset.is_classification();
    let output_dim = if classification {
        let classes = dataset.labels().iter().max().map(|m| m + 1).unwrap_or(0);
        if classes < 2 {
            return shape_err(format!(
                "ensemble: classification dataset needs at least 2 classes, got {classes}"
            ));
        }
        classes
    } else {
        dataset.target_dim()
    };
    let metadata = resolve_template(template, dataset.input_dim(), output_dim, classification)?;
    let params = TrialParams {
        lr: config.lr,
        hidden: config.hidden,
        epochs: config.epochs,
    };

    let mut members = Vec::with_capacity(config.members);
    for i in 0..config.members {
        let member_seed = config
            .seed
            .wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let member_data;
        let train_set = if config.bootstrap {
            member_data = bootstrap_dataset(dataset, member_seed ^ 0xE55E_0000_0000_0001)?;
            &member_data
        } else {
            dataset
        };
        let (model, final_loss) = train_with_params(
            train_set,
            &params,
            config.batch_size,
            config.activation,
            member_seed,
        )?;
        if !final_loss.is_finite() {
            return shape_err(format!(
                "ensemble: member {i} diverged (non-finite training loss); \
                 lower the learning rate (currently {}) or check the data scaling",
                config.lr
            ));
        }
        let final_accuracy = if classification {
            Some(train_accuracy(&model, dataset)?)
        } else {
            None
        };
        members.push(ModelFile {
            sizes: model.sizes(),
            activation: config.activation,
            classification,
            feature_names: metadata.feature_names.clone(),
            label_name: metadata.label_name.clone(),
            class_names: metadata.class_names.clone(),
            output_names: metadata.output_names.clone(),
            mean: metadata.mean.clone(),
            std: metadata.std.clone(),
            target_mean: metadata.target_mean.clone(),
            target_std: metadata.target_std.clone(),
            final_loss,
            final_accuracy,
            params: model.params().to_vec(),
        });
    }
    EnsembleModel::new(members)
}

/// Fill template defaults and check dimensions against the dataset.
fn resolve_template(
    template: &EnsembleTemplate,
    input_dim: usize,
    output_dim: usize,
    classification: bool,
) -> Result<EnsembleTemplate> {
    let mut out = template.clone();
    if out.feature_names.is_empty() {
        out.feature_names = (0..input_dim).map(|i| format!("feature_{i}")).collect();
    } else if out.feature_names.len() != input_dim {
        return shape_err(format!(
            "ensemble: template has {} feature names for input dimension {input_dim}",
            out.feature_names.len()
        ));
    }
    if classification {
        if !out.output_names.is_empty() {
            return shape_err(
                "ensemble: template output_names are for regression; \
                 classification uses class_names",
            );
        }
        if !out.target_mean.is_empty() || !out.target_std.is_empty() {
            return shape_err("ensemble: template target standardization is for regression only");
        }
        if out.class_names.is_empty() {
            out.class_names = (0..output_dim).map(|i| i.to_string()).collect();
        } else if out.class_names.len() != output_dim {
            return shape_err(format!(
                "ensemble: template has {} class names for {output_dim} classes",
                out.class_names.len()
            ));
        }
    } else {
        if !out.class_names.is_empty() {
            return shape_err(
                "ensemble: template class_names are for classification; \
                 regression uses output_names",
            );
        }
        if out.output_names.is_empty() {
            out.output_names = if output_dim == 1 {
                vec!["output".to_string()]
            } else {
                (0..output_dim).map(|i| format!("output_{i}")).collect()
            };
        } else if out.output_names.len() != output_dim {
            return shape_err(format!(
                "ensemble: template has {} output names for output dimension {output_dim}",
                out.output_names.len()
            ));
        }
        let target_ok = (out.target_mean.is_empty() && out.target_std.is_empty())
            || (out.target_mean.len() == output_dim && out.target_std.len() == output_dim);
        if !target_ok {
            return shape_err(format!(
                "ensemble: template target mean/std lengths {}/{} must both be empty or \
                 both match output dimension {output_dim}",
                out.target_mean.len(),
                out.target_std.len()
            ));
        }
    }
    if out.mean.is_empty() && out.std.is_empty() {
        out.mean = vec![0.0; input_dim];
        out.std = vec![1.0; input_dim];
    } else if out.mean.len() != input_dim || out.std.len() != input_dim {
        return shape_err(format!(
            "ensemble: template mean/std lengths {}/{} must both be empty or \
             both match input dimension {input_dim}",
            out.mean.len(),
            out.std.len()
        ));
    }
    // Finite/non-zero statistics are enforced by EnsembleModel::new
    // via validate_member; nothing else to resolve here.
    Ok(out)
}

/// Bootstrap resample (same row count, drawn with replacement).
/// Classification is stratified per class so no member loses a class
/// (which would also shrink its output dimension); regression draws
/// from all rows. Deterministic for a given seed.
fn bootstrap_dataset(dataset: &Dataset, seed: u64) -> Result<Dataset> {
    let mut rng = Rng::new(seed);
    let mut idx: Vec<usize> = Vec::with_capacity(dataset.len());
    if dataset.is_classification() {
        let classes = dataset.labels().iter().max().map(|m| m + 1).unwrap_or(0);
        for class in 0..classes {
            let rows: Vec<usize> = dataset
                .labels()
                .iter()
                .enumerate()
                .filter(|(_, &label)| label == class)
                .map(|(i, _)| i)
                .collect();
            for _ in 0..rows.len() {
                idx.push(rows[rng.below(rows.len())]);
            }
        }
    } else {
        for _ in 0..dataset.len() {
            idx.push(rng.below(dataset.len()));
        }
    }
    let inputs: Vec<Vec<f32>> = idx.iter().map(|&i| dataset.inputs()[i].clone()).collect();
    if dataset.is_classification() {
        let labels: Vec<usize> = idx.iter().map(|&i| dataset.labels()[i]).collect();
        Dataset::classification(inputs, labels)
    } else {
        let targets: Vec<Vec<f32>> = idx.iter().map(|&i| dataset.targets()[i].clone()).collect();
        Dataset::regression(inputs, targets)
    }
}

/// Argmax accuracy of one member on the full (standardized) dataset.
/// NaN logits never win the comparison, so a diverged member scores
/// as wrong instead of panicking — though `train_ensemble` rejects
/// non-finite loss before reaching here.
fn train_accuracy(model: &Mlp, dataset: &Dataset) -> Result<f64> {
    let flat: Vec<f32> = dataset.inputs().iter().flatten().copied().collect();
    let outputs = model.predict(&flat, dataset.len())?;
    let out_dim = model.output_dim();
    let mut correct = 0usize;
    for (i, &label) in dataset.labels().iter().enumerate() {
        let row = &outputs[i * out_dim..(i + 1) * out_dim];
        let mut predicted = 0usize;
        let mut best = f32::NEG_INFINITY;
        for (class, &logit) in row.iter().enumerate() {
            if logit > best {
                best = logit;
                predicted = class;
            }
        }
        if predicted == label {
            correct += 1;
        }
    }
    Ok(correct as f64 / dataset.len() as f64)
}

// ------------------------------------------------------- GGUF bundle I/O

fn bundle_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Checkpoint(format!("ensemble gguf: {}", msg.into())))
}

/// Result of [`ensemble_gguf_export`]: the bundle bytes plus honest
/// counts of what quantization actually did, so a caller can report
/// "Q8_0, 6 of 12 tensors quantized" — or warn that no tensor was
/// eligible and the bundle stayed F32 — instead of claiming a
/// quantized export that did not happen.
#[derive(Debug, Clone)]
pub struct EnsembleGgufExport {
    pub bytes: Vec<u8>,
    /// Quantization requested for this export.
    pub quantization: Quantization,
    pub members: usize,
    /// Total member parameter tensors in the bundle.
    pub total_tensors: usize,
    /// Tensors actually stored quantized (0 for F32, and 0 when no
    /// tensor was eligible — see [`ensemble_gguf_bytes_quantized`]).
    pub quantized_tensors: usize,
    pub params: usize,
}

/// Serialize an ensemble as one GGUF bundle (layout in module docs).
/// Plain F32 tensors and f32/f64 metadata, so loading the bytes back
/// reconstructs every member exactly.
pub fn ensemble_gguf_bytes(model: &EnsembleModel) -> Result<Vec<u8>> {
    ensemble_gguf_bytes_quantized(model, Quantization::F32)
}

/// Serialize an ensemble GGUF bundle with member tensors quantized
/// as `quant` ([`Quantization::Q8_0`] / [`Quantization::Q4_0`];
/// F32 is [`ensemble_gguf_bytes`]).
///
/// Honest eligibility, same rule as every other GGUF writer in this
/// engine: only tensors whose element count is a multiple of 32
/// (and at least 32) can be stored as Q8_0/Q4_0 blocks; biases and
/// small weights stay F32. If no tensor is eligible the result is a
/// plain F32 bundle with no `mmte.quantization` metadata — use
/// [`ensemble_gguf_export`] when the caller must know. Quantization
/// is lossy: loading dequantizes transparently, so predictions move
/// slightly (Q4_0 more than Q8_0); metadata/standardization stay
/// exact. The bundle still loads through
/// [`load_ensemble_gguf_bytes`] and predicts as an ensemble.
pub fn ensemble_gguf_bytes_quantized(
    model: &EnsembleModel,
    quant: Quantization,
) -> Result<Vec<u8>> {
    Ok(ensemble_gguf_export(model, quant)?.bytes)
}

/// [`ensemble_gguf_bytes_quantized`] plus the export report
/// (member/tensor/quantized counts) for CLI/app reporting.
pub fn ensemble_gguf_export(
    model: &EnsembleModel,
    quant: Quantization,
) -> Result<EnsembleGgufExport> {
    model.validate()?;
    let first = &model.members[0];
    let mut metadata: Vec<(String, MetaValue)> = vec![
        (
            "general.architecture".into(),
            MetaValue::Str(ENSEMBLE_ARCHITECTURE.into()),
        ),
        (
            "general.name".into(),
            MetaValue::Str(first.label_name.clone()),
        ),
        (
            "mmte.task".into(),
            MetaValue::Str(
                if first.classification {
                    "classification"
                } else {
                    "regression"
                }
                .into(),
            ),
        ),
        (
            "mmte.ensemble_count".into(),
            MetaValue::U32(model.members.len() as u32),
        ),
        (
            "mmte.feature_names".into(),
            MetaValue::ArrayStr(first.feature_names.clone()),
        ),
        (
            "mmte.label_name".into(),
            MetaValue::Str(first.label_name.clone()),
        ),
        (
            "mmte.class_names".into(),
            MetaValue::ArrayStr(first.class_names.clone()),
        ),
        (
            "mmte.output_names".into(),
            MetaValue::ArrayStr(first.output_names.clone()),
        ),
    ];
    let mut tensors: Vec<Param> = Vec::new();
    for (i, member) in model.members.iter().enumerate() {
        let prefix = format!("mmte.member{i}");
        let mut sizes = Vec::with_capacity(member.sizes.len());
        for &size in &member.sizes {
            sizes.push(u32::try_from(size).map_err(|_| {
                Error::Checkpoint(format!(
                    "ensemble gguf: member {i} size {size} does not fit u32 metadata"
                ))
            })?);
        }
        metadata.push((format!("{prefix}.sizes"), MetaValue::ArrayU32(sizes)));
        metadata.push((
            format!("{prefix}.activation"),
            MetaValue::Str(member.activation.name().into()),
        ));
        metadata.push((
            format!("{prefix}.standardization.mean"),
            MetaValue::ArrayF32(member.mean.clone()),
        ));
        metadata.push((
            format!("{prefix}.standardization.std"),
            MetaValue::ArrayF32(member.std.clone()),
        ));
        metadata.push((
            format!("{prefix}.target_standardization.mean"),
            MetaValue::ArrayF32(member.target_mean.clone()),
        ));
        metadata.push((
            format!("{prefix}.target_standardization.std"),
            MetaValue::ArrayF32(member.target_std.clone()),
        ));
        metadata.push((
            format!("{prefix}.final_loss"),
            MetaValue::F64(member.final_loss),
        ));
        metadata.push((
            format!("{prefix}.has_final_accuracy"),
            MetaValue::Bool(member.final_accuracy.is_some()),
        ));
        metadata.push((
            format!("{prefix}.final_accuracy"),
            MetaValue::F64(member.final_accuracy.unwrap_or(0.0)),
        ));
        for param in &member.params {
            tensors.push(Param::new(
                format!("member{i}.{}", param.name),
                param.shape.clone(),
                param.data.clone(),
            )?);
        }
    }
    // Same eligibility rule as gguf::write_gguf_bytes_quantized
    // (whole 32-value blocks); counted here so the report can never
    // claim quantization that the writer did not perform.
    let quantized_tensors = if quant == Quantization::F32 {
        0
    } else {
        tensors
            .iter()
            .filter(|t| t.data.len() >= 32 && t.data.len() % 32 == 0)
            .count()
    };
    let total_tensors = tensors.len();
    let bytes = write_gguf_bytes_quantized(&metadata, &tensors, quant)?;
    Ok(EnsembleGgufExport {
        bytes,
        quantization: quant,
        members: model.members.len(),
        total_tensors,
        quantized_tensors,
        params: model.param_count(),
    })
}

/// Re-export an existing ensemble GGUF bundle at a (possibly)
/// different quantization: load + validate the bundle, then write
/// it back with [`ensemble_gguf_export`]. This is the export path
/// for a bundle file the caller already holds (e.g. CLI
/// `export --quantize q8_0` on an ensemble `.gguf`). Non-ensemble
/// or invalid bytes are a clear error, never a silent pass-through.
/// Note re-quantizing an already-quantized bundle quantizes the
/// dequantized values, so F32 -> Q8_0 -> Q4_0 loses a little more
/// than F32 -> Q4_0 directly.
pub fn requantize_ensemble_gguf_bytes(
    bytes: &[u8],
    quant: Quantization,
) -> Result<EnsembleGgufExport> {
    if !is_ensemble_gguf(bytes) {
        return bundle_err(
            "not an mmte-ensemble GGUF bundle; re-quantize needs an ensemble .gguf              (train --ensemble output)",
        );
    }
    let model = load_ensemble_gguf_bytes(bytes)?;
    ensemble_gguf_export(&model, quant)
}

/// Save an ensemble as one GGUF bundle at `path` (parent dirs created).
pub fn save_ensemble_gguf(path: impl AsRef<Path>, model: &EnsembleModel) -> Result<()> {
    save_ensemble_gguf_quantized(path, model, Quantization::F32).map(|_| ())
}

/// Save an ensemble GGUF bundle at `path` with member tensors
/// quantized as `quant` (see [`ensemble_gguf_bytes_quantized`] for
/// the eligibility/lossiness rules). Returns the export report so
/// the caller can state what was actually quantized.
pub fn save_ensemble_gguf_quantized(
    path: impl AsRef<Path>,
    model: &EnsembleModel,
    quant: Quantization,
) -> Result<EnsembleGgufExport> {
    let export = ensemble_gguf_export(model, quant)?;
    create_parent_dirs(path.as_ref())?;
    std::fs::write(path, &export.bytes)?;
    Ok(export)
}

/// Load an ensemble GGUF bundle from `path`.
pub fn load_ensemble_gguf(path: impl AsRef<Path>) -> Result<EnsembleModel> {
    let bytes = std::fs::read(path)?;
    load_ensemble_gguf_bytes(&bytes)
}

/// Load an ensemble GGUF bundle from bytes.
pub fn load_ensemble_gguf_bytes(bytes: &[u8]) -> Result<EnsembleModel> {
    let file = parse_gguf_bytes(bytes)?;
    ensemble_from_gguf(&file)
}

/// Reconstruct an ensemble from a parsed GGUF file, validating the
/// full bundle (see module docs). Mirrors `gguf::mlp_from_gguf`.
pub fn ensemble_from_gguf(file: &GgufFile) -> Result<EnsembleModel> {
    match crate::gguf::architecture(file) {
        Some(ENSEMBLE_ARCHITECTURE) => {}
        Some(other) => {
            return bundle_err(format!(
                "general.architecture is {other:?}, expected {ENSEMBLE_ARCHITECTURE:?}"
            ))
        }
        None => return bundle_err("missing general.architecture metadata"),
    }
    let count = require_u32(file, "mmte.ensemble_count")?;
    if count == 0 || count > MAX_MEMBERS {
        return bundle_err(format!(
            "mmte.ensemble_count must be in 1..={MAX_MEMBERS}, got {count}"
        ));
    }
    let task = require_str(file, "mmte.task")?;
    let classification = match task.as_str() {
        "classification" => true,
        "regression" => false,
        other => return bundle_err(format!("unknown mmte.task {other:?}")),
    };
    let feature_names = require_strs(file, "mmte.feature_names")?;
    let label_name = require_str(file, "mmte.label_name")?;
    let class_names = require_strs(file, "mmte.class_names")?;
    let output_names = require_strs(file, "mmte.output_names")?;

    // Index tensors by name, rejecting duplicates up front; every
    // tensor must be consumed by exactly one member below.
    let mut tensors: BTreeMap<&str, &Param> = BTreeMap::new();
    for tensor in &file.tensors {
        if tensors.insert(tensor.name.as_str(), tensor).is_some() {
            return bundle_err(format!("duplicate tensor {:?}", tensor.name));
        }
    }

    let mut members = Vec::with_capacity(count);
    let mut consumed = 0usize;
    for i in 0..count {
        let prefix = format!("mmte.member{i}");
        let sizes: Vec<usize> = require(file, &format!("{prefix}.sizes"))?
            .as_u32_array()
            .map(|v| v.iter().map(|s| *s as usize).collect())
            .ok_or_else(|| {
                Error::Checkpoint(format!(
                    "ensemble gguf: metadata {prefix}.sizes must be an integer array"
                ))
            })?;
        if sizes.len() < 2 || sizes.contains(&0) {
            return bundle_err(format!(
                "member {i} sizes must be at least [input, output] with no zeros, got {sizes:?}"
            ));
        }
        let activation_name = require_str(file, &format!("{prefix}.activation"))?;
        let activation = Activation::from_name(&activation_name).ok_or_else(|| {
            Error::Checkpoint(format!(
                "ensemble gguf: member {i} unknown activation {activation_name:?}"
            ))
        })?;
        let has_accuracy = require(file, &format!("{prefix}.has_final_accuracy"))?
            .as_bool()
            .ok_or_else(|| {
                Error::Checkpoint(format!(
                    "ensemble gguf: metadata {prefix}.has_final_accuracy must be a bool"
                ))
            })?;
        let final_accuracy = if has_accuracy {
            Some(require_f64(file, &format!("{prefix}.final_accuracy"))?)
        } else {
            // Still required to be present and numeric, so a truncated
            // or hand-mangled bundle fails here, not later.
            require_f64(file, &format!("{prefix}.final_accuracy"))?;
            None
        };

        // The exact parameter set this member's sizes imply, in
        // canonical order, with the member{i}. tensor prefix.
        let mut params = Vec::with_capacity((sizes.len() - 1) * 2);
        for layer in 0..sizes.len() - 1 {
            for (suffix, shape) in [
                ("weight", vec![sizes[layer], sizes[layer + 1]]),
                ("bias", vec![sizes[layer + 1]]),
            ] {
                let tensor_name = format!("member{i}.layer{layer}.{suffix}");
                let tensor = tensors.get(tensor_name.as_str()).ok_or_else(|| {
                    Error::Checkpoint(format!(
                        "ensemble gguf: missing tensor {tensor_name:?} for member {i} \
                         sizes {sizes:?}"
                    ))
                })?;
                if tensor.shape != shape {
                    return bundle_err(format!(
                        "tensor {tensor_name:?} has shape {:?}, expected {shape:?}",
                        tensor.shape
                    ));
                }
                consumed += 1;
                params.push(Param::new(
                    format!("layer{layer}.{suffix}"),
                    shape,
                    tensor.data.clone(),
                )?);
            }
        }

        members.push(ModelFile {
            sizes,
            activation,
            classification,
            feature_names: feature_names.clone(),
            label_name: label_name.clone(),
            class_names: class_names.clone(),
            output_names: output_names.clone(),
            mean: require_f32s(file, &format!("{prefix}.standardization.mean"))?,
            std: require_f32s(file, &format!("{prefix}.standardization.std"))?,
            target_mean: require_f32s(file, &format!("{prefix}.target_standardization.mean"))?,
            target_std: require_f32s(file, &format!("{prefix}.target_standardization.std"))?,
            final_loss: require_f64(file, &format!("{prefix}.final_loss"))?,
            final_accuracy,
            params,
        });
    }
    if consumed != file.tensors.len() {
        let extra: Vec<&str> = file
            .tensors
            .iter()
            .map(|t| t.name.as_str())
            .filter(|name| !is_expected_tensor(name, &members))
            .collect();
        return bundle_err(format!(
            "bundle holds {} tensors but {count} members need {consumed}; \
             unexpected tensors: {extra:?}",
            file.tensors.len()
        ));
    }
    // Cross-member agreement, finite weights/stats, param cap.
    EnsembleModel::new(members).map_err(|e| match e {
        Error::ShapeMismatch(msg) => Error::Checkpoint(format!("ensemble gguf: {msg}")),
        other => other,
    })
}

/// Is `name` one of the `member{i}.layer{j}.weight|bias` tensors the
/// reconstructed members imply? (Only used to name extras in errors.)
fn is_expected_tensor(name: &str, members: &[ModelFile]) -> bool {
    members.iter().enumerate().any(|(i, member)| {
        (0..member.sizes.len() - 1).any(|layer| {
            name == format!("member{i}.layer{layer}.weight")
                || name == format!("member{i}.layer{layer}.bias")
        })
    })
}

fn require<'a>(file: &'a GgufFile, key: &str) -> Result<&'a MetaValue> {
    file.metadata
        .get(key)
        .ok_or_else(|| Error::Checkpoint(format!("ensemble gguf: missing metadata {key:?}")))
}

fn require_str(file: &GgufFile, key: &str) -> Result<String> {
    require(file, key)?
        .as_str()
        .map(|s| s.to_owned())
        .ok_or_else(|| {
            Error::Checkpoint(format!("ensemble gguf: metadata {key:?} must be a string"))
        })
}

fn require_u32(file: &GgufFile, key: &str) -> Result<usize> {
    require(file, key)?
        .as_u32()
        .map(|v| v as usize)
        .ok_or_else(|| {
            Error::Checkpoint(format!(
                "ensemble gguf: metadata {key:?} must be an integer"
            ))
        })
}

fn require_f64(file: &GgufFile, key: &str) -> Result<f64> {
    require(file, key)?.as_f64().ok_or_else(|| {
        Error::Checkpoint(format!("ensemble gguf: metadata {key:?} must be a float"))
    })
}

fn require_strs(file: &GgufFile, key: &str) -> Result<Vec<String>> {
    require(file, key)?
        .as_str_array()
        .map(|v| v.to_vec())
        .ok_or_else(|| {
            Error::Checkpoint(format!(
                "ensemble gguf: metadata {key:?} must be a string array"
            ))
        })
}

fn require_f32s(file: &GgufFile, key: &str) -> Result<Vec<f32>> {
    require(file, key)?
        .as_f32_array()
        .map(|v| v.to_vec())
        .ok_or_else(|| {
            Error::Checkpoint(format!(
                "ensemble gguf: metadata {key:?} must be a float array"
            ))
        })
}

/// True if `bytes` are a GGUF file whose `general.architecture` is
/// `"mmte-ensemble"` — the predict/inspect dispatch check. Scans only
/// the metadata header (no tensor parsing); any malformed, truncated,
/// or non-GGUF input is simply `false`, and the real load that follows
/// a `true` (or the existing single-model load after a `false`)
/// reports the actual error.
pub fn is_ensemble_gguf(bytes: &[u8]) -> bool {
    scan_architecture(bytes).as_deref() == Some(ENSEMBLE_ARCHITECTURE)
}

/// Minimal GGUF metadata-header scan for `general.architecture`.
/// Mirrors `gguf::parse_gguf_bytes`' caps and value-type sizes, but
/// skips values instead of materializing them.
fn scan_architecture(bytes: &[u8]) -> Option<String> {
    struct Cursor<'a> {
        bytes: &'a [u8],
        pos: usize,
    }
    impl Cursor<'_> {
        fn take(&mut self, n: usize) -> Option<&[u8]> {
            let end = self.pos.checked_add(n)?;
            let slice = self.bytes.get(self.pos..end)?;
            self.pos = end;
            Some(slice)
        }
        fn u32(&mut self) -> Option<u32> {
            let b = self.take(4)?;
            Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        fn u64(&mut self) -> Option<u64> {
            let b = self.take(8)?;
            Some(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        }
        fn string(&mut self) -> Option<String> {
            let len = self.u64()?;
            if len > 64 * 1024 * 1024 {
                return None;
            }
            let raw = self.take(len as usize)?;
            Some(String::from_utf8_lossy(raw).into_owned())
        }
        /// Skip one metadata value of GGUF type `value_type`,
        /// returning its string contents when it is a string.
        fn value(&mut self, value_type: u32, depth: usize) -> Option<Option<String>> {
            if depth > 4 {
                return None;
            }
            // Fixed-size scalar types: u8/i8/bool, u16/i16,
            // u32/i32/f32, u64/i64/f64.
            let fixed = match value_type {
                0 | 1 | 7 => Some(1),
                2 | 3 => Some(2),
                4 | 5 | 6 => Some(4),
                10 | 11 | 12 => Some(8),
                _ => None,
            };
            if let Some(n) = fixed {
                self.take(n)?;
                return Some(None);
            }
            match value_type {
                8 => Some(Some(self.string()?)),
                9 => {
                    let elem_type = self.u32()?;
                    let count = self.u64()?;
                    if count > 16 * 1024 * 1024 {
                        return None;
                    }
                    for _ in 0..count {
                        self.value(elem_type, depth + 1)?;
                    }
                    Some(None)
                }
                _ => None,
            }
        }
    }

    let mut cursor = Cursor { bytes, pos: 0 };
    if cursor.take(4)? != b"GGUF" {
        return None;
    }
    let version = cursor.u32()?;
    if version != 2 && version != 3 {
        return None;
    }
    let _tensor_count = cursor.u64()?;
    let kv_count = cursor.u64()?;
    if kv_count > 100_000 {
        return None;
    }
    for _ in 0..kv_count {
        let key = cursor.string()?;
        let value_type = cursor.u32()?;
        let value = cursor.value(value_type, 0)?;
        if key == "general.architecture" {
            return value;
        }
    }
    None
}
