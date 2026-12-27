//! Magnitude pruning for tabular MLP models ("prune").
//!
//! Given a trained model and a target sparsity (e.g. `0.5`), this
//! module zeroes the smallest-magnitude weights until that fraction
//! of the *eligible* weights is exactly zero:
//!
//! - **Eligible** tensors are the 2-D `*.weight` matrices of the MLP
//!   layers. Biases (and any norm parameters, which tabular MLPs in
//!   this engine do not have) are **never pruned** — they are few,
//!   and zeroing them mostly shifts activations rather than removing
//!   connections. The report states this and gives sparsity both
//!   over eligible weights and over all parameters, so the two
//!   numbers can never be confused.
//! - [`PruneScope::Global`] ranks every eligible weight in the model
//!   together (layers that learned small weights lose more);
//!   [`PruneScope::PerLayer`] hits the target in every weight tensor
//!   separately. For an ensemble the target is applied **per member**
//!   (global = across that member's layers), so no member is gutted
//!   to spare another.
//! - Weights that are already zero count toward the target: the
//!   achieved eligible sparsity is `round(sparsity * eligible)` zeros
//!   (exact up to that rounding), unless the model was already
//!   sparser than the target, in which case nothing is pruned and
//!   the report shows the higher achieved sparsity. Ties in
//!   magnitude break deterministically by parameter/element order,
//!   so the largest weights are always the ones kept.
//!
//! With a dataset, the report measures the model before pruning,
//! after pruning, and after optional fine-tuning (accuracy for
//! classification, RMSE in raw target units for regression — the
//! same predict path `explain` uses, standardization included).
//! Fine-tuning ([`PruneConfig::fine_tune_epochs`] > 0) retrains
//! briefly with AdamW while a mask holds every pruned weight at
//! exactly zero: masked gradients are zeroed before each optimizer
//! step and masked values are re-zeroed after it, so the achieved
//! sparsity is preserved exactly. Biases train freely. Note the
//! metric is measured on the dataset handed in; if that same data
//! was used for fine-tuning it is a training score, not held-out
//! evidence — pass held-out rows with `fine_tune_epochs = 0` for an
//! honest cost estimate, or fine-tune on training rows and judge
//! the result elsewhere.
//!
//! **Honest storage note:** pruning zeroes weights but storage
//! stays dense, so a pruned `.bin`/`.json`/F32-GGUF file is the
//! same size as before. The file only shrinks when the output is
//! also quantized ([`PruneConfig::quantization`] Q8_0/Q4_0, GGUF
//! in and out; lossy, and only tensors whose element count is a
//! multiple of 32 are stored quantized — the report counts how
//! many actually were). Sparsity here buys a smaller *effective*
//! model and a starting point for quantization, not bytes by
//! itself, and this engine's dense predict path does not run
//! faster on sparse weights either.
//!
//! Entry points, mirroring [`crate::explain`]:
//!
//! - [`prune_file`] — a model file on disk (GGUF/bin/JSON single
//!   MLP, or an ensemble GGUF bundle) to an output file in the
//!   **same format family**, with input/output byte counts in the
//!   report. This is what a CLI
//!   `prune --model <in> --out <out> --sparsity 0.5 [--data <csv>
//!   --label <col> --epochs <n>] [--quantize q8_0] [--json]` wants;
//!   the CLI loads the CSV into a [`Dataset`] in model feature
//!   order (remapping class names like `explain` does).
//! - [`prune_model_file`] — a saved [`ModelFile`] on **raw** rows.
//! - [`prune_ensemble`] — an [`EnsembleModel`] on raw rows, scoring
//!   the members' averaged prediction.
//! - [`prune_mlp`] — a bare [`Mlp`] on rows **as the network sees
//!   them** (standardize first if it was trained that way).
//!
//! Metadata honesty: pruning invalidates the stored
//! `final_accuracy`, so it is cleared unless a classification
//! dataset was provided, in which case each member records its own
//! post-prune accuracy on that dataset. `final_loss` is replaced
//! by the last fine-tune epoch's loss when fine-tuning ran and
//! carried over unchanged otherwise (there is no null loss in the
//! model formats).
//!
//! ```rust
//! use mm_ai_train_engine::nn::{Activation, Mlp};
//! use mm_ai_train_engine::prune::{prune_mlp, PruneConfig};
//! use mm_ai_train_engine::rng::Rng;
//!
//! let model = Mlp::new(&[4, 8, 2], Activation::Relu, &mut Rng::new(42)).unwrap();
//! let config = PruneConfig::default().with_sparsity(0.5);
//! let (pruned, report) = prune_mlp(&model, None, &config).unwrap();
//! // 4*8 + 8*2 = 48 eligible weights, half of them now exactly zero.
//! assert_eq!(report.eligible_total, 48);
//! assert_eq!(report.eligible_nonzero_after, 24);
//! assert!((report.sparsity_after - 0.5).abs() < 1e-9);
//! // Biases are untouched.
//! assert_eq!(pruned.params()[1].data, model.params()[1].data);
//! println!("{}", report.to_text());
//! ```

use std::path::Path;

use crate::checkpoint::{load_model_any, save_model_any, ModelFile};
use crate::data::{DataLoader, Dataset};
use crate::ensemble::{
    is_ensemble_gguf, load_ensemble_gguf_bytes, save_ensemble_gguf_quantized, EnsembleModel,
};
use crate::error::{Error, Result};
use crate::gguf::{is_gguf, save_mlp_gguf_quantized, Quantization};
use crate::nn::{Mlp, Param};
use crate::optim::{AdamW, Optimizer};
use crate::tape::Tape;

/// Maximum target sparsity. Beyond 95% of eligible weights zeroed a
/// tabular MLP is almost certainly destroyed rather than pruned;
/// the cap keeps a typo (`--sparsity 50` for 50%) from silently
/// producing a dead model — note sparsity is a fraction, not a
/// percent.
pub const MAX_SPARSITY: f64 = 0.95;
/// Maximum fine-tune epochs after pruning ("brief recovery", not a
/// full retrain).
pub const MAX_FINE_TUNE_EPOCHS: usize = 1000;
/// Maximum fine-tune learning rate (AdamW), matching `tune`.
pub const MAX_PRUNE_LR: f32 = 1.0;
/// Maximum fine-tune mini-batch size.
pub const MAX_PRUNE_BATCH_SIZE: usize = 8192;
/// Maximum dataset rows accepted for one prune run.
pub const MAX_PRUNE_ROWS: usize = 1_000_000;
/// Maximum dataset cells (`rows * features`) accepted.
pub const MAX_PRUNE_CELLS: usize = 16 * 1024 * 1024;
/// Work budget in row-passes: `rows * members * (3 + fine_tune_epochs)`
/// (before/after-prune/after metrics plus fine-tuning) must not
/// exceed this, so a typo'd `--epochs` cannot launch an unbounded
/// run. At the CLI's suggested 20 epochs this allows e.g. 800k rows
/// for a single model or 160k rows for a 5-member ensemble.
pub const MAX_PRUNE_WORK: u64 = 20_000_000;

/// Rows per predictor call, bounding the flat batch handed to the
/// tape (same chunking as `explain`).
const PREDICT_CHUNK: usize = 4096;

/// Which weights compete for survival.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PruneScope {
    /// One magnitude ranking across every eligible weight in the
    /// model (per ensemble member). Layers with systematically
    /// smaller weights are pruned harder.
    #[default]
    Global,
    /// The target sparsity is hit in each weight tensor separately.
    /// Safer for small output layers that a global ranking might
    /// nearly erase.
    PerLayer,
}

impl PruneScope {
    pub fn name(self) -> &'static str {
        match self {
            PruneScope::Global => "global",
            PruneScope::PerLayer => "per_layer",
        }
    }

    /// Parse `"global"` / `"per_layer"` (also `"per-layer"`, `"layer"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "global" => Some(PruneScope::Global),
            "per_layer" | "per-layer" | "layer" => Some(PruneScope::PerLayer),
            _ => None,
        }
    }
}

/// Prune configuration. `PruneConfig::default()` is 50% global
/// sparsity, no fine-tuning, F32 output; override fields as needed,
/// e.g. `PruneConfig { sparsity: 0.3, ..Default::default() }`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PruneConfig {
    /// Fraction of eligible weights to zero, in
    /// `[0, MAX_SPARSITY]` (default 0.5). A fraction, not a percent.
    pub sparsity: f64,
    /// Global vs per-layer ranking (default [`PruneScope::Global`]).
    pub scope: PruneScope,
    /// Fine-tune epochs after pruning, `0..=MAX_FINE_TUNE_EPOCHS`
    /// (default 0 = measure only). Only runs when a dataset is
    /// provided; masked weights stay exactly zero throughout.
    pub fine_tune_epochs: usize,
    /// AdamW learning rate for fine-tuning, finite and in
    /// `(0, MAX_PRUNE_LR]` (default 0.01).
    pub lr: f32,
    /// Fine-tune mini-batch size, `1..=MAX_PRUNE_BATCH_SIZE`
    /// (default 32).
    pub batch_size: usize,
    /// Seed for fine-tune batch shuffling (default 42). Ensemble
    /// member `i` derives its own seed from this.
    pub seed: u64,
    /// Output tensor quantization for [`prune_file`] (default
    /// [`Quantization::F32`]). Q8_0/Q4_0 require GGUF input and
    /// output and are the only way the output file actually
    /// shrinks; the in-memory entry points ignore this field.
    pub quantization: Quantization,
}

impl Default for PruneConfig {
    fn default() -> Self {
        Self {
            sparsity: 0.5,
            scope: PruneScope::Global,
            fine_tune_epochs: 0,
            lr: 0.01,
            batch_size: 32,
            seed: 42,
            quantization: Quantization::F32,
        }
    }
}

impl PruneConfig {
    /// Set the target sparsity fraction (`0..=MAX_SPARSITY`).
    pub fn with_sparsity(mut self, sparsity: f64) -> Self {
        self.sparsity = sparsity;
        self
    }

    /// Set the ranking scope.
    pub fn with_scope(mut self, scope: PruneScope) -> Self {
        self.scope = scope;
        self
    }

    /// Set fine-tune epochs (0 = no fine-tuning).
    pub fn with_fine_tune_epochs(mut self, epochs: usize) -> Self {
        self.fine_tune_epochs = epochs;
        self
    }

    /// Set the fine-tune AdamW learning rate.
    pub fn with_lr(mut self, lr: f32) -> Self {
        self.lr = lr;
        self
    }

    /// Set the fine-tune mini-batch size.
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Set the fine-tune shuffle seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the output quantization for [`prune_file`].
    pub fn with_quantization(mut self, quantization: Quantization) -> Self {
        self.quantization = quantization;
        self
    }

    /// Check the config-only caps and ranges, with an error naming
    /// the offending value and its limit. Dataset/model-dependent
    /// checks happen in the prune calls.
    pub fn validate(&self) -> Result<()> {
        if !self.sparsity.is_finite() || self.sparsity < 0.0 || self.sparsity > MAX_SPARSITY {
            return shape_err(format!(
                "prune: sparsity must be a finite fraction in [0, {MAX_SPARSITY}], \
                 got {} (note: 0.5 means 50%, not 50)",
                self.sparsity
            ));
        }
        if self.fine_tune_epochs > MAX_FINE_TUNE_EPOCHS {
            return shape_err(format!(
                "prune: fine-tune epochs must be in 0..={MAX_FINE_TUNE_EPOCHS}, got {}",
                self.fine_tune_epochs
            ));
        }
        if !self.lr.is_finite() || self.lr <= 0.0 || self.lr > MAX_PRUNE_LR {
            return shape_err(format!(
                "prune: learning rate must be finite and in (0, {MAX_PRUNE_LR}], got {}",
                self.lr
            ));
        }
        if self.batch_size == 0 || self.batch_size > MAX_PRUNE_BATCH_SIZE {
            return shape_err(format!(
                "prune: batch_size must be in 1..={MAX_PRUNE_BATCH_SIZE}, got {}",
                self.batch_size
            ));
        }
        Ok(())
    }
}

/// Metric a prune report measures on the provided dataset, chosen
/// by the dataset kind (same convention as `explain`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PruneMetric {
    /// Classification accuracy in `[0, 1]`; higher is better.
    Accuracy,
    /// Regression root-mean-square error over all target values, in
    /// raw target units; lower is better.
    Rmse,
}

impl PruneMetric {
    pub fn name(self) -> &'static str {
        match self {
            PruneMetric::Accuracy => "accuracy",
            PruneMetric::Rmse => "rmse",
        }
    }

    pub fn higher_is_better(self) -> bool {
        matches!(self, PruneMetric::Accuracy)
    }
}

/// Sparsity of one parameter tensor before/after pruning. Ensemble
/// member tensors are named `member{i}.layer{j}.weight` etc.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorSparsity {
    pub name: String,
    pub shape: Vec<usize>,
    /// True for 2-D `*.weight` tensors (the only tensors pruning
    /// touches); false for biases and anything else.
    pub prunable: bool,
    pub total: usize,
    pub nonzero_before: usize,
    pub nonzero_after: usize,
    /// Weights newly zeroed by this prune (pre-existing zeros are
    /// counted in the sparsity figures but not here).
    pub pruned: usize,
    /// Largest `|w|` among the newly pruned weights — the effective
    /// magnitude threshold for this tensor. `None` when nothing in
    /// this tensor was pruned.
    pub max_pruned_magnitude: Option<f64>,
}

impl TensorSparsity {
    pub fn sparsity_before(&self) -> f64 {
        sparsity_of(self.total, self.nonzero_before)
    }

    pub fn sparsity_after(&self) -> f64 {
        sparsity_of(self.total, self.nonzero_after)
    }
}

/// Outcome of one prune run: per-tensor and overall sparsity, the
/// metric cost on the provided dataset (if any), and file sizes
/// (for [`prune_file`]). Render with [`Self::to_text`] for humans
/// or [`Self::to_json`] for CLI `--json` / FFI consumers.
#[derive(Debug, Clone, PartialEq)]
pub struct PruneReport {
    /// Target sparsity fraction over eligible weights.
    pub target_sparsity: f64,
    pub scope: PruneScope,
    /// Ensemble members pruned (1 for a single model).
    pub members: usize,
    /// One entry per parameter tensor, in model order (member by
    /// member for ensembles), biases included with `prunable:
    /// false`.
    pub tensors: Vec<TensorSparsity>,
    /// Eligible (2-D `*.weight`) weight count across all members.
    pub eligible_total: usize,
    pub eligible_nonzero_before: usize,
    pub eligible_nonzero_after: usize,
    /// Weights newly zeroed by this prune.
    pub pruned_count: usize,
    /// Achieved eligible sparsity before/after, in `[0, 1]`.
    pub sparsity_before: f64,
    pub sparsity_after: f64,
    /// All parameters including biases: total and nonzero counts,
    /// and the corresponding overall sparsity (always lower than
    /// the eligible figure, since biases are never pruned).
    pub overall_total: usize,
    pub overall_nonzero_before: usize,
    pub overall_nonzero_after: usize,
    pub overall_sparsity_before: f64,
    pub overall_sparsity_after: f64,
    /// Metric kind, when a dataset was provided.
    pub metric: Option<PruneMetric>,
    /// Metric on the provided dataset before pruning / after
    /// pruning but before fine-tuning / final. `metric_after`
    /// equals `metric_after_prune` when no fine-tuning ran. All
    /// `None` without a dataset.
    pub metric_before: Option<f64>,
    pub metric_after_prune: Option<f64>,
    pub metric_after: Option<f64>,
    /// Dataset rows scored, when a dataset was provided.
    pub eval_rows: Option<usize>,
    /// Fine-tune epochs actually run (0 without a dataset or when
    /// `fine_tune_epochs` was 0).
    pub fine_tune_epochs: usize,
    /// Mean training loss of the last fine-tune epoch, averaged
    /// over members (standardized-target space for regression with
    /// target standardization). `None` when fine-tuning did not run.
    pub fine_tune_final_loss: Option<f64>,
    /// Input/output file sizes in bytes ([`prune_file`] only).
    pub input_bytes: Option<u64>,
    pub output_bytes: Option<u64>,
    /// Quantization requested for the output file.
    pub quantization: Quantization,
    /// Tensors actually stored quantized in the output
    /// ([`prune_file`] with Q8_0/Q4_0 only; `None` for in-memory
    /// runs and F32 output). Only tensors whose element count is a
    /// multiple of 32 can be stored quantized.
    pub quantized_tensors: Option<usize>,
}

impl PruneReport {
    /// Human-readable report: per-tensor table, overall numbers,
    /// metric cost, file sizes, and the honest dense-storage note.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "prune report: target sparsity {:.1}% of eligible weights ({})\n",
            self.target_sparsity * 100.0,
            self.scope.name()
        ));
        let prunable = self.tensors.iter().filter(|t| t.prunable).count();
        out.push_str(&format!(
            "members: {}  tensors: {} ({} prunable weight tensors; \
             biases/norm parameters are not pruned)\n",
            self.members,
            self.tensors.len(),
            prunable
        ));
        for tensor in &self.tensors {
            out.push_str(&format!(
                "  {:<28} {:?} total {} nonzero {} -> {} sparsity {:.1}% -> {:.1}%{}",
                tensor.name,
                tensor.shape,
                tensor.total,
                tensor.nonzero_before,
                tensor.nonzero_after,
                tensor.sparsity_before() * 100.0,
                tensor.sparsity_after() * 100.0,
                if tensor.prunable { "" } else { " (not pruned)" },
            ));
            if tensor.pruned > 0 {
                out.push_str(&format!(" newly pruned {}", tensor.pruned));
                if let Some(threshold) = tensor.max_pruned_magnitude {
                    out.push_str(&format!(" (max |w| pruned {threshold:.6})"));
                }
            }
            out.push('\n');
        }
        out.push_str(&format!(
            "eligible weights: {} total, nonzero {} -> {}, sparsity {:.2}% -> {:.2}% \
             (newly pruned {})\n",
            self.eligible_total,
            self.eligible_nonzero_before,
            self.eligible_nonzero_after,
            self.sparsity_before * 100.0,
            self.sparsity_after * 100.0,
            self.pruned_count
        ));
        out.push_str(&format!(
            "all parameters (incl. biases): {} total, nonzero {} -> {}, \
             sparsity {:.2}% -> {:.2}%\n",
            self.overall_total,
            self.overall_nonzero_before,
            self.overall_nonzero_after,
            self.overall_sparsity_before * 100.0,
            self.overall_sparsity_after * 100.0
        ));
        if self.sparsity_before > self.target_sparsity && self.pruned_count == 0 {
            out.push_str(
                "note: the model was already sparser than the target, so nothing \
                 was pruned; achieved sparsity stays above target.\n",
            );
        }
        if let (Some(metric), Some(before), Some(after_prune), Some(after)) = (
            self.metric,
            self.metric_before,
            self.metric_after_prune,
            self.metric_after,
        ) {
            let rows = self.eval_rows.unwrap_or(0);
            if self.fine_tune_epochs > 0 {
                out.push_str(&format!(
                    "{} on provided data ({rows} rows): before {before:.4}, \
                     after pruning {after_prune:.4}, after {} fine-tune epochs {after:.4}\n",
                    metric.name(),
                    self.fine_tune_epochs
                ));
            } else {
                out.push_str(&format!(
                    "{} on provided data ({rows} rows): before {before:.4}, \
                     after pruning {after:.4}\n",
                    metric.name()
                ));
            }
        }
        if self.fine_tune_epochs > 0 {
            out.push_str(&format!(
                "fine-tuning: {} epochs with pruned weights masked at exactly zero",
                self.fine_tune_epochs
            ));
            if let Some(loss) = self.fine_tune_final_loss {
                out.push_str(&format!(", final loss {loss:.6}"));
            }
            out.push_str(
                ". If the scored data is the fine-tuning data, the final metric \
                 is a training score, not held-out evidence.\n",
            );
        }
        if let (Some(input), Some(output)) = (self.input_bytes, self.output_bytes) {
            out.push_str(&format!("file size: {input} -> {output} bytes\n"));
        }
        if self.quantization != Quantization::F32 {
            match self.quantized_tensors {
                Some(count) => out.push_str(&format!(
                    "quantization: {} requested, {count} of {} tensors stored \
                     quantized (only tensors with a multiple of 32 elements \
                     qualify; the rest stay F32). Quantization is lossy and \
                     may round small kept weights to zero.\n",
                    self.quantization.name(),
                    self.tensors.len()
                )),
                None => out.push_str(&format!(
                    "quantization: {} requested for the output file.\n",
                    self.quantization.name()
                )),
            }
        }
        out.push_str(
            "note: pruning zeroes weights but storage stays dense, so sparsity \
             alone does not shrink the file (or speed up this engine's dense \
             predict path); quantize the GGUF output (q8_0/q4_0) for a smaller \
             file, at some accuracy cost.\n",
        );
        out
    }

    /// Compact JSON rendering for CLI `--json` / FFI consumers.
    /// Absent values (no dataset, in-memory run) are `null`. All
    /// numbers are finite by construction.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"target_sparsity\":");
        out.push_str(&json_number(self.target_sparsity));
        out.push_str(",\"scope\":");
        out.push_str(&json_escape(self.scope.name()));
        out.push_str(",\"members\":");
        out.push_str(&self.members.to_string());
        out.push_str(",\"eligible_total\":");
        out.push_str(&self.eligible_total.to_string());
        out.push_str(",\"eligible_nonzero_before\":");
        out.push_str(&self.eligible_nonzero_before.to_string());
        out.push_str(",\"eligible_nonzero_after\":");
        out.push_str(&self.eligible_nonzero_after.to_string());
        out.push_str(",\"pruned_count\":");
        out.push_str(&self.pruned_count.to_string());
        out.push_str(",\"sparsity_before\":");
        out.push_str(&json_number(self.sparsity_before));
        out.push_str(",\"sparsity_after\":");
        out.push_str(&json_number(self.sparsity_after));
        out.push_str(",\"overall_total\":");
        out.push_str(&self.overall_total.to_string());
        out.push_str(",\"overall_nonzero_before\":");
        out.push_str(&self.overall_nonzero_before.to_string());
        out.push_str(",\"overall_nonzero_after\":");
        out.push_str(&self.overall_nonzero_after.to_string());
        out.push_str(",\"overall_sparsity_before\":");
        out.push_str(&json_number(self.overall_sparsity_before));
        out.push_str(",\"overall_sparsity_after\":");
        out.push_str(&json_number(self.overall_sparsity_after));
        out.push_str(",\"metric\":");
        match self.metric {
            Some(metric) => out.push_str(&json_escape(metric.name())),
            None => out.push_str("null"),
        }
        out.push_str(",\"metric_before\":");
        out.push_str(&json_opt_number(self.metric_before));
        out.push_str(",\"metric_after_prune\":");
        out.push_str(&json_opt_number(self.metric_after_prune));
        out.push_str(",\"metric_after\":");
        out.push_str(&json_opt_number(self.metric_after));
        out.push_str(",\"eval_rows\":");
        out.push_str(&json_opt_usize(self.eval_rows));
        out.push_str(",\"fine_tune_epochs\":");
        out.push_str(&self.fine_tune_epochs.to_string());
        out.push_str(",\"fine_tune_final_loss\":");
        out.push_str(&json_opt_number(self.fine_tune_final_loss));
        out.push_str(",\"input_bytes\":");
        out.push_str(&json_opt_u64(self.input_bytes));
        out.push_str(",\"output_bytes\":");
        out.push_str(&json_opt_u64(self.output_bytes));
        out.push_str(",\"quantization\":");
        out.push_str(&json_escape(self.quantization.name()));
        out.push_str(",\"quantized_tensors\":");
        out.push_str(&json_opt_usize(self.quantized_tensors));
        out.push_str(",\"biases_pruned\":false,\"dense_storage\":true,\"tensors\":[");
        for (i, tensor) in self.tensors.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            out.push_str(&json_escape(&tensor.name));
            out.push_str(",\"shape\":[");
            for (j, dim) in tensor.shape.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                out.push_str(&dim.to_string());
            }
            out.push_str("],\"prunable\":");
            out.push_str(if tensor.prunable { "true" } else { "false" });
            out.push_str(",\"total\":");
            out.push_str(&tensor.total.to_string());
            out.push_str(",\"nonzero_before\":");
            out.push_str(&tensor.nonzero_before.to_string());
            out.push_str(",\"nonzero_after\":");
            out.push_str(&tensor.nonzero_after.to_string());
            out.push_str(",\"pruned\":");
            out.push_str(&tensor.pruned.to_string());
            out.push_str(",\"sparsity_before\":");
            out.push_str(&json_number(tensor.sparsity_before()));
            out.push_str(",\"sparsity_after\":");
            out.push_str(&json_number(tensor.sparsity_after()));
            out.push_str(",\"max_pruned_magnitude\":");
            out.push_str(&json_opt_number(tensor.max_pruned_magnitude));
            out.push('}');
        }
        out.push_str("]}");
        out
    }
}

fn sparsity_of(total: usize, nonzero: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        (total - nonzero) as f64 / total as f64
    }
}

/// Prune a bare [`Mlp`]. `dataset` rows are **as the network sees
/// them** (no standardization is applied here, mirroring
/// [`crate::explain::permutation_importance_mlp`]); its kind picks
/// the metric and the fine-tune loss. Returns the pruned model
/// (the input is not mutated) and the report.
pub fn prune_mlp(
    model: &Mlp,
    dataset: Option<&Dataset>,
    config: &PruneConfig,
) -> Result<(Mlp, PruneReport)> {
    config.validate()?;
    validate_params(model.params())?;
    let classification = match dataset {
        Some(dataset) => {
            validate_dataset(
                dataset,
                None,
                model.input_dim(),
                model.output_dim(),
                config,
                1,
            )?;
            Some(dataset.is_classification())
        }
        None => None,
    };
    let metric_before = match dataset {
        Some(dataset) => Some(metric_of(
            &predict_mlp_rows(model, dataset.inputs())?,
            dataset,
        )),
        None => None,
    };

    let (params, mask, tensors) = prune_params(model.params(), config, "")?;
    let mut pruned = model.clone();
    for (dst, src) in pruned.params_mut().iter_mut().zip(&params) {
        dst.data.copy_from_slice(&src.data);
        dst.zero_grad();
    }
    let metric_after_prune = match dataset {
        Some(dataset) => Some(metric_of(
            &predict_mlp_rows(&pruned, dataset.inputs())?,
            dataset,
        )),
        None => None,
    };

    let (fine_tune_epochs, fine_tune_final_loss) = match (dataset, classification) {
        (Some(dataset), Some(classification)) if config.fine_tune_epochs > 0 => {
            let loss = fine_tune(
                &mut pruned,
                &mask,
                dataset,
                classification,
                config,
                config.seed,
            )?;
            (config.fine_tune_epochs, Some(loss))
        }
        _ => (0, None),
    };
    let metric_after = if fine_tune_epochs > 0 {
        match dataset {
            Some(dataset) => Some(metric_of(
                &predict_mlp_rows(&pruned, dataset.inputs())?,
                dataset,
            )),
            None => None,
        }
    } else {
        metric_after_prune
    };

    let report = build_report(
        config,
        1,
        tensors,
        dataset,
        metric_before,
        metric_after_prune,
        metric_after,
        fine_tune_epochs,
        fine_tune_final_loss,
    );
    Ok((pruned, report))
}

/// Prune a saved [`ModelFile`] on **raw** dataset rows: each row is
/// standardized with the model's stored mean/std, run through its
/// MLP, and (for regression) un-standardized before scoring —
/// exactly the predict path. The dataset kind must match the
/// model's task. Returns the pruned model file (metadata carried
/// over; see module docs for `final_accuracy`/`final_loss`) and
/// the report.
pub fn prune_model_file(
    model: &ModelFile,
    dataset: Option<&Dataset>,
    config: &PruneConfig,
) -> Result<(ModelFile, PruneReport)> {
    config.validate()?;
    let (input_dim, output_dim) = validate_model_file(model)?;
    if let Some(dataset) = dataset {
        validate_dataset(
            dataset,
            Some(model.classification),
            input_dim,
            output_dim,
            config,
            1,
        )?;
    }
    let metric_before = match dataset {
        Some(dataset) => Some(metric_of(
            &predict_model_file_rows(model, dataset.inputs())?,
            dataset,
        )),
        None => None,
    };

    let (mut pruned, mask, tensors) = prune_member(model, config, "")?;
    let metric_after_prune = match dataset {
        Some(dataset) => Some(metric_of(
            &predict_model_file_rows(&pruned, dataset.inputs())?,
            dataset,
        )),
        None => None,
    };

    let (fine_tune_epochs, fine_tune_final_loss) = match dataset {
        Some(dataset) if config.fine_tune_epochs > 0 => {
            let loss = fine_tune_member(&mut pruned, &mask, dataset, config, config.seed)?;
            (config.fine_tune_epochs, Some(loss))
        }
        _ => (0, None),
    };
    let metric_after = if fine_tune_epochs > 0 {
        match dataset {
            Some(dataset) => Some(metric_of(
                &predict_model_file_rows(&pruned, dataset.inputs())?,
                dataset,
            )),
            None => None,
        }
    } else {
        metric_after_prune
    };
    finish_member_metadata(&mut pruned, dataset, metric_after, fine_tune_final_loss);

    let report = build_report(
        config,
        1,
        tensors,
        dataset,
        metric_before,
        metric_after_prune,
        metric_after,
        fine_tune_epochs,
        fine_tune_final_loss,
    );
    Ok((pruned, report))
}

/// Prune every member of an [`EnsembleModel`] (target applied per
/// member; see module docs) on **raw** dataset rows, scoring the
/// members' averaged prediction — the same values `predict_batch`
/// returns. Fine-tuning retrains each member separately on the
/// same dataset with its own mask and derived seed.
pub fn prune_ensemble(
    model: &EnsembleModel,
    dataset: Option<&Dataset>,
    config: &PruneConfig,
) -> Result<(EnsembleModel, PruneReport)> {
    config.validate()?;
    // Length/finiteness first: ensemble validation rebuilds member
    // MLPs by copying parameter data by shape.
    for member in &model.members {
        validate_params(&member.params)?;
    }
    model.validate()?;
    let classification = model
        .classification()
        .expect("validated ensemble has a first member");
    let input_dim = model
        .input_dim()
        .expect("validated ensemble has an input dim");
    let output_dim = model
        .output_dim()
        .expect("validated ensemble has an output dim");
    if let Some(dataset) = dataset {
        validate_dataset(
            dataset,
            Some(classification),
            input_dim,
            output_dim,
            config,
            model.len(),
        )?;
    }
    let metric_before = match dataset {
        Some(dataset) => Some(metric_of(
            &predict_ensemble_rows(model, dataset.inputs())?,
            dataset,
        )),
        None => None,
    };

    let mut members = Vec::with_capacity(model.len());
    let mut masks = Vec::with_capacity(model.len());
    let mut tensors = Vec::new();
    for (i, member) in model.members.iter().enumerate() {
        let (pruned, mask, member_tensors) = prune_member(member, config, &format!("member{i}."))?;
        members.push(pruned);
        masks.push(mask);
        tensors.extend(member_tensors);
    }
    let mut pruned = EnsembleModel { members };
    let metric_after_prune = match dataset {
        Some(dataset) => Some(metric_of(
            &predict_ensemble_rows(&pruned, dataset.inputs())?,
            dataset,
        )),
        None => None,
    };

    let (fine_tune_epochs, fine_tune_final_loss) = match dataset {
        Some(dataset) if config.fine_tune_epochs > 0 => {
            let mut total_loss = 0.0f64;
            for (i, member) in pruned.members.iter_mut().enumerate() {
                let seed = derive_seed(config.seed, i);
                total_loss += fine_tune_member(member, &masks[i], dataset, config, seed)?;
            }
            (
                config.fine_tune_epochs,
                Some(total_loss / pruned.members.len() as f64),
            )
        }
        _ => (0, None),
    };
    let metric_after = if fine_tune_epochs > 0 {
        match dataset {
            Some(dataset) => Some(metric_of(
                &predict_ensemble_rows(&pruned, dataset.inputs())?,
                dataset,
            )),
            None => None,
        }
    } else {
        metric_after_prune
    };
    // Each member records its own post-prune accuracy (the report's
    // metric is the ensemble average, which is not any member's).
    for member in pruned.members.iter_mut() {
        let member_metric = match dataset {
            Some(dataset) if member.classification => Some(metric_of(
                &predict_model_file_rows(member, dataset.inputs())?,
                dataset,
            )),
            _ => None,
        };
        finish_member_metadata(member, dataset, member_metric, fine_tune_final_loss);
    }
    pruned.validate()?;

    let report = build_report(
        config,
        model.len(),
        tensors,
        dataset,
        metric_before,
        metric_after_prune,
        metric_after,
        fine_tune_epochs,
        fine_tune_final_loss,
    );
    Ok((pruned, report))
}

/// Model-file format family, for the same-family output rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelFamily {
    Gguf,
    Json,
    Bin,
}

impl ModelFamily {
    fn name(self) -> &'static str {
        match self {
            ModelFamily::Gguf => "GGUF (.gguf)",
            ModelFamily::Json => "JSON (.json)",
            ModelFamily::Bin => "binary (.bin)",
        }
    }
}

fn input_family(path: &Path, bytes: &[u8]) -> ModelFamily {
    if is_gguf(bytes) {
        ModelFamily::Gguf
    } else if has_extension(path, "json")
        || bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{')
    {
        ModelFamily::Json
    } else {
        ModelFamily::Bin
    }
}

fn output_family(path: &Path) -> ModelFamily {
    if has_extension(path, "gguf") {
        ModelFamily::Gguf
    } else if has_extension(path, "json") {
        ModelFamily::Json
    } else {
        ModelFamily::Bin
    }
}

fn has_extension(path: &Path, extension: &str) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(extension))
}

/// Prune a model file on disk and write the result to `out_path`
/// in the **same format family** as the input (GGUF in → `.gguf`
/// out, JSON → `.json`, binary → anything else); a mismatched
/// output extension is a clear error rather than a silent format
/// conversion (use `export` for that). Ensemble GGUF bundles are
/// detected and pruned member by member. Q8_0/Q4_0 quantization
/// ([`PruneConfig::quantization`]) requires GGUF in and out.
///
/// The input file is never modified: writing over the input path
/// itself is refused. On any error (malformed model, bad dataset,
/// diverged fine-tuning) nothing is written. The report carries
/// the actual input/output byte counts.
pub fn prune_file(
    model_path: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    dataset: Option<&Dataset>,
    config: &PruneConfig,
) -> Result<PruneReport> {
    config.validate()?;
    let model_path = model_path.as_ref();
    let out_path = out_path.as_ref();
    if let (Ok(input), Ok(output)) = (
        std::fs::canonicalize(model_path),
        std::fs::canonicalize(out_path),
    ) {
        if input == output {
            return shape_err(format!(
                "prune: output path {out_path:?} is the input model; \
                 choose a different --out so the original is kept"
            ));
        }
    }
    let bytes = std::fs::read(model_path)?;
    let input_bytes = bytes.len() as u64;
    let in_family = input_family(model_path, &bytes);
    let out_family = output_family(out_path);
    if in_family != out_family {
        return shape_err(format!(
            "prune: input is {} but output {out_path:?} would be {}; \
             keep the same format family (rename --out to match the input)",
            in_family.name(),
            out_family.name()
        ));
    }
    if config.quantization != Quantization::F32 && in_family != ModelFamily::Gguf {
        return shape_err(format!(
            "prune: --quantize {} needs a GGUF model in and out, input is {}; \
             export to .gguf first, then prune with quantization",
            config.quantization.name(),
            in_family.name()
        ));
    }

    let mut report = if is_ensemble_gguf(&bytes) {
        let ensemble = load_ensemble_gguf_bytes(&bytes)?;
        let (pruned, mut report) = prune_ensemble(&ensemble, dataset, config)?;
        let export = save_ensemble_gguf_quantized(out_path, &pruned, config.quantization)?;
        if config.quantization != Quantization::F32 {
            report.quantized_tensors = Some(export.quantized_tensors);
        }
        report
    } else {
        let model = load_model_any(model_path)?;
        let (pruned, mut report) = prune_model_file(&model, dataset, config)?;
        if config.quantization != Quantization::F32 {
            // Same eligibility rule as the GGUF writer (whole
            // 32-value blocks), counted here so the report can
            // never claim quantization that did not happen.
            report.quantized_tensors = Some(
                pruned
                    .params
                    .iter()
                    .filter(|p| p.data.len() >= 32 && p.data.len() % 32 == 0)
                    .count(),
            );
            save_mlp_gguf_quantized(out_path, &pruned, config.quantization)?;
        } else {
            save_model_any(out_path, &pruned)?;
        }
        report
    };
    report.input_bytes = Some(input_bytes);
    report.output_bytes = Some(std::fs::metadata(out_path)?.len());
    Ok(report)
}

// ------------------------------------------------------------ internals

fn shape_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::ShapeMismatch(msg.into()))
}

fn task_name(classification: bool) -> &'static str {
    if classification {
        "classification"
    } else {
        "regression"
    }
}

/// Eligible for pruning: 2-D `*.weight` matrices only. Biases and
/// any norm/other parameters are never touched.
fn is_prunable(param: &Param) -> bool {
    param.shape.len() == 2 && param.name.ends_with(".weight")
}

/// Zero the smallest-magnitude eligible weights in `params`.
///
/// Returns the pruned parameter copy (gradients zeroed), the keep
/// mask aligned with `params` (`false` = held at zero during
/// fine-tuning: newly pruned weights and pre-existing eligible
/// zeros alike, so achieved sparsity is preserved exactly), and
/// per-tensor sparsity entries named with `name_prefix`.
fn prune_params(
    params: &[Param],
    config: &PruneConfig,
    name_prefix: &str,
) -> Result<(Vec<Param>, Vec<Vec<bool>>, Vec<TensorSparsity>)> {
    // Groups of (param index, element index) competing together.
    let mut groups: Vec<Vec<(usize, usize)>> = Vec::new();
    match config.scope {
        PruneScope::Global => {
            let mut group = Vec::new();
            for (p, param) in params.iter().enumerate() {
                if is_prunable(param) {
                    group.extend((0..param.data.len()).map(|e| (p, e)));
                }
            }
            groups.push(group);
        }
        PruneScope::PerLayer => {
            for (p, param) in params.iter().enumerate() {
                if is_prunable(param) {
                    groups.push((0..param.data.len()).map(|e| (p, e)).collect());
                }
            }
        }
    }

    let mut pruned_marks: Vec<Vec<bool>> =
        params.iter().map(|p| vec![false; p.data.len()]).collect();
    for group in &groups {
        let existing_zeros = group
            .iter()
            .filter(|&&(p, e)| params[p].data[e] == 0.0)
            .count();
        let target_zeros = (config.sparsity * group.len() as f64).round() as usize;
        let additional = target_zeros.saturating_sub(existing_zeros);
        if additional == 0 {
            continue;
        }
        let mut candidates: Vec<(usize, usize)> = group
            .iter()
            .copied()
            .filter(|&(p, e)| params[p].data[e] != 0.0)
            .collect();
        // Smallest magnitude first; parameter/element order breaks
        // ties so the choice is deterministic and the largest
        // weights are always kept.
        candidates.sort_by(|&(pa, ea), &(pb, eb)| {
            params[pa].data[ea]
                .abs()
                .partial_cmp(&params[pb].data[eb].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(pa.cmp(&pb))
                .then(ea.cmp(&eb))
        });
        for &(p, e) in candidates.iter().take(additional) {
            pruned_marks[p][e] = true;
        }
    }

    let mut out_params = params.to_vec();
    let mut mask: Vec<Vec<bool>> = Vec::with_capacity(params.len());
    let mut tensors = Vec::with_capacity(params.len());
    for (p, param) in params.iter().enumerate() {
        let prunable = is_prunable(param);
        let nonzero_before = param.data.iter().filter(|&&v| v != 0.0).count();
        let mut pruned = 0usize;
        let mut max_pruned_magnitude: Option<f64> = None;
        for e in 0..param.data.len() {
            if pruned_marks[p][e] {
                let magnitude = param.data[e].abs() as f64;
                max_pruned_magnitude = Some(match max_pruned_magnitude {
                    Some(current) => current.max(magnitude),
                    None => magnitude,
                });
                out_params[p].data[e] = 0.0;
                pruned += 1;
            }
        }
        out_params[p].zero_grad();
        let nonzero_after = out_params[p].data.iter().filter(|&&v| v != 0.0).count();
        // Mask: eligible zeros (new or pre-existing) stay zero
        // through fine-tuning; everything else trains freely.
        mask.push(
            out_params[p]
                .data
                .iter()
                .map(|&v| !(prunable && v == 0.0))
                .collect(),
        );
        tensors.push(TensorSparsity {
            name: format!("{name_prefix}{}", param.name),
            shape: param.shape.clone(),
            prunable,
            total: param.data.len(),
            nonzero_before,
            nonzero_after,
            pruned,
            max_pruned_magnitude,
        });
    }
    Ok((out_params, mask, tensors))
}

/// Prune one member model file (no fine-tuning yet).
fn prune_member(
    model: &ModelFile,
    config: &PruneConfig,
    name_prefix: &str,
) -> Result<(ModelFile, Vec<Vec<bool>>, Vec<TensorSparsity>)> {
    let (params, mask, tensors) = prune_params(&model.params, config, name_prefix)?;
    let mut pruned = model.clone();
    pruned.params = params;
    Ok((pruned, mask, tensors))
}

/// Stored-metric honesty after pruning (see module docs).
fn finish_member_metadata(
    member: &mut ModelFile,
    dataset: Option<&Dataset>,
    member_metric_after: Option<f64>,
    fine_tune_final_loss: Option<f64>,
) {
    member.final_accuracy = match (dataset, member.classification) {
        (Some(_), true) => member_metric_after,
        _ => None,
    };
    if let Some(loss) = fine_tune_final_loss {
        member.final_loss = loss;
    }
}

/// Brief masked retraining of one member on raw rows: inputs are
/// standardized with the member's stored statistics and regression
/// targets with its target statistics, exactly as training saw
/// them. Returns the last epoch's mean loss.
fn fine_tune_member(
    member: &mut ModelFile,
    mask: &[Vec<bool>],
    dataset: &Dataset,
    config: &PruneConfig,
    seed: u64,
) -> Result<f64> {
    let inputs: Vec<Vec<f32>> = dataset
        .inputs()
        .iter()
        .map(|row| member.standardize(row))
        .collect::<Result<_>>()?;
    let network_dataset = if member.classification {
        Dataset::classification(inputs, dataset.labels().to_vec())?
    } else {
        let targets: Vec<Vec<f32>> = if member.target_mean.is_empty() {
            dataset.targets().to_vec()
        } else {
            dataset
                .targets()
                .iter()
                .map(|row| {
                    row.iter()
                        .zip(&member.target_mean)
                        .zip(&member.target_std)
                        .map(|((y, m), s)| (y - m) / s)
                        .collect()
                })
                .collect()
        };
        Dataset::regression(inputs, targets)?
    };
    let mut mlp = member.to_mlp()?;
    let loss = fine_tune(
        &mut mlp,
        mask,
        &network_dataset,
        member.classification,
        config,
        seed,
    )?;
    for (dst, src) in member.params.iter_mut().zip(mlp.params()) {
        dst.data.copy_from_slice(&src.data);
        dst.zero_grad();
    }
    Ok(loss)
}

/// Masked AdamW retraining on a network-space dataset. Masked
/// gradients are zeroed before every optimizer step and masked
/// values re-zeroed after it, so pruned weights stay at exactly
/// zero no matter what the optimizer state does.
fn fine_tune(
    model: &mut Mlp,
    mask: &[Vec<bool>],
    dataset: &Dataset,
    classification: bool,
    config: &PruneConfig,
    seed: u64,
) -> Result<f64> {
    if mask.len() != model.params().len()
        || mask
            .iter()
            .zip(model.params())
            .any(|(m, p)| m.len() != p.data.len())
    {
        return shape_err("prune: fine-tune mask does not match the model parameters");
    }
    let batch_size = config.batch_size.min(dataset.len());
    let mut loader = DataLoader::new(dataset.clone(), batch_size, true, seed)?;
    let mut optimizer = AdamW::new(config.lr);
    let mut final_loss = 0.0f64;
    for epoch in 0..config.fine_tune_epochs {
        let mut total_loss = 0.0f64;
        let mut total_samples = 0usize;
        for batch in loader.batches() {
            let mut tape = Tape::new();
            let x = tape.leaf(batch.x.clone(), vec![batch.batch, batch.input_dim])?;
            let (output, leaf_ids) = model.forward(&mut tape, x)?;
            let loss = if classification {
                tape.softmax_cross_entropy(output, &batch.labels)?
            } else {
                tape.mse(output, &batch.y)?
            };
            let loss_value = tape.scalar(loss)?;
            if !loss_value.is_finite() {
                return shape_err(format!(
                    "prune: fine-tuning diverged (non-finite loss in epoch {}); \
                     try a lower --lr or fewer --epochs",
                    epoch + 1
                ));
            }
            total_loss += loss_value as f64 * batch.batch as f64;
            total_samples += batch.batch;

            tape.backward(loss)?;
            model.zero_grad();
            model.collect_grads(&tape, &leaf_ids)?;
            // Masked weights get no gradient and no update.
            for (param, param_mask) in model.params_mut().iter_mut().zip(mask) {
                for (grad, &keep) in param.grad.iter_mut().zip(param_mask) {
                    if !keep {
                        *grad = 0.0;
                    }
                }
            }
            optimizer.step(model.params_mut());
            // Belt and braces: whatever the optimizer did, masked
            // weights are exactly zero before the next forward.
            for (param, param_mask) in model.params_mut().iter_mut().zip(mask) {
                for (value, &keep) in param.data.iter_mut().zip(param_mask) {
                    if !keep {
                        *value = 0.0;
                    }
                }
            }
        }
        final_loss = total_loss / total_samples as f64;
        if !final_loss.is_finite() {
            return shape_err(format!(
                "prune: fine-tuning diverged (non-finite loss in epoch {}); \
                 try a lower --lr or fewer --epochs",
                epoch + 1
            ));
        }
    }
    validate_params(model.params()).map_err(|_| {
        Error::ShapeMismatch(
            "prune: fine-tuning produced non-finite weights; \
             try a lower --lr or fewer --epochs"
                .into(),
        )
    })?;
    Ok(final_loss)
}

/// All parameter values finite, with the offending tensor named —
/// a malformed model must fail clearly, not prune NaNs into a
/// plausible-looking report.
fn validate_params(params: &[Param]) -> Result<()> {
    for param in params {
        // A hand-assembled or corrupted Param can carry data that
        // does not match its shape; `ModelFile::to_mlp` copies by
        // shape and would panic, so reject it here first.
        let expected = param
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d));
        if expected != Some(param.data.len()) {
            return shape_err(format!(
                "prune: parameter {:?} has {} values for shape {:?}; \
                 the model file is malformed",
                param.name,
                param.data.len(),
                param.shape
            ));
        }
        if let Some(&value) = param.data.iter().find(|v| !v.is_finite()) {
            return shape_err(format!(
                "prune: parameter {:?} contains a non-finite value ({value}); \
                 the model file is malformed or training diverged",
                param.name
            ));
        }
    }
    Ok(())
}

/// Structural validation of a single model file, mirroring the
/// ensemble member rules. Returns `(input_dim, output_dim)`.
fn validate_model_file(model: &ModelFile) -> Result<(usize, usize)> {
    if model.sizes.len() < 2 || model.sizes.contains(&0) {
        return shape_err(format!(
            "prune: model sizes must be at least [input, output] with no zeros, got {:?}",
            model.sizes
        ));
    }
    let input_dim = model.sizes[0];
    let output_dim = *model.sizes.last().expect("sizes non-empty");
    if model.classification && output_dim < 2 {
        return shape_err(format!(
            "prune: classification model output dimension must be at least 2, got {output_dim}"
        ));
    }
    if !model.feature_names.is_empty() && model.feature_names.len() != input_dim {
        return shape_err(format!(
            "prune: model stores {} feature names for input dimension {input_dim}",
            model.feature_names.len()
        ));
    }
    if model.mean.len() != input_dim || model.std.len() != input_dim {
        return shape_err(format!(
            "prune: model standardization mean/std lengths {}/{} do not match \
             input dimension {input_dim}",
            model.mean.len(),
            model.std.len()
        ));
    }
    if model.mean.iter().any(|v| !v.is_finite())
        || model.std.iter().any(|v| !v.is_finite() || *v == 0.0)
    {
        return shape_err("prune: model standardization mean/std must be finite with non-zero std");
    }
    if model.classification {
        if !model.target_mean.is_empty() || !model.target_std.is_empty() {
            return shape_err("prune: classification model must not carry target standardization");
        }
    } else {
        let target_ok = (model.target_mean.is_empty() && model.target_std.is_empty())
            || (model.target_mean.len() == output_dim && model.target_std.len() == output_dim);
        if !target_ok {
            return shape_err(format!(
                "prune: target standardization mean/std lengths {}/{} must both be \
                 empty or both match output dimension {output_dim}",
                model.target_mean.len(),
                model.target_std.len()
            ));
        }
        if model.target_mean.iter().any(|v| !v.is_finite())
            || model.target_std.iter().any(|v| !v.is_finite() || *v == 0.0)
        {
            return shape_err("prune: target standardization must be finite with non-zero std");
        }
    }
    if model.final_loss.is_nan() {
        return shape_err("prune: model final_loss is NaN; the model file is malformed");
    }
    if let Some(accuracy) = model.final_accuracy {
        if !accuracy.is_finite() {
            return shape_err(format!(
                "prune: model final_accuracy {accuracy} is not finite"
            ));
        }
    }
    validate_params(&model.params)?; // lengths/finiteness before to_mlp copies by shape
    model.to_mlp()?; // architecture vs parameter names/shapes
    Ok((input_dim, output_dim))
}

/// Dataset-side checks: task/dimension agreement, caps, finiteness.
/// `classification` is `None` for a bare MLP, where the dataset
/// kind itself picks the task.
fn validate_dataset(
    dataset: &Dataset,
    classification: Option<bool>,
    input_dim: usize,
    output_dim: usize,
    config: &PruneConfig,
    members: usize,
) -> Result<()> {
    if let Some(expected) = classification {
        if expected != dataset.is_classification() {
            return shape_err(format!(
                "prune: model is a {} model but the dataset is {}",
                task_name(expected),
                task_name(dataset.is_classification())
            ));
        }
    }
    if dataset.input_dim() != input_dim {
        return shape_err(format!(
            "prune: model expects {input_dim} features, dataset has {} columns",
            dataset.input_dim()
        ));
    }
    if dataset.is_classification() {
        if output_dim < 2 {
            return shape_err(format!(
                "prune: classification needs a model with at least 2 outputs, got \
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
            "prune: model outputs {output_dim} values but the dataset has {} target columns",
            dataset.target_dim()
        ));
    }
    let rows = dataset.len();
    if rows > MAX_PRUNE_ROWS {
        return shape_err(format!(
            "prune: {rows} rows exceeds the limit of {MAX_PRUNE_ROWS} rows"
        ));
    }
    let cells = rows as u64 * dataset.input_dim() as u64;
    if cells > MAX_PRUNE_CELLS as u64 {
        return shape_err(format!(
            "prune: dataset has {cells} cells ({rows} rows x {} features), \
             limit is {MAX_PRUNE_CELLS}",
            dataset.input_dim()
        ));
    }
    let work = (rows as u64)
        .checked_mul(members.max(1) as u64)
        .and_then(|w| w.checked_mul(3 + config.fine_tune_epochs as u64));
    match work {
        Some(work) if work <= MAX_PRUNE_WORK => {}
        _ => {
            return shape_err(format!(
                "prune: {rows} rows x {members} member(s) x (3 + {} fine-tune \
                 epochs) exceeds the work limit of {MAX_PRUNE_WORK} row-passes; \
                 use fewer rows or --epochs",
                config.fine_tune_epochs
            ));
        }
    }
    for (r, row) in dataset.inputs().iter().enumerate() {
        if let Some(c) = row.iter().position(|v| !v.is_finite()) {
            return shape_err(format!(
                "prune: input row {r} column {c} is not finite ({})",
                row[c]
            ));
        }
    }
    for (r, row) in dataset.targets().iter().enumerate() {
        if let Some(c) = row.iter().position(|v| !v.is_finite()) {
            return shape_err(format!(
                "prune: target row {r} column {c} is not finite ({})",
                row[c]
            ));
        }
    }
    Ok(())
}

/// Accuracy (argmax, earliest class wins ties) or RMSE over all
/// target values, accumulated in `f64`. Predictions are validated
/// finite by the predict helpers.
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

fn validate_predictions(predictions: &[Vec<f32>], rows: usize) -> Result<()> {
    if predictions.len() != rows {
        return shape_err(format!(
            "prune: predictor returned {} rows, expected {rows}",
            predictions.len()
        ));
    }
    for (r, row) in predictions.iter().enumerate() {
        if let Some(c) = row.iter().position(|v| !v.is_finite()) {
            return shape_err(format!(
                "prune: prediction row {r} column {c} is not finite ({}); \
                 the model diverged on this data",
                row[c]
            ));
        }
    }
    Ok(())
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
    validate_predictions(&outputs, rows.len())?;
    Ok(outputs)
}

/// Raw rows through a model file's predict path (standardize →
/// MLP → un-standardize regression outputs).
fn predict_model_file_rows(model: &ModelFile, rows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let mlp = model.to_mlp()?;
    let standardized: Vec<Vec<f32>> = rows
        .iter()
        .map(|row| model.standardize(row))
        .collect::<Result<_>>()?;
    let outputs = predict_mlp_rows(&mlp, &standardized)?;
    Ok(outputs
        .iter()
        .map(|row| model.display_outputs(row))
        .collect())
}

/// Raw rows through an ensemble's averaged predict path.
fn predict_ensemble_rows(model: &EnsembleModel, rows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let mut outputs = Vec::with_capacity(rows.len());
    for chunk in rows.chunks(PREDICT_CHUNK) {
        outputs.extend(model.predict_batch(chunk)?);
    }
    validate_predictions(&outputs, rows.len())?;
    Ok(outputs)
}

#[allow(clippy::too_many_arguments)]
fn build_report(
    config: &PruneConfig,
    members: usize,
    tensors: Vec<TensorSparsity>,
    dataset: Option<&Dataset>,
    metric_before: Option<f64>,
    metric_after_prune: Option<f64>,
    metric_after: Option<f64>,
    fine_tune_epochs: usize,
    fine_tune_final_loss: Option<f64>,
) -> PruneReport {
    let eligible: Vec<&TensorSparsity> = tensors.iter().filter(|t| t.prunable).collect();
    let eligible_total: usize = eligible.iter().map(|t| t.total).sum();
    let eligible_nonzero_before: usize = eligible.iter().map(|t| t.nonzero_before).sum();
    let eligible_nonzero_after: usize = eligible.iter().map(|t| t.nonzero_after).sum();
    let overall_total: usize = tensors.iter().map(|t| t.total).sum();
    let overall_nonzero_before: usize = tensors.iter().map(|t| t.nonzero_before).sum();
    let overall_nonzero_after: usize = tensors.iter().map(|t| t.nonzero_after).sum();
    PruneReport {
        target_sparsity: config.sparsity,
        scope: config.scope,
        members,
        pruned_count: tensors.iter().map(|t| t.pruned).sum(),
        sparsity_before: sparsity_of(eligible_total, eligible_nonzero_before),
        sparsity_after: sparsity_of(eligible_total, eligible_nonzero_after),
        overall_sparsity_before: sparsity_of(overall_total, overall_nonzero_before),
        overall_sparsity_after: sparsity_of(overall_total, overall_nonzero_after),
        eligible_total,
        eligible_nonzero_before,
        eligible_nonzero_after,
        overall_total,
        overall_nonzero_before,
        overall_nonzero_after,
        metric: dataset.map(|d| {
            if d.is_classification() {
                PruneMetric::Accuracy
            } else {
                PruneMetric::Rmse
            }
        }),
        metric_before,
        metric_after_prune,
        metric_after,
        eval_rows: dataset.map(|d| d.len()),
        fine_tune_epochs,
        fine_tune_final_loss,
        input_bytes: None,
        output_bytes: None,
        quantization: config.quantization,
        quantized_tensors: None,
        tensors,
    }
}

/// Per-member fine-tune seed: splitmix64 mixing of the run seed
/// with the member index (same derivation style as `explain`).
fn derive_seed(seed: u64, member: usize) -> u64 {
    let mut z = seed
        ^ (member as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// JSON string literal with the escapes JSON requires (kept local
/// so this module stands alone, like `explain`).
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

/// Finite `f64` as a JSON number (same formatting as `explain`).
fn json_number(value: f64) -> String {
    debug_assert!(
        value.is_finite(),
        "prune report numbers are finite by construction"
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

fn json_opt_number(value: Option<f64>) -> String {
    match value {
        Some(value) => json_number(value),
        None => "null".to_string(),
    }
}

fn json_opt_usize(value: Option<usize>) -> String {
    match value {
        Some(value) => value.to_string(),
        None => "null".to_string(),
    }
}

fn json_opt_u64(value: Option<u64>) -> String {
    match value {
        Some(value) => value.to_string(),
        None => "null".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_validation_names_limits() {
        assert!(PruneConfig::default().validate().is_ok());
        for bad in [-0.1, 0.96, 50.0, f64::NAN, f64::INFINITY] {
            let err = PruneConfig::default()
                .with_sparsity(bad)
                .validate()
                .unwrap_err()
                .to_string();
            assert!(err.contains("sparsity"), "{err}");
        }
        assert!(PruneConfig::default().with_sparsity(0.0).validate().is_ok());
        assert!(PruneConfig::default()
            .with_sparsity(MAX_SPARSITY)
            .validate()
            .is_ok());
        let err = PruneConfig::default()
            .with_fine_tune_epochs(MAX_FINE_TUNE_EPOCHS + 1)
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err.contains("epochs"), "{err}");
    }

    #[test]
    fn scope_names_round_trip() {
        assert_eq!(PruneScope::from_name("global"), Some(PruneScope::Global));
        assert_eq!(
            PruneScope::from_name("per-layer"),
            Some(PruneScope::PerLayer)
        );
        assert_eq!(PruneScope::from_name("random"), None);
    }
}
