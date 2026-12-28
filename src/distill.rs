//! Knowledge distillation: ensemble (or single MLP) teacher -> one
//! smaller student MLP, for tabular classification.
//!
//! The teacher is either a bagged [`EnsembleModel`] (its prediction
//! is the mean softmax probability across members, exactly as
//! [`EnsembleModel::predict_proba`] computes it) or a single
//! classification [`ModelFile`]. The student is a fresh
//! single-hidden-layer [`Mlp`] (`[input_dim, hidden, classes]`,
//! AdamW) trained on **raw** feature rows to match the teacher's
//! softened class distribution, optionally mixed with hard-label
//! cross-entropy when labels are available (Hinton-style):
//!
//! ```text
//! q_T  ∝  p_teacher^(1/T)                      (softened teacher)
//! loss =  alpha * T^2 * CE(q_T, softmax(z/T))  (soft term)
//!       + (1 - alpha) * CE(label, softmax(z))  (hard term, if labels)
//! ```
//!
//! `alpha` is the weight on the **soft** term. Temperature is
//! applied to the teacher's averaged probability distribution
//! (`p^(1/T)` renormalized, which for a single MLP is identical to
//! `softmax(logits / T)`); the `T^2` factor keeps the soft gradient
//! magnitude roughly temperature-independent, as in the original
//! distillation formulation. Rows do not need labels: without them
//! the hard term is dropped, the effective alpha becomes 1.0, and
//! the report says so (`labels_used: false`,
//! `alpha_effective: 1.0`) instead of silently changing the
//! objective. `alpha = 0` without labels is an error, since nothing
//! would be left to train on.
//!
//! The student carries its **own** standardization: per-feature
//! mean/std computed from the distillation rows (constant features
//! get std 1), stored in the returned [`ModelFile`] alongside the
//! teacher's feature/class/label names. So the student predicts on
//! raw rows through the usual model-file path, regardless of how
//! each ensemble member standardized its own inputs. Teacher
//! probabilities are computed once, up front, on the raw rows.
//!
//! Everything is deterministic for a given [`DistillConfig::seed`]
//! (student weight init and per-epoch batch shuffling both derive
//! from it). Caps and a work budget (rows x (teacher members +
//! epochs), mirroring [`crate::cv`] / [`crate::prune`]) keep a
//! typo'd flag from launching an unbounded run.
//!
//! Entry points:
//!
//! - [`distill_file`] — teacher file on disk (ensemble GGUF bundle
//!   or single MLP `.gguf` / `.json` / binary) + CSV data -> student
//!   file, format chosen by the output extension exactly like
//!   `train` ([`crate::checkpoint::save_model_any`]: `.gguf` writes
//!   a single-MLP `mmte-mlp` GGUF, `.json` JSON, anything else the
//!   binary model format). This is what a CLI
//!   `distill --teacher <in> --data <csv> --out <student>
//!   [--temperature T] [--alpha A] [--hidden H] [--epochs N]
//!   [--lr R] [--seed S]` wires to.
//! - [`distill_ensemble`] / [`distill_single`] /
//!   [`distill_teacher`] — in-memory teachers on raw rows with
//!   optional labels.
//! - [`load_teacher`] + [`load_distill_csv`] — the two halves of
//!   [`distill_file`], exposed so a CLI can resolve flags (e.g. a
//!   `--label` override) between loading and training.
//!
//! CSV convention for [`load_distill_csv`]: feature columns are the
//! teacher's feature names (in teacher order; extra CSV columns are
//! ignored). The label column is the teacher's label name when that
//! column is present, otherwise a `label` column when present and
//! not itself a feature; with neither, the CSV is treated as
//! unlabeled transfer data. Label values may be teacher class names
//! or numeric class ids. A labeled CSV must contain at least two
//! classes (the shared CSV loader's rule).
//!
//! Classification only: a regression teacher is a clear error, not
//! a silently different objective. Report metrics (teacher/student
//! accuracy, agreement, KL) are measured on the distillation rows
//! themselves — a training score, not held-out evidence; judge the
//! student on held-out data with [`crate::evaluate`] for that.

use std::path::Path;

use crate::checkpoint::{load_model_any, save_model_any, ModelFile};
use crate::data::Dataset;
use crate::ensemble::{is_ensemble_gguf, load_ensemble_gguf_bytes, EnsembleModel};
use crate::error::{shape_err, Result};
use crate::formats::{classification_from_csv_str_labeled, csv_columns, csv_feature_rows};
use crate::nn::{Activation, Mlp};
use crate::optim::{AdamW, Optimizer};
use crate::rng::Rng;
use crate::tape::Tape;
use crate::tune::{MAX_BATCH_SIZE, MAX_EPOCHS, MAX_HIDDEN, MAX_LR};

/// Maximum distillation temperature. Beyond this the softened
/// distribution is effectively uniform and carries no signal.
pub const MAX_TEMPERATURE: f32 = 100.0;
/// Maximum dataset rows accepted for one distillation run.
pub const MAX_DISTILL_ROWS: usize = 1_000_000;
/// Maximum dataset cells (`rows * features`, and likewise
/// `rows * classes` for the soft targets) accepted.
pub const MAX_DISTILL_CELLS: usize = 16 * 1024 * 1024;
/// Work budget in row-passes: `rows * (teacher members + epochs)`
/// must not exceed this (teacher inference once per member, then
/// one student pass per epoch), so a typo'd `--epochs` cannot
/// launch an unbounded run. At the defaults (100 epochs, 5-member
/// teacher) this allows about 190,000 rows.
pub const MAX_DISTILL_WORK: u64 = 20_000_000;
/// Maximum distillation CSV size in bytes.
pub const MAX_DISTILL_CSV_BYTES: usize = 256 * 1024 * 1024;

/// Rows per predictor call, bounding the flat batch handed to the
/// tape (same chunking as `explain` / `prune`).
const PREDICT_CHUNK: usize = 4096;

/// Distillation configuration. `DistillConfig::default()` is
/// temperature 2, alpha 0.7 (soft-term weight), a 32-wide student
/// trained for 100 epochs at lr 0.01; override fields as needed,
/// e.g. `DistillConfig { hidden: 16, ..Default::default() }`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistillConfig {
    /// Softening temperature `T`, finite and in
    /// `(0, MAX_TEMPERATURE]` (default 2). `T = 1` matches the
    /// teacher distribution as-is; higher values expose more of the
    /// teacher's relative class preferences.
    pub temperature: f32,
    /// Weight on the soft (teacher-matching) term, finite and in
    /// `[0, 1]` (default 0.7); `1 - alpha` weights hard-label
    /// cross-entropy when labels are present. A fraction, not a
    /// percent.
    pub alpha: f32,
    /// Student hidden-layer width, 1..=[`crate::tune::MAX_HIDDEN`]
    /// (default 32).
    pub hidden: usize,
    /// Student training epochs, 1..=[`crate::tune::MAX_EPOCHS`]
    /// (default 100).
    pub epochs: usize,
    /// AdamW learning rate, finite and in `(0, crate::tune::MAX_LR]`
    /// (default 0.01).
    pub lr: f32,
    /// Mini-batch size, 1..=[`crate::tune::MAX_BATCH_SIZE`]
    /// (default 32).
    pub batch_size: usize,
    /// Seed for student weight init and batch shuffling
    /// (default 42).
    pub seed: u64,
    /// Student hidden-layer activation (default ReLU, like
    /// ensemble members).
    pub activation: Activation,
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            temperature: 2.0,
            alpha: 0.7,
            hidden: 32,
            epochs: 100,
            lr: 0.01,
            batch_size: 32,
            seed: 42,
            activation: Activation::Relu,
        }
    }
}

impl DistillConfig {
    /// Set the softening temperature (`(0, MAX_TEMPERATURE]`).
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }

    /// Set the soft-term weight alpha (`[0, 1]`).
    pub fn with_alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set the student hidden-layer width.
    pub fn with_hidden(mut self, hidden: usize) -> Self {
        self.hidden = hidden;
        self
    }

    /// Set the student training epochs.
    pub fn with_epochs(mut self, epochs: usize) -> Self {
        self.epochs = epochs;
        self
    }

    /// Set the AdamW learning rate.
    pub fn with_lr(mut self, lr: f32) -> Self {
        self.lr = lr;
        self
    }

    /// Set the mini-batch size.
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Set the init/shuffle seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the student hidden-layer activation.
    pub fn with_activation(mut self, activation: Activation) -> Self {
        self.activation = activation;
        self
    }

    /// Check every cap and range, with an error naming the
    /// offending value and its limit. The distill calls run this
    /// before doing any work; dataset/teacher-dependent checks
    /// (alpha without labels, work budget, dimensions) happen
    /// there.
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite()
            || self.temperature <= 0.0
            || self.temperature > MAX_TEMPERATURE
        {
            return shape_err(format!(
                "distill: temperature must be finite and in (0, {MAX_TEMPERATURE}], got {}",
                self.temperature
            ));
        }
        if !self.alpha.is_finite() || self.alpha < 0.0 || self.alpha > 1.0 {
            return shape_err(format!(
                "distill: alpha must be a finite fraction in [0, 1], got {} \
                 (note: 0.7 means 70% soft-term weight, not 70)",
                self.alpha
            ));
        }
        if self.hidden == 0 || self.hidden > MAX_HIDDEN {
            return shape_err(format!(
                "distill: hidden size must be in 1..={MAX_HIDDEN}, got {}",
                self.hidden
            ));
        }
        if self.epochs == 0 || self.epochs > MAX_EPOCHS {
            return shape_err(format!(
                "distill: epochs must be in 1..={MAX_EPOCHS}, got {}",
                self.epochs
            ));
        }
        if !self.lr.is_finite() || self.lr <= 0.0 || self.lr > MAX_LR {
            return shape_err(format!(
                "distill: learning rate must be finite and in (0, {MAX_LR}], got {}",
                self.lr
            ));
        }
        if self.batch_size == 0 || self.batch_size > MAX_BATCH_SIZE {
            return shape_err(format!(
                "distill: batch_size must be in 1..={MAX_BATCH_SIZE}, got {}",
                self.batch_size
            ));
        }
        Ok(())
    }
}

/// A distillation teacher: a bagged ensemble (averaged
/// probabilities) or one classification MLP. Load from disk with
/// [`load_teacher`], or wrap an in-memory model directly.
#[derive(Debug, Clone)]
pub enum DistillTeacher {
    Ensemble(EnsembleModel),
    Single(ModelFile),
}

impl DistillTeacher {
    /// `"ensemble"` or `"single"`, for reports and CLI rendering.
    pub fn kind(&self) -> &'static str {
        match self {
            DistillTeacher::Ensemble(_) => "ensemble",
            DistillTeacher::Single(_) => "single",
        }
    }

    /// Teacher member count (1 for a single MLP).
    pub fn members(&self) -> usize {
        match self {
            DistillTeacher::Ensemble(ensemble) => ensemble.len(),
            DistillTeacher::Single(_) => 1,
        }
    }

    /// Total teacher parameter count across all members.
    pub fn param_count(&self) -> usize {
        match self {
            DistillTeacher::Ensemble(ensemble) => ensemble.param_count(),
            DistillTeacher::Single(model) => model.param_count(),
        }
    }

    /// True for classification, false for regression (which
    /// distillation rejects). `false` for an empty ensemble, which
    /// validation rejects before any prediction.
    pub fn classification(&self) -> bool {
        match self {
            DistillTeacher::Ensemble(ensemble) => ensemble.classification().unwrap_or(false),
            DistillTeacher::Single(model) => model.classification,
        }
    }

    /// Input (feature) dimension.
    pub fn input_dim(&self) -> usize {
        match self {
            DistillTeacher::Ensemble(ensemble) => ensemble.input_dim().unwrap_or(0),
            DistillTeacher::Single(model) => model.sizes.first().copied().unwrap_or(0),
        }
    }

    /// Output dimension (class count for classification).
    pub fn output_dim(&self) -> usize {
        match self {
            DistillTeacher::Ensemble(ensemble) => ensemble.output_dim().unwrap_or(0),
            DistillTeacher::Single(model) => model.sizes.last().copied().unwrap_or(0),
        }
    }

    /// Feature names as stored (may be empty for a hand-built
    /// model; the student then gets `feature_0…` defaults).
    pub fn feature_names(&self) -> &[String] {
        match self {
            DistillTeacher::Ensemble(ensemble) => ensemble
                .members
                .first()
                .map(|m| m.feature_names.as_slice())
                .unwrap_or(&[]),
            DistillTeacher::Single(model) => &model.feature_names,
        }
    }

    /// Class names as stored (empty for regression, or for a
    /// hand-built classification model).
    pub fn class_names(&self) -> &[String] {
        match self {
            DistillTeacher::Ensemble(ensemble) => ensemble
                .members
                .first()
                .map(|m| m.class_names.as_slice())
                .unwrap_or(&[]),
            DistillTeacher::Single(model) => &model.class_names,
        }
    }

    /// Label column name as stored (may be empty).
    pub fn label_name(&self) -> &str {
        match self {
            DistillTeacher::Ensemble(ensemble) => ensemble
                .members
                .first()
                .map(|m| m.label_name.as_str())
                .unwrap_or(""),
            DistillTeacher::Single(model) => &model.label_name,
        }
    }

    /// Teacher class probabilities for raw rows: mean softmax
    /// across ensemble members, or the single model's softmax.
    /// Classification teachers only.
    pub fn predict_proba_batch(&self, rows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        match self {
            DistillTeacher::Ensemble(ensemble) => ensemble.predict_proba_batch(rows),
            DistillTeacher::Single(model) => {
                validate_single_teacher(model)?;
                let mlp = model.to_mlp()?;
                let mut out = Vec::with_capacity(rows.len());
                for chunk in rows.chunks(PREDICT_CHUNK) {
                    let mut flat = Vec::with_capacity(chunk.len() * model.sizes[0]);
                    for row in chunk {
                        flat.extend(model.standardize(row)?);
                    }
                    let logits = mlp.predict(&flat, chunk.len())?;
                    let classes = model.sizes[model.sizes.len() - 1];
                    for row_logits in logits.chunks(classes) {
                        if row_logits.iter().any(|v| !v.is_finite()) {
                            return shape_err(
                                "distill: teacher produced non-finite logits; \
                                 check the teacher weights and input scaling",
                            );
                        }
                        out.push(softmax(row_logits));
                    }
                }
                Ok(out)
            }
        }
    }

    /// Check the teacher is a well-formed classification model
    /// with at least two classes. The distill calls run this
    /// first; exposed so a CLI can fail fast after loading.
    pub fn validate(&self) -> Result<()> {
        match self {
            DistillTeacher::Ensemble(ensemble) => {
                ensemble.validate()?;
                if !self.classification() {
                    return shape_err(
                        "distill: teacher is a regression ensemble; distillation \
                         is for classification teachers (soft class probabilities)",
                    );
                }
            }
            DistillTeacher::Single(model) => validate_single_teacher(model)?,
        }
        if self.output_dim() < 2 {
            return shape_err(format!(
                "distill: teacher has {} output(s); classification distillation \
                 needs at least 2 classes",
                self.output_dim()
            ));
        }
        Ok(())
    }
}

/// Load a teacher from disk: an `mmte-ensemble` GGUF bundle
/// becomes [`DistillTeacher::Ensemble`]; anything else is loaded
/// as a single MLP model file (`.gguf` / `.json` / binary, via
/// [`load_model_any`]). The teacher is validated as a
/// classification model, so a regression teacher fails here with
/// a clear error rather than midway through training.
pub fn load_teacher(path: impl AsRef<Path>) -> Result<DistillTeacher> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)?;
    let teacher = if is_ensemble_gguf(&bytes) {
        DistillTeacher::Ensemble(load_ensemble_gguf_bytes(&bytes)?)
    } else {
        DistillTeacher::Single(load_model_any(path)?)
    };
    teacher.validate()?;
    Ok(teacher)
}

/// Outcome of one distillation run. Metrics are measured on the
/// distillation rows (a training score, not held-out evidence).
/// Render with [`Self::to_text`] for humans or [`Self::to_json`]
/// for CLI `--json` / FFI consumers.
#[derive(Debug, Clone, PartialEq)]
pub struct DistillReport {
    /// `"ensemble"` or `"single"`.
    pub teacher_kind: &'static str,
    /// Teacher members distilled (1 for a single MLP).
    pub teacher_members: usize,
    /// Rows distilled on.
    pub rows: usize,
    /// Feature dimension.
    pub features: usize,
    /// Class count.
    pub classes: usize,
    /// Whether hard labels were present and used.
    pub labels_used: bool,
    /// Requested temperature / alpha, echoed from the config.
    pub temperature: f32,
    pub alpha: f32,
    /// Alpha actually applied: `alpha` when labels were used,
    /// 1.0 (soft term only) when they were not.
    pub alpha_effective: f32,
    /// Student hidden width, epochs, learning rate, seed.
    pub hidden: usize,
    pub epochs: usize,
    pub lr: f32,
    pub seed: u64,
    /// Student architecture, `[features, hidden, classes]`.
    pub student_sizes: Vec<usize>,
    /// Parameter counts: whole teacher vs the one student.
    pub teacher_params: usize,
    pub student_params: usize,
    /// Final objective on the distillation rows:
    /// `alpha_effective * T^2 * soft_cross_entropy
    ///  + (1 - alpha_effective) * hard_cross_entropy`.
    pub final_loss: f64,
    /// Final mean `CE(q_T, softmax(z / T))` (unscaled, before the
    /// `T^2` factor), softened teacher vs student.
    pub soft_cross_entropy: f64,
    /// Final mean hard-label cross-entropy (labels only).
    pub hard_cross_entropy: Option<f64>,
    /// Teacher / student accuracy on the distillation rows
    /// (labels only).
    pub teacher_accuracy: Option<f64>,
    pub student_accuracy: Option<f64>,
    /// Fraction of rows where student and teacher argmax agree.
    pub agreement: f64,
    /// Mean `KL(teacher || student)` at temperature 1.
    pub mean_kl: f64,
    /// Teacher file size in bytes ([`distill_file`] only).
    pub teacher_bytes: Option<u64>,
    /// Student file size in bytes ([`distill_file`] only).
    pub output_bytes: Option<u64>,
}

impl DistillReport {
    /// Human-readable report: teacher -> student shape, objective,
    /// and agreement/accuracy numbers with the honest
    /// training-score note.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "distill report: {} teacher ({} member{}, {} params) -> student {:?} ({} params)\n",
            self.teacher_kind,
            self.teacher_members,
            if self.teacher_members == 1 { "" } else { "s" },
            self.teacher_params,
            self.student_sizes,
            self.student_params
        ));
        out.push_str(&format!(
            "data: {} rows, {} features, {} classes, labels {}\n",
            self.rows,
            self.features,
            self.classes,
            if self.labels_used {
                "used"
            } else {
                "not provided (soft targets only)"
            }
        ));
        out.push_str(&format!(
            "objective: temperature {}, alpha {} (effective {}), {} epochs, lr {}, seed {}\n",
            self.temperature, self.alpha, self.alpha_effective, self.epochs, self.lr, self.seed
        ));
        out.push_str(&format!(
            "final loss {:.6} (soft cross-entropy {:.6}",
            self.final_loss, self.soft_cross_entropy
        ));
        if let Some(hard) = self.hard_cross_entropy {
            out.push_str(&format!(", hard cross-entropy {hard:.6}"));
        }
        out.push_str(")\n");
        out.push_str(&format!(
            "teacher/student agreement {:.1}%, mean KL(teacher||student) {:.6}\n",
            self.agreement * 100.0,
            self.mean_kl
        ));
        if let (Some(teacher), Some(student)) = (self.teacher_accuracy, self.student_accuracy) {
            out.push_str(&format!(
                "accuracy on distillation rows: teacher {:.1}%, student {:.1}%\n",
                teacher * 100.0,
                student * 100.0
            ));
        }
        if let (Some(teacher_bytes), Some(output_bytes)) = (self.teacher_bytes, self.output_bytes) {
            out.push_str(&format!(
                "file size: teacher {teacher_bytes} -> student {output_bytes} bytes\n"
            ));
        }
        out.push_str(
            "note: metrics above are on the distillation rows (a training score, \
             not held-out evidence); judge the student on held-out data.\n",
        );
        out
    }

    /// Compact JSON rendering for CLI `--json` / FFI consumers.
    /// Absent values (no labels, in-memory run) are `null`. All
    /// numbers are finite by construction.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"teacher_kind\":");
        out.push_str(&json_escape(self.teacher_kind));
        out.push_str(",\"teacher_members\":");
        out.push_str(&self.teacher_members.to_string());
        out.push_str(",\"rows\":");
        out.push_str(&self.rows.to_string());
        out.push_str(",\"features\":");
        out.push_str(&self.features.to_string());
        out.push_str(",\"classes\":");
        out.push_str(&self.classes.to_string());
        out.push_str(",\"labels_used\":");
        out.push_str(if self.labels_used { "true" } else { "false" });
        out.push_str(",\"temperature\":");
        out.push_str(&json_number(self.temperature as f64));
        out.push_str(",\"alpha\":");
        out.push_str(&json_number(self.alpha as f64));
        out.push_str(",\"alpha_effective\":");
        out.push_str(&json_number(self.alpha_effective as f64));
        out.push_str(",\"hidden\":");
        out.push_str(&self.hidden.to_string());
        out.push_str(",\"epochs\":");
        out.push_str(&self.epochs.to_string());
        out.push_str(",\"lr\":");
        out.push_str(&json_number(self.lr as f64));
        out.push_str(",\"seed\":");
        out.push_str(&self.seed.to_string());
        out.push_str(",\"student_sizes\":[");
        for (i, size) in self.student_sizes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&size.to_string());
        }
        out.push(']');
        out.push_str(",\"teacher_params\":");
        out.push_str(&self.teacher_params.to_string());
        out.push_str(",\"student_params\":");
        out.push_str(&self.student_params.to_string());
        out.push_str(",\"final_loss\":");
        out.push_str(&json_number(self.final_loss));
        out.push_str(",\"soft_cross_entropy\":");
        out.push_str(&json_number(self.soft_cross_entropy));
        out.push_str(",\"hard_cross_entropy\":");
        out.push_str(&json_opt_number(self.hard_cross_entropy));
        out.push_str(",\"teacher_accuracy\":");
        out.push_str(&json_opt_number(self.teacher_accuracy));
        out.push_str(",\"student_accuracy\":");
        out.push_str(&json_opt_number(self.student_accuracy));
        out.push_str(",\"agreement\":");
        out.push_str(&json_number(self.agreement));
        out.push_str(",\"mean_kl\":");
        out.push_str(&json_number(self.mean_kl));
        out.push_str(",\"teacher_bytes\":");
        out.push_str(&json_opt_u64(self.teacher_bytes));
        out.push_str(",\"output_bytes\":");
        out.push_str(&json_opt_u64(self.output_bytes));
        out.push('}');
        out
    }
}

/// Distill an ensemble teacher into one student MLP on raw
/// `rows` (the same raw space
/// [`EnsembleModel::predict_proba`] expects), with optional hard
/// `labels` (class ids in `0..classes`). Returns the student as a
/// ready-to-save [`ModelFile`] plus the report. See the module
/// docs for the objective and the student's standardization.
pub fn distill_ensemble(
    ensemble: &EnsembleModel,
    rows: &[Vec<f32>],
    labels: Option<&[usize]>,
    config: &DistillConfig,
) -> Result<(ModelFile, DistillReport)> {
    distill_teacher(
        &DistillTeacher::Ensemble(ensemble.clone()),
        rows,
        labels,
        config,
    )
}

/// [`distill_ensemble`] with a single classification MLP teacher.
pub fn distill_single(
    model: &ModelFile,
    rows: &[Vec<f32>],
    labels: Option<&[usize]>,
    config: &DistillConfig,
) -> Result<(ModelFile, DistillReport)> {
    distill_teacher(&DistillTeacher::Single(model.clone()), rows, labels, config)
}

/// [`distill_ensemble`] taking a classification [`Dataset`]
/// (raw rows + labels). A regression dataset is an error.
pub fn distill_dataset(
    teacher: &DistillTeacher,
    dataset: &Dataset,
    config: &DistillConfig,
) -> Result<(ModelFile, DistillReport)> {
    if !dataset.is_classification() {
        return shape_err(
            "distill: dataset is regression; distillation needs classification \
             rows (labels optional at the row level — see distill_teacher)",
        );
    }
    distill_teacher(teacher, dataset.inputs(), Some(dataset.labels()), config)
}

/// Distill any teacher into one student MLP. This is the core
/// entry point; [`distill_ensemble`], [`distill_single`],
/// [`distill_dataset`], and [`distill_file`] all funnel here.
///
/// Errors: any [`DistillConfig::validate`] failure, a regression
/// or malformed teacher, empty/ragged/non-finite rows, row width
/// disagreeing with the teacher, labels out of range or the wrong
/// length, `alpha = 0` without labels, or a rows/cells/work
/// budget overrun. A student whose training diverges to
/// non-finite values fails with a clear error instead of
/// returning a broken model.
pub fn distill_teacher(
    teacher: &DistillTeacher,
    rows: &[Vec<f32>],
    labels: Option<&[usize]>,
    config: &DistillConfig,
) -> Result<(ModelFile, DistillReport)> {
    config.validate()?;
    teacher.validate()?;
    let input_dim = teacher.input_dim();
    let classes = teacher.output_dim();
    validate_rows(rows, labels, input_dim, classes, teacher.members(), config)?;

    let labels_used = labels.is_some();
    if !labels_used && config.alpha == 0.0 {
        return shape_err(
            "distill: alpha is 0 (hard labels only) but no labels were provided; \
             pass labels or raise alpha above 0",
        );
    }
    let alpha_effective = if labels_used { config.alpha } else { 1.0 };
    let temperature = config.temperature as f64;

    // Teacher soft targets, computed once on the raw rows.
    let teacher_probs = teacher.predict_proba_batch(rows)?;
    validate_probs(&teacher_probs, classes)?;
    let soft_targets: Vec<Vec<f64>> = teacher_probs
        .iter()
        .map(|probs| tempered(probs, temperature))
        .collect();

    // Student standardization from the distillation rows.
    let (mean, std) = feature_stats(rows, input_dim);
    let standardized: Vec<Vec<f32>> = rows
        .iter()
        .map(|row| {
            row.iter()
                .zip(&mean)
                .zip(&std)
                .map(|((x, m), s)| (x - m) / s)
                .collect()
        })
        .collect();

    // Train the student. The exact logit gradient of the mixed
    // objective is known analytically, so each batch backprops it
    // through the tape as `sum(logits * grad)` with `grad` a
    // constant leaf — no approximate loss op needed.
    let sizes = vec![input_dim, config.hidden, classes];
    let mut student = Mlp::new(&sizes, config.activation, &mut Rng::new(config.seed))?;
    let mut optimizer = AdamW::new(config.lr);
    let mut shuffle_rng = Rng::new(config.seed ^ 0xD157_1115_EED0_0001);
    let mut order: Vec<usize> = (0..rows.len()).collect();
    for epoch in 0..config.epochs {
        shuffle_rng.shuffle(&mut order);
        for batch_idx in order.chunks(config.batch_size) {
            let batch = batch_idx.len();
            let mut x = Vec::with_capacity(batch * input_dim);
            for &i in batch_idx {
                x.extend_from_slice(&standardized[i]);
            }
            let mut tape = Tape::new();
            let x_id = tape.leaf(x, vec![batch, input_dim])?;
            let (logits_id, leaf_ids) = student.forward(&mut tape, x_id)?;
            let logits = tape.data(logits_id)?.to_vec();
            if logits.iter().any(|v| !v.is_finite()) {
                return shape_err(format!(
                    "distill: student diverged at epoch {} (non-finite logits); \
                     lower the learning rate (currently {}) or check the data scaling",
                    epoch + 1,
                    config.lr
                ));
            }
            let mut grad = vec![0.0f32; batch * classes];
            for (r, &i) in batch_idx.iter().enumerate() {
                let row_logits = &logits[r * classes..(r + 1) * classes];
                let row_grad = logit_gradient(
                    row_logits,
                    &soft_targets[i],
                    labels.map(|all| all[i]),
                    temperature,
                    alpha_effective as f64,
                );
                for (dst, src) in grad[r * classes..(r + 1) * classes]
                    .iter_mut()
                    .zip(row_grad)
                {
                    *dst = (src / batch as f64) as f32;
                }
            }
            let grad_id = tape.leaf(grad, vec![batch, classes])?;
            let weighted = tape.mul(logits_id, grad_id)?;
            let loss_id = tape.sum(weighted)?;
            tape.backward(loss_id)?;
            student.zero_grad();
            student.collect_grads(&tape, &leaf_ids)?;
            optimizer.step(student.params_mut());
        }
    }
    if student
        .params()
        .iter()
        .any(|p| p.data.iter().any(|v| !v.is_finite()))
    {
        return shape_err(format!(
            "distill: student diverged (non-finite weights after training); \
             lower the learning rate (currently {}) or check the data scaling",
            config.lr
        ));
    }

    // Final metrics on the distillation rows.
    let student_logits = predict_student_logits(&student, &standardized)?;
    let metrics = final_metrics(
        &teacher_probs,
        &soft_targets,
        &student_logits,
        labels,
        temperature,
        alpha_effective as f64,
    );

    let feature_names = if teacher.feature_names().is_empty() {
        (0..input_dim).map(|i| format!("feature_{i}")).collect()
    } else {
        teacher.feature_names().to_vec()
    };
    let class_names = if teacher.class_names().is_empty() {
        (0..classes).map(|i| i.to_string()).collect()
    } else {
        teacher.class_names().to_vec()
    };
    let student_file = ModelFile {
        sizes: sizes.clone(),
        activation: config.activation,
        classification: true,
        feature_names,
        label_name: teacher.label_name().to_string(),
        class_names,
        output_names: Vec::new(),
        mean,
        std,
        target_mean: Vec::new(),
        target_std: Vec::new(),
        final_loss: metrics.final_loss,
        final_accuracy: metrics.student_accuracy,
        params: student.params().to_vec(),
    };
    let report = DistillReport {
        teacher_kind: teacher.kind(),
        teacher_members: teacher.members(),
        rows: rows.len(),
        features: input_dim,
        classes,
        labels_used,
        temperature: config.temperature,
        alpha: config.alpha,
        alpha_effective,
        hidden: config.hidden,
        epochs: config.epochs,
        lr: config.lr,
        seed: config.seed,
        student_sizes: sizes,
        teacher_params: teacher.param_count(),
        student_params: student.param_count(),
        final_loss: metrics.final_loss,
        soft_cross_entropy: metrics.soft_cross_entropy,
        hard_cross_entropy: metrics.hard_cross_entropy,
        teacher_accuracy: metrics.teacher_accuracy,
        student_accuracy: metrics.student_accuracy,
        agreement: metrics.agreement,
        mean_kl: metrics.mean_kl,
        teacher_bytes: None,
        output_bytes: None,
    };
    Ok((student_file, report))
}

/// Load distillation rows (and labels, when the CSV carries a
/// label column) for `teacher` from CSV text. See the module docs
/// for the column convention. Label values may be teacher class
/// names or numeric class ids; an unknown class is a clear error
/// naming it and the teacher's classes.
pub fn load_distill_csv_str(
    text: &str,
    teacher: &DistillTeacher,
) -> Result<(Vec<Vec<f32>>, Option<Vec<usize>>)> {
    teacher.validate()?;
    if text.len() > MAX_DISTILL_CSV_BYTES {
        return shape_err(format!(
            "distill: data CSV is {} bytes (limit {MAX_DISTILL_CSV_BYTES})",
            text.len()
        ));
    }
    let header = csv_columns(text)?;
    let feature_names = teacher.feature_names();
    let feature_cols: Vec<String> = if feature_names.is_empty() {
        // No stored names: every column except a label column, in
        // file order, must match the teacher width.
        let label_col = pick_label_column(&header, teacher);
        header
            .iter()
            .filter(|name| Some(name.as_str()) != label_col)
            .cloned()
            .collect()
    } else {
        for name in feature_names {
            if !header.iter().any(|h| h == name) {
                return shape_err(format!(
                    "distill: data CSV is missing feature column {name:?}; \
                     header is {header:?}, teacher features are {feature_names:?}"
                ));
            }
        }
        feature_names.to_vec()
    };
    if feature_cols.len() != teacher.input_dim() {
        return shape_err(format!(
            "distill: data CSV gives {} feature columns {feature_cols:?} but the \
             teacher expects {} features {:?}",
            feature_cols.len(),
            teacher.input_dim(),
            feature_names
        ));
    }
    let feature_refs: Vec<&str> = feature_cols.iter().map(|s| s.as_str()).collect();
    match pick_label_column(&header, teacher) {
        Some(label_col) => {
            let (dataset, csv_classes) =
                classification_from_csv_str_labeled(text, &feature_refs, label_col)?;
            // CSV class order is first-appearance; remap each name
            // to the teacher's class id (by name, else numeric id).
            let mut remap = Vec::with_capacity(csv_classes.len());
            for name in &csv_classes {
                remap.push(map_class_name(name, teacher)?);
            }
            let labels: Vec<usize> = dataset.labels().iter().map(|&id| remap[id]).collect();
            Ok((dataset.inputs().to_vec(), Some(labels)))
        }
        None => Ok((csv_feature_rows(text, &feature_refs)?, None)),
    }
}

/// [`load_distill_csv_str`] from a CSV file.
pub fn load_distill_csv(
    path: impl AsRef<Path>,
    teacher: &DistillTeacher,
) -> Result<(Vec<Vec<f32>>, Option<Vec<usize>>)> {
    let path = path.as_ref();
    if let Ok(metadata) = std::fs::metadata(path) {
        if metadata.len() > MAX_DISTILL_CSV_BYTES as u64 {
            return shape_err(format!(
                "distill: data CSV {path:?} is {} bytes (limit {MAX_DISTILL_CSV_BYTES})",
                metadata.len()
            ));
        }
    }
    let text = std::fs::read_to_string(path)?;
    load_distill_csv_str(&text, teacher)
}

/// Distill a teacher file on disk into a student file, training
/// on a CSV. The teacher may be an ensemble GGUF bundle or a
/// single MLP (`.gguf` / `.json` / binary); the student is always
/// a single MLP saved by output extension exactly like `train`
/// (`.gguf` -> `mmte-mlp` GGUF, `.json` -> JSON, anything else
/// binary), so an ensemble teacher in `.gguf` still produces a
/// one-model student `.gguf`.
///
/// Neither input file is modified: writing the student over the
/// teacher or the data path is refused. On any error nothing is
/// written. The report carries the teacher/student byte counts.
pub fn distill_file(
    teacher_path: impl AsRef<Path>,
    data_path: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    config: &DistillConfig,
) -> Result<DistillReport> {
    config.validate()?;
    let teacher_path = teacher_path.as_ref();
    let data_path = data_path.as_ref();
    let out_path = out_path.as_ref();
    for (what, input) in [("teacher", teacher_path), ("data", data_path)] {
        if let (Ok(input_canon), Ok(out_canon)) = (
            std::fs::canonicalize(input),
            std::fs::canonicalize(out_path),
        ) {
            if input_canon == out_canon {
                return shape_err(format!(
                    "distill: output path {out_path:?} is the {what} file; \
                     choose a different --out so the original is kept"
                ));
            }
        }
    }
    let teacher_bytes = std::fs::metadata(teacher_path)?.len();
    let teacher = load_teacher(teacher_path)?;
    let (rows, labels) = load_distill_csv(data_path, &teacher)?;
    let (student, mut report) = distill_teacher(&teacher, &rows, labels.as_deref(), config)?;
    save_model_any(out_path, &student)?;
    report.teacher_bytes = Some(teacher_bytes);
    report.output_bytes = Some(std::fs::metadata(out_path)?.len());
    Ok(report)
}

// ------------------------------------------------------------ internals

fn validate_single_teacher(model: &ModelFile) -> Result<()> {
    if !model.classification {
        return shape_err(
            "distill: teacher is a regression model; distillation is for \
             classification teachers (soft class probabilities)",
        );
    }
    if model.sizes.len() < 2 || model.sizes.contains(&0) {
        return shape_err(format!(
            "distill: teacher architecture {:?} is not a valid MLP",
            model.sizes
        ));
    }
    let input_dim = model.sizes[0];
    let classes = model.sizes[model.sizes.len() - 1];
    if model.mean.len() != input_dim || model.std.len() != input_dim {
        return shape_err(format!(
            "distill: teacher standardization mean/std lengths {}/{} must both \
             match input dimension {input_dim}",
            model.mean.len(),
            model.std.len()
        ));
    }
    if model.mean.iter().any(|v| !v.is_finite())
        || model.std.iter().any(|v| !v.is_finite() || *v == 0.0)
    {
        return shape_err("distill: teacher standardization must be finite with non-zero std");
    }
    if !model.feature_names.is_empty() && model.feature_names.len() != input_dim {
        return shape_err(format!(
            "distill: teacher has {} feature names for input dimension {input_dim}",
            model.feature_names.len()
        ));
    }
    if !model.class_names.is_empty() && model.class_names.len() != classes {
        return shape_err(format!(
            "distill: teacher has {} class names for {classes} classes",
            model.class_names.len()
        ));
    }
    if model
        .params
        .iter()
        .any(|p| p.data.iter().any(|v| !v.is_finite()))
    {
        return shape_err("distill: teacher parameters contain non-finite values");
    }
    // Architecture vs parameter names/shapes, exactly as predict uses.
    model.to_mlp()?;
    Ok(())
}

fn validate_rows(
    rows: &[Vec<f32>],
    labels: Option<&[usize]>,
    input_dim: usize,
    classes: usize,
    teacher_members: usize,
    config: &DistillConfig,
) -> Result<()> {
    if rows.is_empty() {
        return shape_err("distill: no data rows");
    }
    if rows.len() > MAX_DISTILL_ROWS {
        return shape_err(format!(
            "distill: {} rows exceeds the limit of {MAX_DISTILL_ROWS} rows",
            rows.len()
        ));
    }
    for (r, row) in rows.iter().enumerate() {
        if row.len() != input_dim {
            return shape_err(format!(
                "distill: row {r} has {} values, expected {input_dim} features",
                row.len()
            ));
        }
        if row.iter().any(|v| !v.is_finite()) {
            return shape_err(format!("distill: row {r} contains non-finite values"));
        }
    }
    for (what, width) in [("features", input_dim), ("classes", classes)] {
        let cells = rows.len() as u64 * width as u64;
        if cells > MAX_DISTILL_CELLS as u64 {
            return shape_err(format!(
                "distill: {} rows x {width} {what} is {cells} cells, \
                 limit is {MAX_DISTILL_CELLS}",
                rows.len()
            ));
        }
    }
    if let Some(labels) = labels {
        if labels.len() != rows.len() {
            return shape_err(format!(
                "distill: {} rows but {} labels",
                rows.len(),
                labels.len()
            ));
        }
        for (r, &label) in labels.iter().enumerate() {
            if label >= classes {
                return shape_err(format!(
                    "distill: label {label} on row {r} is out of range for \
                     {classes} classes"
                ));
            }
        }
    }
    let work = (rows.len() as u64).checked_mul(teacher_members as u64 + config.epochs as u64);
    match work {
        Some(n) if n <= MAX_DISTILL_WORK => Ok(()),
        _ => {
            let max_epochs = MAX_DISTILL_WORK / rows.len() as u64;
            shape_err(format!(
                "distill: {} rows x ({} teacher members + {} epochs) is over \
                 the work budget ({MAX_DISTILL_WORK} row-passes); reduce \
                 epochs (at most about {max_epochs} total row-passes per row \
                 including teacher inference), or use fewer rows",
                rows.len(),
                teacher_members,
                config.epochs
            ))
        }
    }
}

fn validate_probs(probs: &[Vec<f32>], classes: usize) -> Result<()> {
    for (r, row) in probs.iter().enumerate() {
        if row.len() != classes
            || row.iter().any(|p| !p.is_finite() || *p < 0.0)
            || (row.iter().map(|p| *p as f64).sum::<f64>() - 1.0).abs() > 1e-3
        {
            return shape_err(format!(
                "distill: teacher probabilities on row {r} are not a valid \
                 distribution over {classes} classes: {row:?}"
            ));
        }
    }
    Ok(())
}

/// Softened teacher distribution `q ∝ p^(1/T)`, in f64.
fn tempered(probs: &[f32], temperature: f64) -> Vec<f64> {
    let powered: Vec<f64> = probs
        .iter()
        .map(|p| (*p as f64).powf(1.0 / temperature))
        .collect();
    let sum: f64 = powered.iter().sum();
    powered.iter().map(|p| p / sum).collect()
}

/// Numerically stable softmax (logits are finite; checked by caller).
fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|e| e / sum).collect()
}

/// Log-softmax in f64 at the given temperature (1.0 = plain).
fn log_softmax_tempered(logits: &[f32], temperature: f64) -> Vec<f64> {
    let scaled: Vec<f64> = logits.iter().map(|z| *z as f64 / temperature).collect();
    let max = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let log_sum = scaled.iter().map(|z| (z - max).exp()).sum::<f64>().ln() + max;
    scaled.iter().map(|z| z - log_sum).collect()
}

/// Exact gradient of one row's mixed objective wrt the student
/// logits (before the batch-mean division):
/// `alpha * T * (softmax(z/T) - q_T) + (1-alpha) * (softmax(z) - onehot)`.
/// The soft term's `T` is `T^2` (objective) times `1/T` (chain
/// rule through `z / T`).
fn logit_gradient(
    logits: &[f32],
    soft_target: &[f64],
    label: Option<usize>,
    temperature: f64,
    alpha: f64,
) -> Vec<f64> {
    let mut grad = vec![0.0f64; logits.len()];
    if alpha > 0.0 {
        let log_probs = log_softmax_tempered(logits, temperature);
        for (g, (log_p, q)) in grad.iter_mut().zip(log_probs.iter().zip(soft_target)) {
            *g += alpha * temperature * (log_p.exp() - q);
        }
    }
    if let Some(label) = label {
        if alpha < 1.0 {
            let log_probs = log_softmax_tempered(logits, 1.0);
            for (class, g) in grad.iter_mut().enumerate() {
                let onehot = if class == label { 1.0 } else { 0.0 };
                *g += (1.0 - alpha) * (log_probs[class].exp() - onehot);
            }
        }
    }
    grad
}

/// Per-feature mean / population std over the rows; a constant
/// feature gets std 1 so standardization never divides by zero.
fn feature_stats(rows: &[Vec<f32>], input_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let n = rows.len() as f64;
    let mut mean = vec![0.0f64; input_dim];
    for row in rows {
        for (m, x) in mean.iter_mut().zip(row) {
            *m += *x as f64;
        }
    }
    for m in &mut mean {
        *m /= n;
    }
    let mut var = vec![0.0f64; input_dim];
    for row in rows {
        for (v, (x, m)) in var.iter_mut().zip(row.iter().zip(&mean)) {
            let d = *x as f64 - m;
            *v += d * d;
        }
    }
    let mean: Vec<f32> = mean.iter().map(|m| *m as f32).collect();
    let std: Vec<f32> = var
        .iter()
        .map(|v| {
            let s = (v / n).sqrt();
            if s > 0.0 && s.is_finite() {
                s as f32
            } else {
                1.0
            }
        })
        .collect();
    (mean, std)
}

fn predict_student_logits(student: &Mlp, standardized: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(standardized.len());
    for chunk in standardized.chunks(PREDICT_CHUNK) {
        let flat: Vec<f32> = chunk.iter().flatten().copied().collect();
        let logits = student.predict(&flat, chunk.len())?;
        out.extend(logits.chunks(student.output_dim()).map(|row| row.to_vec()));
    }
    Ok(out)
}

struct FinalMetrics {
    final_loss: f64,
    soft_cross_entropy: f64,
    hard_cross_entropy: Option<f64>,
    teacher_accuracy: Option<f64>,
    student_accuracy: Option<f64>,
    agreement: f64,
    mean_kl: f64,
}

fn argmax(values: &[f64]) -> usize {
    let mut best = 0usize;
    for (i, &v) in values.iter().enumerate().skip(1) {
        if v > values[best] {
            best = i;
        }
    }
    best
}

fn final_metrics(
    teacher_probs: &[Vec<f32>],
    soft_targets: &[Vec<f64>],
    student_logits: &[Vec<f32>],
    labels: Option<&[usize]>,
    temperature: f64,
    alpha: f64,
) -> FinalMetrics {
    let rows = teacher_probs.len() as f64;
    let mut soft_ce = 0.0f64;
    let mut hard_ce = 0.0f64;
    let mut kl = 0.0f64;
    let mut agree = 0usize;
    let mut teacher_correct = 0usize;
    let mut student_correct = 0usize;
    for (i, ((teacher, soft), logits)) in teacher_probs
        .iter()
        .zip(soft_targets)
        .zip(student_logits)
        .enumerate()
    {
        let log_p_t = log_softmax_tempered(logits, temperature);
        soft_ce += -soft
            .iter()
            .zip(&log_p_t)
            .map(|(q, log_p)| q * log_p)
            .sum::<f64>();
        let log_p = log_softmax_tempered(logits, 1.0);
        kl += teacher
            .iter()
            .zip(&log_p)
            .map(|(p, log_q)| {
                let p = *p as f64;
                if p > 0.0 {
                    p * (p.ln() - log_q)
                } else {
                    0.0
                }
            })
            .sum::<f64>();
        let teacher_f64: Vec<f64> = teacher.iter().map(|p| *p as f64).collect();
        let teacher_class = argmax(&teacher_f64);
        let student_class = argmax(&log_p);
        if teacher_class == student_class {
            agree += 1;
        }
        if let Some(labels) = labels {
            hard_ce += -log_p[labels[i]];
            if teacher_class == labels[i] {
                teacher_correct += 1;
            }
            if student_class == labels[i] {
                student_correct += 1;
            }
        }
    }
    let soft_cross_entropy = soft_ce / rows;
    let hard_cross_entropy = labels.map(|_| hard_ce / rows);
    FinalMetrics {
        final_loss: alpha * temperature * temperature * soft_cross_entropy
            + (1.0 - alpha) * hard_cross_entropy.unwrap_or(0.0),
        soft_cross_entropy,
        hard_cross_entropy,
        teacher_accuracy: labels.map(|_| teacher_correct as f64 / rows),
        student_accuracy: labels.map(|_| student_correct as f64 / rows),
        agreement: agree as f64 / rows,
        mean_kl: kl / rows,
    }
}

/// Label column for a distillation CSV: the teacher's label name
/// when present in the header, else a `label` column that is not
/// itself a teacher feature, else none (unlabeled transfer data).
fn pick_label_column<'a>(header: &'a [String], teacher: &DistillTeacher) -> Option<&'a str> {
    let label_name = teacher.label_name();
    if !label_name.is_empty() {
        if let Some(found) = header.iter().find(|h| h.as_str() == label_name) {
            return Some(found.as_str());
        }
    }
    if !teacher.feature_names().iter().any(|f| f == "label") {
        if let Some(found) = header.iter().find(|h| h.as_str() == "label") {
            return Some(found.as_str());
        }
    }
    None
}

/// Map one CSV class value to the teacher's class id: by class
/// name when the teacher carries names, else as a numeric id.
fn map_class_name(name: &str, teacher: &DistillTeacher) -> Result<usize> {
    if let Some(id) = teacher.class_names().iter().position(|c| c == name) {
        return Ok(id);
    }
    if let Ok(id) = name.parse::<usize>() {
        if id < teacher.output_dim() {
            return Ok(id);
        }
    }
    shape_err(format!(
        "distill: class {name:?} in the data CSV is not a teacher class \
         (teacher classes: {:?}, or numeric ids 0..{})",
        teacher.class_names(),
        teacher.output_dim()
    ))
}

fn json_number(value: f64) -> String {
    if value.is_finite() {
        format!("{value}")
    } else {
        "null".to_string()
    }
}

fn json_opt_number(value: Option<f64>) -> String {
    value.map(json_number).unwrap_or_else(|| "null".to_string())
}

fn json_opt_u64(value: Option<u64>) -> String {
    value
        .map(|v| v.to_string())
        .unwrap_or_else(|| "null".to_string())
}

fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for c in value.chars() {
        match c {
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
