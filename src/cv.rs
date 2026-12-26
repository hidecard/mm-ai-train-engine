//! K-fold cross-validation for tabular MLPs.
//!
//! [`cross_validate`] partitions the dataset into `folds` disjoint
//! validation folds (see [`fold_assignments`]), then for each fold
//! trains a fresh single-hidden-layer [`Mlp`] (`[input_dim, hidden,
//! output_dim]`, ReLU, AdamW — the same training path as
//! [`crate::tune::train_with_params`]) on the other `folds - 1` folds
//! only and scores it on the held-out fold. Every sample is validated
//! exactly once and never trained on in the fold that judges it, so the
//! mean score is an honest estimate of generalization, and the
//! standard deviation across folds shows how much that estimate
//! depends on which rows happened to be held out.
//!
//! Classification folds are **stratified**: each class is distributed
//! across the folds as evenly as possible (per-class fold counts differ
//! by at most one, and so do total fold sizes). That requires every
//! class to have at least `folds` members — otherwise some fold would
//! validate on a class it never saw in training (or never validate
//! that class at all) — so a smaller class is a clear error naming the
//! class, not a silently skewed split. Regression folds are shuffled
//! (or contiguous blocks when `shuffle` is false) with sizes differing
//! by at most one.
//!
//! The primary metric is accuracy for classification (higher is
//! better) and RMSE for regression (lower is better), mirroring
//! [`crate::tune::TuneMetric`]. Per-fold validation loss is mean
//! softmax cross-entropy (classification) or MSE over all target
//! values (regression, i.e. `rmse^2`). A fold that diverges to
//! non-finite predictions records `f64::INFINITY` loss/RMSE/MAE
//! (accuracy stays bounded in `[0, 1]`) instead of poisoning the
//! result with NaN; the aggregate mean is then `INFINITY` and its
//! standard deviation `NaN`, which is the honest summary of "at least
//! one fold diverged".
//!
//! Everything is deterministic for a given [`CvConfig::seed`]: the
//! fold assignment, each fold's weight init, and each fold's batch
//! shuffling all derive from it. Note `shuffle` controls only the
//! fold assignment (like scikit-learn's `KFold(shuffle=…)`); training
//! batches are always shuffled per epoch by the shared training path.
//!
//! Note on scale: like [`crate::tune`], this module trains on the
//! dataset as given. If the caller standardizes features/targets,
//! cross-validate the standardized dataset. (Standardizing on the
//! full dataset before splitting leaks a little fold information
//! through the mean/std; for small datasets that effect is usually
//! negligible, but it is the caller's choice to make knowingly.)

use crate::data::Dataset;
use crate::error::{shape_err, Result};
use crate::nn::{Activation, Mlp};
use crate::rng::Rng;
use crate::tune::{train_with_params, TrialParams, MAX_BATCH_SIZE, MAX_EPOCHS, MAX_HIDDEN, MAX_LR};

/// Minimum number of folds.
pub const MIN_FOLDS: usize = 2;
/// Maximum number of folds.
pub const MAX_FOLDS: usize = 20;
/// Work budget in sample-epochs: `folds * epochs * samples` must not
/// exceed this. It is a conservative upper bound (each fold actually
/// trains on `samples * (folds - 1) / folds` rows), and it keeps a
/// typo'd flag from launching an unbounded run: at the default
/// 5 folds x 50 epochs it allows 80,000 rows.
pub const MAX_CV_WORK: u64 = 20_000_000;

/// Cross-validation configuration. `CvConfig::default()` is 5 folds of
/// a `[input_dim, 32, output_dim]` MLP trained for 50 epochs at
/// lr 0.01; override fields as needed, e.g.
/// `CvConfig { folds: 10, epochs: 100, ..Default::default() }`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CvConfig {
    /// Number of folds, [`MIN_FOLDS`]..=[`MAX_FOLDS`] (default 5).
    pub folds: usize,
    /// Hidden-layer width (single hidden layer).
    pub hidden: usize,
    /// AdamW learning rate.
    pub lr: f32,
    /// Training epochs per fold.
    pub epochs: usize,
    /// Mini-batch size for every fold.
    pub batch_size: usize,
    /// Seed for the fold assignment, weight init, and batch shuffling.
    pub seed: u64,
    /// Shuffle rows before assigning folds (within each class for
    /// classification). When false, classification still stratifies
    /// (round-robin in original row order) and regression folds are
    /// contiguous blocks in original row order.
    pub shuffle: bool,
}

impl Default for CvConfig {
    fn default() -> Self {
        Self {
            folds: 5,
            hidden: 32,
            lr: 0.01,
            epochs: 50,
            batch_size: 32,
            seed: 42,
            shuffle: true,
        }
    }
}

impl CvConfig {
    /// Check every cap and range, with an error naming the offending
    /// value and its limit. [`cross_validate`] calls this before doing
    /// any work; the dataset-dependent checks (folds vs. sample count,
    /// class sizes, work budget) happen there.
    pub fn validate(&self) -> Result<()> {
        if !(MIN_FOLDS..=MAX_FOLDS).contains(&self.folds) {
            return shape_err(format!(
                "cv: folds must be in {MIN_FOLDS}..={MAX_FOLDS}, got {}",
                self.folds
            ));
        }
        if self.hidden == 0 || self.hidden > MAX_HIDDEN {
            return shape_err(format!(
                "cv: hidden size must be in 1..={MAX_HIDDEN}, got {}",
                self.hidden
            ));
        }
        if !self.lr.is_finite() || self.lr <= 0.0 || self.lr > MAX_LR {
            return shape_err(format!(
                "cv: learning rate must be finite and in (0, {MAX_LR}], got {}",
                self.lr
            ));
        }
        if self.epochs == 0 || self.epochs > MAX_EPOCHS {
            return shape_err(format!(
                "cv: epochs must be in 1..={MAX_EPOCHS}, got {}",
                self.epochs
            ));
        }
        if self.batch_size == 0 || self.batch_size > MAX_BATCH_SIZE {
            return shape_err(format!(
                "cv: batch_size must be in 1..={MAX_BATCH_SIZE}, got {}",
                self.batch_size
            ));
        }
        Ok(())
    }
}

/// Primary metric a cross-validation run reports, chosen by the
/// dataset kind (same convention as [`crate::tune::TuneMetric`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CvMetric {
    /// Classification accuracy in `[0, 1]`; higher is better.
    ClassificationAccuracy,
    /// Regression root-mean-square error over all target values;
    /// lower is better. A diverged fold records `f64::INFINITY`.
    RegressionRmse,
}

impl CvMetric {
    pub fn name(self) -> &'static str {
        match self {
            CvMetric::ClassificationAccuracy => "accuracy",
            CvMetric::RegressionRmse => "rmse",
        }
    }

    pub fn higher_is_better(self) -> bool {
        matches!(self, CvMetric::ClassificationAccuracy)
    }
}

/// Outcome of one fold: a model trained on the other folds, scored on
/// this fold's held-out rows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoldResult {
    /// Zero-based fold index; matches [`CvResult::assignments`] values.
    pub fold: usize,
    /// Rows the fold's model trained on (`dataset.len() - val_len`).
    pub train_len: usize,
    /// Held-out rows this fold was scored on.
    pub val_len: usize,
    /// Validation accuracy (classification only; `None` for regression).
    pub accuracy: Option<f32>,
    /// Validation loss: mean softmax cross-entropy (classification)
    /// or MSE over all target values (regression).
    /// `f64::INFINITY` if the fold diverged.
    pub loss: f64,
    /// Validation mean absolute error over all target values
    /// (regression only; `None` for classification).
    pub mae: Option<f64>,
    /// Validation root-mean-square error over all target values
    /// (regression only; `None` for classification).
    pub rmse: Option<f64>,
    /// Final-epoch mean training loss on the training folds;
    /// `f64::INFINITY` if training diverged. Diagnostic only — the
    /// validation numbers above are the honest scores.
    pub train_loss: f64,
}

/// Outcome of a whole cross-validation run.
#[derive(Debug, Clone, PartialEq)]
pub struct CvResult {
    /// One record per fold, in fold order.
    pub folds: Vec<FoldResult>,
    /// Fold index each dataset row was validated in, in row order:
    /// `assignments[i] == f` means row `i` was held out in fold `f`
    /// (and trained on in every other fold). Length is the dataset
    /// length; every value is in `0..folds.len()`.
    pub assignments: Vec<usize>,
    /// Which metric `primary_mean` / `primary_std` summarize.
    pub metric: CvMetric,
    /// Mean of the primary metric across folds (accuracy or RMSE).
    pub primary_mean: f64,
    /// Population standard deviation (dividing by the fold count, like
    /// scikit-learn's `cross_val_score` std) of the primary metric
    /// across folds. `NaN` when a regression fold diverged.
    pub primary_std: f64,
    /// Mean/std of validation accuracy (classification only).
    pub mean_accuracy: Option<f64>,
    pub std_accuracy: Option<f64>,
    /// Mean/std of validation MAE (regression only).
    pub mean_mae: Option<f64>,
    pub std_mae: Option<f64>,
    /// Mean/std of validation RMSE (regression only).
    pub mean_rmse: Option<f64>,
    pub std_rmse: Option<f64>,
    /// Mean/std of validation loss (both kinds).
    pub mean_loss: f64,
    pub std_loss: f64,
}

impl CvResult {
    pub fn is_classification(&self) -> bool {
        matches!(self.metric, CvMetric::ClassificationAccuracy)
    }
}

/// Assign every row of `dataset` to a validation fold in `0..folds`.
///
/// The returned vector has one entry per row, in row order; row `i`
/// is validated in fold `assignments[i]` and (in [`cross_validate`])
/// trained on in every other fold, so each sample is validated
/// exactly once and the validation folds are disjoint.
///
/// Classification assignments are stratified: rows are grouped by
/// class (shuffled within the class when `shuffle` is set), the
/// groups are concatenated, and folds are dealt round-robin over the
/// concatenated order — so each class's per-fold counts differ by at
/// most one and total fold sizes differ by at most one. Regression
/// rows are shuffled (when `shuffle` is set) and dealt round-robin;
/// without shuffling they form contiguous blocks (first
/// `len % folds` folds one row larger), the classic unshuffled
/// K-fold. Either way the assignment is deterministic for a given
/// `seed`.
///
/// Errors: `folds` outside [`MIN_FOLDS`]..=[`MAX_FOLDS`], more folds
/// than samples, a classification dataset with fewer than two
/// classes, a class with no rows (a gap in the label ids), or a class
/// with fewer rows than `folds` (stratification would leave some fold
/// without that class in validation or training).
pub fn fold_assignments(
    dataset: &Dataset,
    folds: usize,
    seed: u64,
    shuffle: bool,
) -> Result<Vec<usize>> {
    if !(MIN_FOLDS..=MAX_FOLDS).contains(&folds) {
        return shape_err(format!(
            "cv: folds must be in {MIN_FOLDS}..={MAX_FOLDS}, got {folds}"
        ));
    }
    if dataset.is_empty() {
        return shape_err("cv: dataset is empty");
    }
    if folds > dataset.len() {
        return shape_err(format!(
            "cv: folds ({folds}) must not exceed the number of samples ({})",
            dataset.len()
        ));
    }
    // Distinct stream from the per-fold training seeds so the split
    // does not correlate with weight init / batch shuffling.
    let mut rng = Rng::new(seed ^ 0x4356_5EED_0000_0001);
    let mut assignments = vec![0usize; dataset.len()];

    if dataset.is_classification() {
        let classes = dataset.labels().iter().max().map(|m| m + 1).unwrap_or(0);
        if classes < 2 {
            return shape_err(format!(
                "cv: classification dataset needs at least 2 classes, got {classes}"
            ));
        }
        // Concatenate the per-class row lists, then deal round-robin
        // over the whole concatenation. Dealing each class from fold 0
        // instead would pile the remainders onto the first folds;
        // the running offset keeps both per-class counts and total
        // fold sizes within one of each other.
        let mut order: Vec<usize> = Vec::with_capacity(dataset.len());
        for class in 0..classes {
            let mut rows: Vec<usize> = dataset
                .labels()
                .iter()
                .enumerate()
                .filter(|(_, &label)| label == class)
                .map(|(i, _)| i)
                .collect();
            if rows.is_empty() {
                return shape_err(format!(
                    "cv: class {class} has no rows (labels must cover 0..{classes} \
                     with no gaps)"
                ));
            }
            if rows.len() < folds {
                return shape_err(format!(
                    "cv: class {class} has only {} rows, fewer than folds ({folds}); \
                     stratified folds need at least {folds} rows per class — \
                     reduce folds to at most {} or add rows for class {class}",
                    rows.len(),
                    rows.len()
                ));
            }
            if shuffle {
                rng.shuffle(&mut rows);
            }
            order.extend(rows);
        }
        for (position, &row) in order.iter().enumerate() {
            assignments[row] = position % folds;
        }
    } else if shuffle {
        let mut order: Vec<usize> = (0..dataset.len()).collect();
        rng.shuffle(&mut order);
        for (position, &row) in order.iter().enumerate() {
            assignments[row] = position % folds;
        }
    } else {
        // Contiguous blocks: fold sizes differ by at most one.
        let base = dataset.len() / folds;
        let extra = dataset.len() % folds;
        let mut row = 0usize;
        for fold in 0..folds {
            let size = base + usize::from(fold < extra);
            for _ in 0..size {
                assignments[row] = fold;
                row += 1;
            }
        }
    }
    Ok(assignments)
}

/// Run k-fold cross-validation of a single-hidden-layer MLP on
/// `dataset` under `config`.
///
/// Each fold trains from scratch on the other folds only (no leakage:
/// the held-out rows are not in that fold's training set, and no
/// statistic is computed over the full dataset) and is scored on its
/// held-out rows. See the module docs for metric definitions,
/// stratification rules, and divergence handling.
///
/// Errors: any [`CvConfig::validate`] failure, the
/// [`fold_assignments`] dataset errors, non-finite input/target
/// values, or a `folds * epochs * samples` work estimate over
/// [`MAX_CV_WORK`].
pub fn cross_validate(dataset: &Dataset, config: &CvConfig) -> Result<CvResult> {
    config.validate()?;
    if dataset.inputs().iter().flatten().any(|v| !v.is_finite()) {
        return shape_err("cv: dataset inputs contain non-finite values");
    }
    if !dataset.is_classification() && dataset.targets().iter().flatten().any(|v| !v.is_finite()) {
        return shape_err("cv: dataset targets contain non-finite values");
    }
    let work = (config.folds as u64)
        .checked_mul(config.epochs as u64)
        .and_then(|n| n.checked_mul(dataset.len() as u64));
    match work {
        Some(n) if n <= MAX_CV_WORK => {}
        _ => {
            let max_epochs = if dataset.is_empty() {
                0
            } else {
                MAX_CV_WORK / (config.folds as u64 * dataset.len() as u64)
            };
            return shape_err(format!(
                "cv: {} folds x {} epochs x {} samples is over the work budget \
                 ({MAX_CV_WORK} sample-epochs); reduce epochs to at most \
                 {max_epochs}, or use fewer folds / rows",
                config.folds,
                config.epochs,
                dataset.len()
            ));
        }
    }
    let assignments = fold_assignments(dataset, config.folds, config.seed, config.shuffle)?;
    let metric = if dataset.is_classification() {
        CvMetric::ClassificationAccuracy
    } else {
        CvMetric::RegressionRmse
    };
    let params = TrialParams {
        lr: config.lr,
        hidden: config.hidden,
        epochs: config.epochs,
    };

    let mut fold_results: Vec<FoldResult> = Vec::with_capacity(config.folds);
    for fold in 0..config.folds {
        let train_idx: Vec<usize> = (0..dataset.len())
            .filter(|&i| assignments[i] != fold)
            .collect();
        let val_idx: Vec<usize> = (0..dataset.len())
            .filter(|&i| assignments[i] == fold)
            .collect();
        // fold_assignments guarantees both sides are non-empty:
        // folds <= samples and every fold receives rows (stratified
        // classes each contribute to every fold; regression sizes
        // differ by at most one from a mean of at least one).
        let train = subset(dataset, &train_idx)?;
        let val = subset(dataset, &val_idx)?;
        // Per-fold seed: same fold => same init/shuffle for a given
        // config seed, independent of the other folds.
        let fold_seed = config
            .seed
            .wrapping_add((fold as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ 0x4356_5EED_0000_0002;
        let (model, train_loss) = train_with_params(
            &train,
            &params,
            config.batch_size,
            Activation::Relu,
            fold_seed,
        )?;
        let (accuracy, loss, mae, rmse) = evaluate(&model, &val)?;
        fold_results.push(FoldResult {
            fold,
            train_len: train.len(),
            val_len: val.len(),
            accuracy,
            loss,
            mae,
            rmse,
            train_loss,
        });
    }

    let primary: Vec<f64> = fold_results
        .iter()
        .map(|f| match metric {
            CvMetric::ClassificationAccuracy => f.accuracy.unwrap_or(0.0) as f64,
            CvMetric::RegressionRmse => f.rmse.unwrap_or(f64::INFINITY),
        })
        .collect();
    let (primary_mean, primary_std) = mean_std(&primary);
    let (mean_accuracy, std_accuracy) = mean_std_opt(
        fold_results
            .iter()
            .filter_map(|f| f.accuracy.map(f64::from)),
    );
    let (mean_mae, std_mae) = mean_std_opt(fold_results.iter().filter_map(|f| f.mae));
    let (mean_rmse, std_rmse) = mean_std_opt(fold_results.iter().filter_map(|f| f.rmse));
    let losses: Vec<f64> = fold_results.iter().map(|f| f.loss).collect();
    let (mean_loss, std_loss) = mean_std(&losses);

    Ok(CvResult {
        folds: fold_results,
        assignments,
        metric,
        primary_mean,
        primary_std,
        mean_accuracy,
        std_accuracy,
        mean_mae,
        std_mae,
        mean_rmse,
        std_rmse,
        mean_loss,
        std_loss,
    })
}

fn subset(dataset: &Dataset, idx: &[usize]) -> Result<Dataset> {
    let inputs: Vec<Vec<f32>> = idx.iter().map(|&i| dataset.inputs()[i].clone()).collect();
    if dataset.is_classification() {
        let labels: Vec<usize> = idx.iter().map(|&i| dataset.labels()[i]).collect();
        Dataset::classification(inputs, labels)
    } else {
        let targets: Vec<Vec<f32>> = idx.iter().map(|&i| dataset.targets()[i].clone()).collect();
        Dataset::regression(inputs, targets)
    }
}

/// Score `model` on a held-out dataset: `(accuracy, loss, mae, rmse)`
/// with the inapplicable entries `None`. Own argmax (not
/// `train::accuracy`) so a diverged fold with NaN logits scores as
/// wrong instead of panicking on a NaN comparison, matching
/// `tune`'s validation scoring.
fn evaluate(model: &Mlp, val: &Dataset) -> Result<(Option<f32>, f64, Option<f64>, Option<f64>)> {
    let flat: Vec<f32> = val.inputs().iter().flatten().copied().collect();
    let outputs = model.predict(&flat, val.len())?;
    let out_dim = model.output_dim();
    if val.is_classification() {
        let mut correct = 0usize;
        let mut total_loss = 0.0f64;
        for (i, &label) in val.labels().iter().enumerate() {
            let row = &outputs[i * out_dim..(i + 1) * out_dim];
            let mut predicted = 0usize;
            let mut best = f32::NEG_INFINITY;
            for (class, &logit) in row.iter().enumerate() {
                // NaN logits never satisfy `>`, so a diverged row
                // predicts class 0 rather than crashing.
                if logit > best {
                    best = logit;
                    predicted = class;
                }
            }
            if predicted == label {
                correct += 1;
            }
            if row.iter().any(|v| !v.is_finite()) {
                total_loss = f64::INFINITY;
            } else if total_loss.is_finite() {
                // Stable log-sum-exp minus the true class logit.
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sum_exp: f64 = row.iter().map(|&v| (v as f64 - max).exp()).sum();
                total_loss += max + sum_exp.ln() - row[label] as f64;
            }
        }
        let accuracy = correct as f32 / val.len() as f32;
        let loss = if total_loss.is_finite() {
            total_loss / val.len() as f64
        } else {
            f64::INFINITY
        };
        Ok((Some(accuracy), loss, None, None))
    } else {
        let mut abs_err = 0.0f64;
        let mut sq_err = 0.0f64;
        let mut count = 0usize;
        for (i, target) in val.targets().iter().enumerate() {
            for (j, &want) in target.iter().enumerate() {
                let diff = outputs[i * out_dim + j] as f64 - want as f64;
                abs_err += diff.abs();
                sq_err += diff * diff;
                count += 1;
            }
        }
        let mae = abs_err / count as f64;
        let mse = sq_err / count as f64;
        // A diverged fold gives non-finite errors; record INFINITY
        // explicitly rather than propagating NaN into the aggregates.
        let (mae, mse) = if mae.is_finite() && mse.is_finite() {
            (mae, mse)
        } else {
            (f64::INFINITY, f64::INFINITY)
        };
        Ok((None, mse, Some(mae), Some(mse.sqrt())))
    }
}

/// Mean and population standard deviation. Any non-finite value (a
/// diverged fold) yields `(INFINITY, NaN)`: the mean is honestly
/// unbounded and no finite spread describes it.
fn mean_std(values: &[f64]) -> (f64, f64) {
    if values.iter().any(|v| !v.is_finite()) {
        return (f64::INFINITY, f64::NAN);
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    (mean, variance.sqrt())
}

fn mean_std_opt(values: impl Iterator<Item = f64>) -> (Option<f64>, Option<f64>) {
    let values: Vec<f64> = values.collect();
    if values.is_empty() {
        (None, None)
    } else {
        let (mean, std) = mean_std(&values);
        (Some(mean), Some(std))
    }
}
