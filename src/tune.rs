//! Hyperparameter search for tabular MLPs: grid and random search over
//! learning rate, hidden-layer width, and epoch count.
//!
//! [`tune_mlp`] splits the dataset into a training part and a held-out
//! validation part (stratified by class for classification, seeded
//! shuffle for regression), trains one single-hidden-layer [`Mlp`]
//! (`[input_dim, hidden, output_dim]`, AdamW) per trial on the training
//! part, and scores it on the validation part: accuracy for
//! classification (higher is better), RMSE for regression (lower is
//! better). Every trial is recorded, not just the winner, so callers can
//! print a table or check how close the runner-up was.
//!
//! [`train_best`] then retrains the winning parameters on the **full**
//! dataset and returns the [`Mlp`], ready for the integrator to wrap in
//! a `checkpoint::ModelFile` and save via `checkpoint::save_model_any`
//! (`.bin` / `.json` / `.gguf` chosen by extension), exactly like the
//! existing `train` command.
//!
//! Everything is deterministic for a given [`TuneConfig::seed`]: the
//! split, the random-search sampling, each trial's weight init, and each
//! trial's batch shuffling all derive from it. The same dataset and
//! config always produce the same trial records and the same best
//! parameters, on every platform.
//!
//! Note on scale: this module trains on the dataset as given. If the
//! caller standardizes features/targets (as the `train` CLI command
//! does), tune on the standardized dataset too, and carry the same
//! mean/std metadata into the saved model file.

use crate::data::{DataLoader, Dataset};
use crate::error::{shape_err, Result};
use crate::nn::{Activation, Mlp};
use crate::optim::AdamW;
use crate::rng::Rng;
use crate::train::{train_epoch_classification, train_epoch_regression};

/// Maximum number of trials one search may run (grid product or random
/// draws). Keeps a typo'd flag from launching an unbounded sweep.
pub const MAX_TRIALS: usize = 200;
/// Maximum hidden-layer width.
pub const MAX_HIDDEN: usize = 1024;
/// Maximum epochs per trial.
pub const MAX_EPOCHS: usize = 10_000;
/// Maximum entries in any one candidate list (`lrs`, `hidden_sizes`,
/// `epochs_list`).
pub const MAX_CANDIDATES: usize = 200;
/// Maximum learning rate (AdamW far above this only diverges).
pub const MAX_LR: f32 = 1.0;
/// Maximum batch size.
pub const MAX_BATCH_SIZE: usize = 8192;

/// How trial parameters are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchKind {
    /// Cartesian product of `lrs` x `hidden_sizes` x `epochs_list`
    /// (in that nesting order). The product must be <= [`MAX_TRIALS`];
    /// `TuneConfig::trials` is ignored for grid search.
    Grid,
    /// `TuneConfig::trials` independent draws: hidden size and epochs
    /// uniformly from their lists, learning rate uniformly from `lrs`
    /// (or log-uniformly from `lr_range` when `log_uniform_lr` is set).
    /// Draws may repeat — that is normal for random search.
    Random,
}

impl SearchKind {
    pub fn name(self) -> &'static str {
        match self {
            SearchKind::Grid => "grid",
            SearchKind::Random => "random",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "grid" => Some(SearchKind::Grid),
            "random" => Some(SearchKind::Random),
            _ => None,
        }
    }
}

/// Validation metric a search optimizes, chosen by the dataset kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuneMetric {
    /// Classification accuracy in `[0, 1]`; higher is better.
    ClassificationAccuracy,
    /// Regression root-mean-square error over all target values;
    /// lower is better. A diverged (non-finite) trial records
    /// `f64::INFINITY` so it can never win.
    RegressionRmse,
}

impl TuneMetric {
    pub fn name(self) -> &'static str {
        match self {
            TuneMetric::ClassificationAccuracy => "val_accuracy",
            TuneMetric::RegressionRmse => "val_rmse",
        }
    }

    pub fn higher_is_better(self) -> bool {
        matches!(self, TuneMetric::ClassificationAccuracy)
    }

    /// Is `candidate` strictly better than `incumbent`? Ties are not
    /// better, so the earliest trial wins a tie.
    fn is_better(self, candidate: f64, incumbent: f64) -> bool {
        if self.higher_is_better() {
            candidate > incumbent
        } else {
            candidate < incumbent
        }
    }
}

/// Search configuration. `TuneConfig::default()` is a small grid
/// (3 lrs x 2 widths x 1 epoch count = 6 trials); override fields as
/// needed, e.g. `TuneConfig { search: SearchKind::Random, trials: 30,
/// ..Default::default() }`.
#[derive(Debug, Clone, PartialEq)]
pub struct TuneConfig {
    pub search: SearchKind,
    /// Candidate learning rates (grid axis / random draw pool).
    pub lrs: Vec<f32>,
    /// Candidate hidden-layer widths (single hidden layer).
    pub hidden_sizes: Vec<usize>,
    /// Candidate epoch counts.
    pub epochs_list: Vec<usize>,
    /// Number of draws for random search (1..=[`MAX_TRIALS`]).
    /// Ignored for grid search, which runs the full cartesian product.
    pub trials: usize,
    /// Seed for the split, sampling, weight init, and shuffling.
    pub seed: u64,
    /// Held-out validation fraction, strictly between 0 and 1.
    pub val_fraction: f32,
    /// Mini-batch size for every trial (and for [`train_best`]).
    pub batch_size: usize,
    /// Hidden-layer activation for every trial.
    pub activation: Activation,
    /// Random search only: sample the learning rate log-uniformly
    /// instead of picking from `lrs`. The range is `lr_range` when set,
    /// otherwise `(min(lrs), max(lrs))`, which then needs at least two
    /// distinct values. Ignored for grid search.
    pub log_uniform_lr: bool,
    /// Optional `(low, high)` learning-rate range for log-uniform
    /// random search. Both bounds must satisfy `0 < low < high <=
    /// MAX_LR`.
    pub lr_range: Option<(f32, f32)>,
}

impl Default for TuneConfig {
    fn default() -> Self {
        Self {
            search: SearchKind::Grid,
            lrs: vec![0.001, 0.01, 0.05],
            hidden_sizes: vec![16, 32],
            epochs_list: vec![50],
            trials: 20,
            seed: 42,
            val_fraction: 0.2,
            batch_size: 32,
            activation: Activation::Relu,
            log_uniform_lr: false,
            lr_range: None,
        }
    }
}

/// One concrete hyperparameter combination.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrialParams {
    pub lr: f32,
    pub hidden: usize,
    pub epochs: usize,
}

/// Outcome of one trial.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrialRecord {
    /// Zero-based position in the search order.
    pub index: usize,
    pub params: TrialParams,
    /// Validation metric (see [`TuneMetric`]); `f64::INFINITY` for a
    /// diverged regression trial.
    pub val_metric: f64,
    /// Final-epoch mean training loss; `f64::INFINITY` if the trial
    /// diverged to a non-finite loss.
    pub train_loss: f64,
}

/// Outcome of a whole search.
#[derive(Debug, Clone, PartialEq)]
pub struct TuneResult {
    /// The winning trial (also present in `trials`).
    pub best: TrialRecord,
    /// Every trial, in search order.
    pub trials: Vec<TrialRecord>,
    /// Which metric `val_metric` holds.
    pub metric: TuneMetric,
    /// Rows used to train each trial.
    pub train_size: usize,
    /// Held-out rows used to score each trial.
    pub val_size: usize,
}

impl TuneResult {
    pub fn best_params(&self) -> TrialParams {
        self.best.params
    }

    pub fn best_val_metric(&self) -> f64 {
        self.best.val_metric
    }
}

impl TuneConfig {
    /// Check every cap and range, with an error naming the offending
    /// value and its limit. [`tune_mlp`] and [`train_with_params`] call
    /// this (or the per-params equivalent) before doing any work.
    pub fn validate(&self) -> Result<()> {
        validate_candidates("lrs", self.lrs.len())?;
        validate_candidates("hidden_sizes", self.hidden_sizes.len())?;
        validate_candidates("epochs_list", self.epochs_list.len())?;
        for &lr in &self.lrs {
            validate_lr(lr)?;
        }
        for &hidden in &self.hidden_sizes {
            validate_hidden(hidden)?;
        }
        for &epochs in &self.epochs_list {
            validate_epochs(epochs)?;
        }
        if !(self.val_fraction > 0.0 && self.val_fraction < 1.0) {
            return shape_err(format!(
                "tune: val_fraction must be strictly between 0 and 1, got {}",
                self.val_fraction
            ));
        }
        if self.batch_size == 0 || self.batch_size > MAX_BATCH_SIZE {
            return shape_err(format!(
                "tune: batch_size must be in 1..={MAX_BATCH_SIZE}, got {}",
                self.batch_size
            ));
        }
        if let Some((low, high)) = self.lr_range {
            validate_lr(low)?;
            validate_lr(high)?;
            if low >= high {
                return shape_err(format!(
                    "tune: lr_range low ({low}) must be below high ({high})"
                ));
            }
        }
        match self.search {
            SearchKind::Grid => {
                let product = self
                    .lrs
                    .len()
                    .checked_mul(self.hidden_sizes.len())
                    .and_then(|n| n.checked_mul(self.epochs_list.len()));
                match product {
                    Some(n) if n <= MAX_TRIALS => {}
                    _ => {
                        return shape_err(format!(
                            "tune: grid search would run {} lrs x {} hidden_sizes x {} epochs_list \
                             = more than {MAX_TRIALS} trials (limit {MAX_TRIALS}); \
                             shrink a list or use random search",
                            self.lrs.len(),
                            self.hidden_sizes.len(),
                            self.epochs_list.len()
                        ));
                    }
                }
            }
            SearchKind::Random => {
                if self.trials == 0 || self.trials > MAX_TRIALS {
                    return shape_err(format!(
                        "tune: trials must be in 1..={MAX_TRIALS} for random search, got {}",
                        self.trials
                    ));
                }
                if self.log_uniform_lr && self.lr_range.is_none() {
                    let (low, high) = self.lrs_min_max();
                    if !(low < high) {
                        return shape_err(
                            "tune: log_uniform_lr needs lr_range set or at least two \
                             distinct values in lrs to span a range",
                        );
                    }
                }
            }
        }
        Ok(())
    }

    fn lrs_min_max(&self) -> (f32, f32) {
        let low = self.lrs.iter().copied().fold(f32::INFINITY, f32::min);
        let high = self.lrs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        (low, high)
    }

    /// The parameter combinations to try, in search order.
    fn trial_params(&self) -> Vec<TrialParams> {
        match self.search {
            SearchKind::Grid => {
                let mut out = Vec::new();
                for &lr in &self.lrs {
                    for &hidden in &self.hidden_sizes {
                        for &epochs in &self.epochs_list {
                            out.push(TrialParams { lr, hidden, epochs });
                        }
                    }
                }
                out
            }
            SearchKind::Random => {
                // Distinct stream from the split/init seeds so sampling
                // does not correlate with either.
                let mut rng = Rng::new(self.seed ^ 0x7A6E_5EED_0000_0001);
                (0..self.trials)
                    .map(|_| {
                        let lr = if self.log_uniform_lr {
                            let (low, high) = self.lr_range.unwrap_or_else(|| self.lrs_min_max());
                            // Log-uniform: uniform in log space, so each
                            // decade is equally likely.
                            let t = rng.next_f32() as f64;
                            ((low as f64).ln() + t * ((high as f64).ln() - (low as f64).ln())).exp()
                                as f32
                        } else {
                            self.lrs[rng.below(self.lrs.len())]
                        };
                        TrialParams {
                            lr,
                            hidden: self.hidden_sizes[rng.below(self.hidden_sizes.len())],
                            epochs: self.epochs_list[rng.below(self.epochs_list.len())],
                        }
                    })
                    .collect()
            }
        }
    }
}

fn validate_candidates(name: &str, len: usize) -> Result<()> {
    if len == 0 {
        return shape_err(format!("tune: {name} must not be empty"));
    }
    if len > MAX_CANDIDATES {
        return shape_err(format!(
            "tune: {name} has {len} entries (limit {MAX_CANDIDATES})"
        ));
    }
    Ok(())
}

fn validate_lr(lr: f32) -> Result<()> {
    if !lr.is_finite() || lr <= 0.0 || lr > MAX_LR {
        return shape_err(format!(
            "tune: learning rate must be finite and in (0, {MAX_LR}], got {lr}"
        ));
    }
    Ok(())
}

fn validate_hidden(hidden: usize) -> Result<()> {
    if hidden == 0 || hidden > MAX_HIDDEN {
        return shape_err(format!(
            "tune: hidden size must be in 1..={MAX_HIDDEN}, got {hidden}"
        ));
    }
    Ok(())
}

fn validate_epochs(epochs: usize) -> Result<()> {
    if epochs == 0 || epochs > MAX_EPOCHS {
        return shape_err(format!(
            "tune: epochs must be in 1..={MAX_EPOCHS}, got {epochs}"
        ));
    }
    Ok(())
}

fn validate_params(params: &TrialParams) -> Result<()> {
    validate_lr(params.lr)?;
    validate_hidden(params.hidden)?;
    validate_epochs(params.epochs)
}

/// Output width for a dataset, validating the parts tuning depends on:
/// finite values everywhere, and at least two classes for
/// classification (a single class would make accuracy meaningless).
fn output_dim(dataset: &Dataset) -> Result<usize> {
    if dataset.inputs().iter().flatten().any(|v| !v.is_finite()) {
        return shape_err("tune: dataset inputs contain non-finite values");
    }
    if dataset.is_classification() {
        let classes = dataset.labels().iter().max().map(|m| m + 1).unwrap_or(0);
        if classes < 2 {
            return shape_err(format!(
                "tune: classification dataset needs at least 2 classes, got {classes}"
            ));
        }
        Ok(classes)
    } else {
        if dataset.targets().iter().flatten().any(|v| !v.is_finite()) {
            return shape_err("tune: dataset targets contain non-finite values");
        }
        Ok(dataset.target_dim())
    }
}

/// Split `dataset` into `(train, validation)` with about
/// `val_fraction` of rows held out.
///
/// Classification splits are stratified: each class contributes
/// `round(count * val_fraction)` validation rows, clamped so a class
/// with at least two rows keeps at least one row on each side (a
/// singleton class stays entirely in training). Regression rows are
/// shuffled with `seed` and cut once. Either way the split is
/// deterministic for a given seed, and both sides are non-empty or an
/// error is returned.
pub fn split_dataset(
    dataset: &Dataset,
    val_fraction: f32,
    seed: u64,
) -> Result<(Dataset, Dataset)> {
    if !(val_fraction > 0.0 && val_fraction < 1.0) {
        return shape_err(format!(
            "tune: val_fraction must be strictly between 0 and 1, got {val_fraction}"
        ));
    }
    if dataset.len() < 2 {
        return shape_err(format!(
            "tune: need at least 2 rows to split into train/validation, got {}",
            dataset.len()
        ));
    }
    let mut rng = Rng::new(seed ^ 0x7A6E_5EED_0000_0002);
    let mut val_idx: Vec<usize> = Vec::new();
    let mut in_val = vec![false; dataset.len()];

    if dataset.is_classification() {
        let classes = dataset.labels().iter().max().map(|m| m + 1).unwrap_or(0);
        for class in 0..classes {
            let mut rows: Vec<usize> = dataset
                .labels()
                .iter()
                .enumerate()
                .filter(|(_, &label)| label == class)
                .map(|(i, _)| i)
                .collect();
            if rows.len() < 2 {
                continue; // singleton class: train-only
            }
            rng.shuffle(&mut rows);
            let take =
                ((rows.len() as f32 * val_fraction).round() as usize).clamp(1, rows.len() - 1);
            for &i in &rows[..take] {
                in_val[i] = true;
                val_idx.push(i);
            }
        }
        if val_idx.is_empty() {
            return shape_err(
                "tune: cannot hold out a validation set: every class has only one row",
            );
        }
    } else {
        let mut rows: Vec<usize> = (0..dataset.len()).collect();
        rng.shuffle(&mut rows);
        let take =
            ((dataset.len() as f32 * val_fraction).round() as usize).clamp(1, dataset.len() - 1);
        for &i in &rows[..take] {
            in_val[i] = true;
            val_idx.push(i);
        }
    }

    let train_idx: Vec<usize> = (0..dataset.len()).filter(|&i| !in_val[i]).collect();
    // Keep both sides in original row order; shuffling for training is
    // the DataLoader's job.
    val_idx.sort_unstable();
    Ok((subset(dataset, &train_idx)?, subset(dataset, &val_idx)?))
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

/// Train one MLP with `params` on `dataset` (all of it) and return the
/// model plus its final-epoch mean training loss (`f64::INFINITY` if
/// training diverged). `seed` drives weight init and batch shuffling.
///
/// This is the shared core of every search trial and of [`train_best`];
/// it is public so an integrator can also retrain arbitrary parameters
/// (e.g. a runner-up) and still get the final loss a
/// `checkpoint::ModelFile` wants.
pub fn train_with_params(
    dataset: &Dataset,
    params: &TrialParams,
    batch_size: usize,
    activation: Activation,
    seed: u64,
) -> Result<(Mlp, f64)> {
    validate_params(params)?;
    if batch_size == 0 || batch_size > MAX_BATCH_SIZE {
        return shape_err(format!(
            "tune: batch_size must be in 1..={MAX_BATCH_SIZE}, got {batch_size}"
        ));
    }
    let out_dim = output_dim(dataset)?;
    let mut model = Mlp::new(
        &[dataset.input_dim(), params.hidden, out_dim],
        activation,
        &mut Rng::new(seed),
    )?;
    let mut loader = DataLoader::new(
        dataset.clone(),
        batch_size,
        true,
        seed ^ 0x7A6E_5EED_0000_0003,
    )?;
    let mut optimizer = AdamW::new(params.lr);
    let mut final_loss = f64::INFINITY;
    for _ in 0..params.epochs {
        final_loss = if dataset.is_classification() {
            train_epoch_classification(&mut model, &mut loader, &mut optimizer)?
        } else {
            train_epoch_regression(&mut model, &mut loader, &mut optimizer)?
        };
    }
    if !final_loss.is_finite() {
        final_loss = f64::INFINITY;
    }
    Ok((model, final_loss))
}

/// Score `model` on a held-out dataset. Own argmax (not
/// `train::accuracy`) so a diverged trial with NaN logits scores as
/// wrong instead of panicking on a NaN comparison.
fn val_metric(model: &Mlp, val: &Dataset, metric: TuneMetric) -> Result<f64> {
    let flat: Vec<f32> = val.inputs().iter().flatten().copied().collect();
    let outputs = model.predict(&flat, val.len())?;
    let out_dim = model.output_dim();
    let value = match metric {
        TuneMetric::ClassificationAccuracy => {
            let mut correct = 0usize;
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
            }
            correct as f64 / val.len() as f64
        }
        TuneMetric::RegressionRmse => {
            let mut sq_err = 0.0f64;
            let mut count = 0usize;
            for (i, target) in val.targets().iter().enumerate() {
                for (j, &want) in target.iter().enumerate() {
                    let diff = outputs[i * out_dim + j] as f64 - want as f64;
                    sq_err += diff * diff;
                    count += 1;
                }
            }
            (sq_err / count as f64).sqrt()
        }
    };
    Ok(if value.is_finite() {
        value
    } else {
        match metric {
            // Accuracy is bounded and finite by construction; RMSE is
            // the one that can diverge.
            TuneMetric::ClassificationAccuracy => 0.0,
            TuneMetric::RegressionRmse => f64::INFINITY,
        }
    })
}

/// Run the search described by `config` over `dataset`.
///
/// Each trial trains on the training split only and is scored on the
/// held-out validation split, so the best parameters are chosen without
/// ever training on the rows that judged them. Use [`train_best`] to
/// retrain the winner on all rows for the model you ship.
pub fn tune_mlp(dataset: &Dataset, config: &TuneConfig) -> Result<TuneResult> {
    config.validate()?;
    output_dim(dataset)?; // fail fast on bad data before splitting
    let (train, val) = split_dataset(dataset, config.val_fraction, config.seed)?;
    let metric = if dataset.is_classification() {
        TuneMetric::ClassificationAccuracy
    } else {
        TuneMetric::RegressionRmse
    };

    let mut trials: Vec<TrialRecord> = Vec::new();
    for (index, params) in config.trial_params().into_iter().enumerate() {
        // Per-trial seed: same search order => same init/shuffle for a
        // given trial, independent of how many trials came before it
        // in wall-clock terms.
        let trial_seed = config
            .seed
            .wrapping_add((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (model, train_loss) = train_with_params(
            &train,
            &params,
            config.batch_size,
            config.activation,
            trial_seed,
        )?;
        let score = val_metric(&model, &val, metric)?;
        trials.push(TrialRecord {
            index,
            params,
            val_metric: score,
            train_loss,
        });
    }

    // validate() guarantees at least one trial.
    let mut best = trials[0];
    for &record in &trials[1..] {
        if metric.is_better(record.val_metric, best.val_metric) {
            best = record;
        }
    }
    Ok(TuneResult {
        best,
        trials,
        metric,
        train_size: train.len(),
        val_size: val.len(),
    })
}

/// Retrain the winning parameters from `result` on the **full**
/// `dataset` (training + validation rows) and return the trained
/// [`Mlp`] — the same model type the existing `train` path saves, so
/// the integrator can drop `model.params().to_vec()` and
/// `model.sizes()` into a `checkpoint::ModelFile` and call
/// `checkpoint::save_model_any` (`.gguf` / `.bin` / `.json`).
///
/// `config` supplies the batch size, activation, and seed; its search
/// fields are not re-validated, only the winning parameters are. If the
/// final training loss is also needed (for `ModelFile::final_loss`),
/// call [`train_with_params`] with `result.best_params()`,
/// `config.batch_size`, `config.activation`, and `config.seed`
/// instead — that reproduces the identical model, plus the loss.
pub fn train_best(dataset: &Dataset, config: &TuneConfig, result: &TuneResult) -> Result<Mlp> {
    let (model, _final_loss) = train_with_params(
        dataset,
        &result.best_params(),
        config.batch_size,
        config.activation,
        config.seed,
    )?;
    Ok(model)
}
