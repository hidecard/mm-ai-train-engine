//! Training-loop helpers wiring the whole engine together:
//! forward -> loss -> backward -> collect grads -> optimizer step.
//!
//! The plain `train_epoch_*` helpers keep their original behaviour
//! (constant learning rate, no clipping). The `*_with_options` variants
//! additionally apply an [`LrSchedule`] and global-norm gradient clipping
//! from a [`TrainOptions`], which carries the step counter across epochs
//! (and across checkpoint resume: restore `options.step` and the run
//! continues at exactly the scheduled rate).

use crate::data::DataLoader;
use crate::error::{shape_err, Result};
use crate::nn::Mlp;
use crate::optim::Optimizer;
use crate::schedule::{clip_grad_norm, LrSchedule};
use crate::tape::Tape;

/// Per-run training options for the `*_with_options` epoch helpers.
///
/// Reuse the **same** `TrainOptions` for every epoch of a run: `step`
/// counts optimizer updates across epochs, which is what the schedule is
/// indexed by. To resume a checkpointed run, set `step` (and `base_lr`)
/// from the saved [`crate::checkpoint::ResumeState`] before continuing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainOptions {
    /// Learning-rate schedule, indexed by `step`.
    pub schedule: LrSchedule,
    /// The run's base (peak) learning rate the schedule scales.
    ///
    /// `None` means "capture `optimizer.lr()` on first use and remember
    /// it here" — so a resumed run, whose optimizer already sits at a
    /// decayed rate, should pass the original base rate explicitly.
    pub base_lr: Option<f32>,
    /// Global-norm gradient clipping cap, applied before every optimizer
    /// step. `None` disables clipping.
    pub grad_clip: Option<f32>,
    /// Optimizer updates already taken in this run (the schedule index of
    /// the next update). Advanced by the epoch helpers, one per batch.
    pub step: u64,
}

impl TrainOptions {
    /// Options with an explicit base learning rate and no clipping.
    pub fn new(schedule: LrSchedule, base_lr: f32) -> Self {
        Self {
            schedule,
            base_lr: Some(base_lr),
            grad_clip: None,
            step: 0,
        }
    }

    /// Enable global-norm gradient clipping at `max_norm`.
    pub fn with_grad_clip(mut self, max_norm: f32) -> Self {
        self.grad_clip = Some(max_norm);
        self
    }

    /// Start counting from `step` instead of 0 (checkpoint resume).
    pub fn with_start_step(mut self, step: u64) -> Self {
        self.step = step;
        self
    }

    fn validate(&self) -> Result<()> {
        self.schedule.validate()?;
        if let Some(base_lr) = self.base_lr {
            if !base_lr.is_finite() || base_lr < 0.0 {
                return shape_err(format!(
                    "train options: base_lr must be finite and >= 0, got {base_lr}"
                ));
            }
        }
        if let Some(max_norm) = self.grad_clip {
            if !max_norm.is_finite() || max_norm <= 0.0 {
                return shape_err(format!(
                    "train options: grad_clip must be finite and > 0, got {max_norm}"
                ));
            }
        }
        Ok(())
    }

    /// Resolve (and remember) the base rate, then set the optimizer's
    /// rate for the update at the current step.
    fn apply_lr(&mut self, optimizer: &mut dyn Optimizer) -> f32 {
        let base_lr = match self.base_lr {
            Some(base_lr) => base_lr,
            None => {
                let captured = optimizer.lr();
                self.base_lr = Some(captured);
                captured
            }
        };
        let lr = self.schedule.lr_at(self.step, base_lr);
        optimizer.set_lr(lr);
        lr
    }
}

impl Default for TrainOptions {
    /// Constant schedule at the optimizer's own rate, no clipping —
    /// exactly the plain `train_epoch_*` behaviour.
    fn default() -> Self {
        Self {
            schedule: LrSchedule::Constant,
            base_lr: None,
            grad_clip: None,
            step: 0,
        }
    }
}

/// What one epoch did, beyond its mean loss.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainEpochStats {
    /// Sample-weighted mean loss over the epoch.
    pub loss: f64,
    /// Optimizer updates taken during the epoch (one per batch).
    pub steps: u64,
    /// Learning rate used for the epoch's last update.
    pub last_lr: f32,
    /// Largest pre-clip gradient norm seen in the epoch (`0.0` when
    /// clipping was disabled and norms were not measured).
    pub max_grad_norm: f32,
}

#[derive(Clone, Copy)]
enum Task {
    Classification,
    Regression,
}

fn train_epoch(
    model: &mut Mlp,
    loader: &mut DataLoader,
    optimizer: &mut dyn Optimizer,
    options: &mut TrainOptions,
    task: Task,
) -> Result<TrainEpochStats> {
    options.validate()?;
    let mut total_loss = 0.0f64;
    let mut total_samples = 0usize;
    let mut steps = 0u64;
    let mut last_lr = optimizer.lr();
    let mut max_grad_norm = 0.0f32;
    for batch in loader.batches() {
        let mut tape = Tape::new();
        let x = tape.leaf(batch.x.clone(), vec![batch.batch, batch.input_dim])?;
        let (output, leaf_ids) = model.forward(&mut tape, x)?;
        let loss = match task {
            Task::Classification => tape.softmax_cross_entropy(output, &batch.labels)?,
            Task::Regression => tape.mse(output, &batch.y)?,
        };
        total_loss += tape.scalar(loss)? as f64 * batch.batch as f64;
        total_samples += batch.batch;

        tape.backward(loss)?;
        model.zero_grad();
        model.collect_grads(&tape, &leaf_ids)?;
        if let Some(max_norm) = options.grad_clip {
            let norm = clip_grad_norm(model.params_mut(), max_norm);
            if norm > max_grad_norm {
                max_grad_norm = norm;
            }
        }
        last_lr = options.apply_lr(optimizer);
        optimizer.step(model.params_mut());
        options.step += 1;
        steps += 1;
    }
    Ok(TrainEpochStats {
        loss: total_loss / total_samples as f64,
        steps,
        last_lr,
        max_grad_norm,
    })
}

/// Train `model` for one epoch of classification (softmax cross-entropy).
/// Returns the sample-weighted mean loss over the epoch.
pub fn train_epoch_classification(
    model: &mut Mlp,
    loader: &mut DataLoader,
    optimizer: &mut dyn Optimizer,
) -> Result<f64> {
    train_epoch_classification_with_options(model, loader, optimizer, &mut TrainOptions::default())
}

/// Train `model` for one epoch of regression (MSE loss).
/// Returns the sample-weighted mean loss over the epoch.
pub fn train_epoch_regression(
    model: &mut Mlp,
    loader: &mut DataLoader,
    optimizer: &mut dyn Optimizer,
) -> Result<f64> {
    train_epoch_regression_with_options(model, loader, optimizer, &mut TrainOptions::default())
}

/// [`train_epoch_classification`] with an LR schedule and gradient
/// clipping from `options` (reuse the same options across epochs).
/// Returns the sample-weighted mean loss over the epoch.
pub fn train_epoch_classification_with_options(
    model: &mut Mlp,
    loader: &mut DataLoader,
    optimizer: &mut dyn Optimizer,
    options: &mut TrainOptions,
) -> Result<f64> {
    Ok(train_epoch(model, loader, optimizer, options, Task::Classification)?.loss)
}

/// [`train_epoch_regression`] with an LR schedule and gradient clipping
/// from `options` (reuse the same options across epochs).
/// Returns the sample-weighted mean loss over the epoch.
pub fn train_epoch_regression_with_options(
    model: &mut Mlp,
    loader: &mut DataLoader,
    optimizer: &mut dyn Optimizer,
    options: &mut TrainOptions,
) -> Result<f64> {
    Ok(train_epoch(model, loader, optimizer, options, Task::Regression)?.loss)
}

/// [`train_epoch_classification_with_options`], also reporting the steps
/// taken, the last learning rate used, and the largest pre-clip gradient
/// norm — the numbers a training log wants.
pub fn train_epoch_classification_with_stats(
    model: &mut Mlp,
    loader: &mut DataLoader,
    optimizer: &mut dyn Optimizer,
    options: &mut TrainOptions,
) -> Result<TrainEpochStats> {
    train_epoch(model, loader, optimizer, options, Task::Classification)
}

/// [`train_epoch_regression_with_options`], also reporting the steps
/// taken, the last learning rate used, and the largest pre-clip gradient
/// norm — the numbers a training log wants.
pub fn train_epoch_regression_with_stats(
    model: &mut Mlp,
    loader: &mut DataLoader,
    optimizer: &mut dyn Optimizer,
    options: &mut TrainOptions,
) -> Result<TrainEpochStats> {
    train_epoch(model, loader, optimizer, options, Task::Regression)
}

/// Classification accuracy of `model` on a flat batch of inputs.
pub fn accuracy(model: &Mlp, inputs: &[f32], labels: &[usize]) -> Result<f32> {
    let batch = labels.len();
    let logits = model.predict(inputs, batch)?;
    let classes = model.output_dim();
    let mut correct = 0usize;
    for i in 0..batch {
        let row = &logits[i * classes..(i + 1) * classes];
        let predicted = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        if predicted == labels[i] {
            correct += 1;
        }
    }
    Ok(correct as f32 / batch as f32)
}
