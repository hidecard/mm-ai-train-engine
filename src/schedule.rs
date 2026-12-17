//! Training-quality primitives: learning-rate schedules, global-norm
//! gradient clipping, and early stopping.
//!
//! All three are small, deterministic and allocation-free in the hot loop:
//!
//! - [`LrSchedule::lr_at`] is a pure function of `(step, base_lr)`, where
//!   `step` is the **0-based index of the optimizer update about to happen**
//!   (the first update of a run is step 0). Keeping it pure is what makes
//!   checkpoint resume exact: store the step counter, and the resumed run
//!   asks for exactly the learning rates the uninterrupted run would have.
//! - [`clip_grad_norm`] rescales every parameter's gradient by one common
//!   factor when the global L2 norm exceeds a cap, preserving direction.
//! - [`EarlyStopping`] watches a validation loss and reports when it has
//!   stopped improving for `patience` consecutive evaluations.
//!
//! Schedules are built through validated constructors
//! ([`LrSchedule::cosine`], [`LrSchedule::warmup_cosine`],
//! [`LrSchedule::step_decay`]); the enum variants are public for pattern
//! matching and serialization, and [`LrSchedule::validate`] re-checks a
//! value that was built by hand or read from a file. `lr_at` itself never
//! panics: out-of-range fields are clamped defensively.

use crate::error::{shape_err, Result};
use crate::nn::Param;

/// A learning-rate schedule: maps `(step, base_lr)` to the learning rate
/// for that update. See the module docs for the step convention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LrSchedule {
    /// Always `base_lr`.
    Constant,
    /// Cosine decay from `base_lr` (step 0) to
    /// `base_lr * min_lr_ratio` (step `total_steps`, and beyond).
    Cosine {
        /// Step at which the minimum is reached. Must be at least 1.
        total_steps: u64,
        /// Floor as a fraction of `base_lr`, in `[0, 1]`.
        min_lr_ratio: f32,
    },
    /// Linear warmup, then cosine decay. During warmup
    /// (`step < warmup_steps`) the rate ramps as
    /// `base_lr * (step + 1) / warmup_steps`, so the first update already
    /// uses a non-zero rate and step `warmup_steps - 1` reaches `base_lr`.
    /// From step `warmup_steps` on it follows a cosine from `base_lr` down
    /// to `base_lr * min_lr_ratio` at step `total_steps`.
    WarmupCosine {
        /// Number of warmup updates. Must be at least 1 and at most
        /// `total_steps`.
        warmup_steps: u64,
        /// Step at which the minimum is reached. Must be at least 1.
        total_steps: u64,
        /// Floor as a fraction of `base_lr`, in `[0, 1]`.
        min_lr_ratio: f32,
    },
    /// Multiply by `gamma` every `step_size` updates:
    /// `base_lr * gamma^(step / step_size)`, floored at
    /// `base_lr * min_lr_ratio`.
    Step {
        /// Updates between decays. Must be at least 1.
        step_size: u64,
        /// Decay factor per interval, in `(0, 1]`.
        gamma: f32,
        /// Floor as a fraction of `base_lr`, in `[0, 1]`.
        min_lr_ratio: f32,
    },
}

fn check_ratio(min_lr_ratio: f32) -> Result<()> {
    if !min_lr_ratio.is_finite() || !(0.0..=1.0).contains(&min_lr_ratio) {
        return shape_err(format!(
            "min_lr_ratio must be finite and in [0, 1], got {min_lr_ratio}"
        ));
    }
    Ok(())
}

impl LrSchedule {
    /// Cosine decay reaching `base_lr * min_lr_ratio` at `total_steps`.
    pub fn cosine(total_steps: u64, min_lr_ratio: f32) -> Result<Self> {
        let schedule = LrSchedule::Cosine {
            total_steps,
            min_lr_ratio,
        };
        schedule.validate()?;
        Ok(schedule)
    }

    /// Linear warmup for `warmup_steps`, then cosine decay to
    /// `base_lr * min_lr_ratio` at `total_steps`.
    pub fn warmup_cosine(warmup_steps: u64, total_steps: u64, min_lr_ratio: f32) -> Result<Self> {
        let schedule = LrSchedule::WarmupCosine {
            warmup_steps,
            total_steps,
            min_lr_ratio,
        };
        schedule.validate()?;
        Ok(schedule)
    }

    /// Step decay: multiply by `gamma` every `step_size` updates, floored
    /// at `base_lr * min_lr_ratio`.
    pub fn step_decay(step_size: u64, gamma: f32, min_lr_ratio: f32) -> Result<Self> {
        let schedule = LrSchedule::Step {
            step_size,
            gamma,
            min_lr_ratio,
        };
        schedule.validate()?;
        Ok(schedule)
    }

    /// Check that every field is in range. The constructors call this;
    /// call it yourself for a schedule built by hand or deserialized.
    pub fn validate(&self) -> Result<()> {
        match *self {
            LrSchedule::Constant => Ok(()),
            LrSchedule::Cosine {
                total_steps,
                min_lr_ratio,
            } => {
                if total_steps == 0 {
                    return shape_err("cosine schedule: total_steps must be at least 1");
                }
                check_ratio(min_lr_ratio)
            }
            LrSchedule::WarmupCosine {
                warmup_steps,
                total_steps,
                min_lr_ratio,
            } => {
                if total_steps == 0 {
                    return shape_err("warmup-cosine schedule: total_steps must be at least 1");
                }
                if warmup_steps == 0 {
                    return shape_err(
                        "warmup-cosine schedule: warmup_steps must be at least 1 \
                         (use cosine() for no warmup)",
                    );
                }
                if warmup_steps > total_steps {
                    return shape_err(format!(
                        "warmup-cosine schedule: warmup_steps {warmup_steps} exceeds \
                         total_steps {total_steps}"
                    ));
                }
                check_ratio(min_lr_ratio)
            }
            LrSchedule::Step {
                step_size,
                gamma,
                min_lr_ratio,
            } => {
                if step_size == 0 {
                    return shape_err("step schedule: step_size must be at least 1");
                }
                if !gamma.is_finite() || gamma <= 0.0 || gamma > 1.0 {
                    return shape_err(format!(
                        "step schedule: gamma must be finite and in (0, 1], got {gamma}"
                    ));
                }
                check_ratio(min_lr_ratio)
            }
        }
    }

    /// Short stable name: `"constant"`, `"cosine"`, `"warmup-cosine"` or
    /// `"step"`. Suitable for CLI flags and checkpoint metadata.
    pub fn name(&self) -> &'static str {
        match self {
            LrSchedule::Constant => "constant",
            LrSchedule::Cosine { .. } => "cosine",
            LrSchedule::WarmupCosine { .. } => "warmup-cosine",
            LrSchedule::Step { .. } => "step",
        }
    }

    /// Learning rate for update `step` (0-based) given the run's
    /// `base_lr`. Pure: same inputs, same output, no state.
    ///
    /// `base_lr` is expected finite and non-negative; anything else is
    /// returned unchanged rather than propagated through the schedule
    /// maths. Out-of-range schedule fields (only possible when a variant
    /// was constructed directly, bypassing the validated constructors)
    /// are clamped instead of panicking.
    pub fn lr_at(&self, step: u64, base_lr: f32) -> f32 {
        if !base_lr.is_finite() || base_lr <= 0.0 {
            return base_lr;
        }
        let factor = match *self {
            LrSchedule::Constant => 1.0,
            LrSchedule::Cosine {
                total_steps,
                min_lr_ratio,
            } => cosine_factor(step, total_steps, min_lr_ratio),
            LrSchedule::WarmupCosine {
                warmup_steps,
                total_steps,
                min_lr_ratio,
            } => {
                if step < warmup_steps {
                    (step + 1) as f64 / warmup_steps.max(1) as f64
                } else {
                    // Cosine phase: step == warmup_steps is its start
                    // (factor 1.0), step == total_steps its end (floor).
                    let span = total_steps.saturating_sub(warmup_steps);
                    if span == 0 {
                        1.0
                    } else {
                        cosine_factor(step - warmup_steps, span, min_lr_ratio)
                    }
                }
            }
            LrSchedule::Step {
                step_size,
                gamma,
                min_lr_ratio,
            } => {
                let decays = step / step_size.max(1);
                let gamma = if gamma.is_finite() {
                    gamma.clamp(f32::MIN_POSITIVE, 1.0) as f64
                } else {
                    1.0
                };
                let floor = clamp_ratio(min_lr_ratio);
                (gamma.powi(decays.min(i32::MAX as u64) as i32)).max(floor)
            }
        };
        (base_lr as f64 * factor) as f32
    }
}

fn clamp_ratio(min_lr_ratio: f32) -> f64 {
    if min_lr_ratio.is_finite() {
        min_lr_ratio.clamp(0.0, 1.0) as f64
    } else {
        0.0
    }
}

/// Cosine factor in `[min_lr_ratio, 1]`: 1 at step 0, floor at
/// `total_steps` and beyond, monotonically non-increasing.
fn cosine_factor(step: u64, total_steps: u64, min_lr_ratio: f32) -> f64 {
    let floor = clamp_ratio(min_lr_ratio);
    let progress = (step.min(total_steps) as f64 / total_steps.max(1) as f64).clamp(0.0, 1.0);
    floor + (1.0 - floor) * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos())
}

impl Default for LrSchedule {
    fn default() -> Self {
        LrSchedule::Constant
    }
}

/// Global L2 norm of every gradient in `params`, accumulated in `f64` so
/// large models do not overflow `f32` mid-sum.
pub fn grad_norm(params: &[Param]) -> f32 {
    let sum: f64 = params
        .iter()
        .flat_map(|p| p.grad.iter())
        .map(|g| (*g as f64) * (*g as f64))
        .sum();
    sum.sqrt() as f32
}

/// Clip gradients to a maximum global L2 norm, in place.
///
/// Returns the **pre-clip** norm (useful for logging / spotting exploding
/// gradients). If the norm is at or under `max_norm`, gradients are left
/// untouched. Otherwise every gradient is scaled by `max_norm / norm`, so
/// the post-clip norm equals `max_norm` (up to float rounding) and the
/// direction is preserved.
///
/// A non-positive or non-finite `max_norm` disables clipping (the norm is
/// still computed and returned). A non-finite norm (some gradient is
/// `inf`/`NaN`) is returned as-is without scaling: silently zeroing or
/// `NaN`-ing every gradient would hide the real problem upstream.
pub fn clip_grad_norm(params: &mut [Param], max_norm: f32) -> f32 {
    let norm = grad_norm(params);
    if !max_norm.is_finite() || max_norm <= 0.0 {
        return norm;
    }
    if norm > max_norm && norm.is_finite() {
        let scale = max_norm / norm;
        for param in params.iter_mut() {
            for g in &mut param.grad {
                *g *= scale;
            }
        }
    }
    norm
}

/// Early stopping on a validation loss.
///
/// Feed each evaluation to [`EarlyStopping::update`]; it returns `true`
/// when training should stop — i.e. the loss has failed to improve by
/// more than `min_delta` for `patience` consecutive evaluations.
/// [`EarlyStopping::is_best`] reports whether the most recent evaluation
/// was an improvement, which is the caller's cue to snapshot the weights
/// (this type deliberately does not own the model).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EarlyStopping {
    patience: usize,
    min_delta: f64,
    best: f64,
    wait: usize,
    last_was_best: bool,
}

impl EarlyStopping {
    /// `patience` is how many consecutive non-improving evaluations are
    /// tolerated before stopping (at least 1). An evaluation counts as an
    /// improvement only if it beats the best loss so far by strictly more
    /// than `min_delta` (finite, at least 0; use 0 for "any improvement").
    pub fn new(patience: usize, min_delta: f64) -> Result<Self> {
        if patience == 0 {
            return shape_err("early stopping: patience must be at least 1");
        }
        if !min_delta.is_finite() || min_delta < 0.0 {
            return shape_err(format!(
                "early stopping: min_delta must be finite and >= 0, got {min_delta}"
            ));
        }
        Ok(Self {
            patience,
            min_delta,
            best: f64::INFINITY,
            wait: 0,
            last_was_best: false,
        })
    }

    /// Rebuild from serialized state (checkpoint resume). `best` may be
    /// `f64::INFINITY` when no evaluation has happened yet.
    pub fn from_state(
        patience: usize,
        min_delta: f64,
        best: f64,
        wait: usize,
        last_was_best: bool,
    ) -> Result<Self> {
        let mut stopper = Self::new(patience, min_delta)?;
        if best.is_nan() || best == f64::NEG_INFINITY {
            return shape_err(format!("early stopping: invalid best loss {best}"));
        }
        stopper.best = best;
        stopper.wait = wait;
        stopper.last_was_best = last_was_best;
        Ok(stopper)
    }

    /// Record one validation loss. Returns `true` when training should
    /// stop now. A non-finite loss (`NaN`/`inf`) never counts as an
    /// improvement.
    pub fn update(&mut self, val_loss: f64) -> bool {
        if val_loss.is_finite() && val_loss < self.best - self.min_delta {
            self.best = val_loss;
            self.wait = 0;
            self.last_was_best = true;
            false
        } else {
            self.wait += 1;
            self.last_was_best = false;
            self.wait >= self.patience
        }
    }

    /// Whether the most recent [`update`](Self::update) improved on the
    /// best loss — snapshot the weights when this is `true`.
    pub fn is_best(&self) -> bool {
        self.last_was_best
    }

    /// Best (lowest) validation loss seen so far; `f64::INFINITY` before
    /// the first finite evaluation.
    pub fn best(&self) -> f64 {
        self.best
    }

    /// Consecutive non-improving evaluations since the last improvement.
    pub fn wait(&self) -> usize {
        self.wait
    }

    pub fn patience(&self) -> usize {
        self.patience
    }

    pub fn min_delta(&self) -> f64 {
        self.min_delta
    }

    /// Forget all evaluations, keeping `patience` / `min_delta`.
    pub fn reset(&mut self) {
        self.best = f64::INFINITY;
        self.wait = 0;
        self.last_was_best = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_validate() {
        assert!(LrSchedule::cosine(0, 0.1).is_err());
        assert!(LrSchedule::cosine(10, -0.1).is_err());
        assert!(LrSchedule::cosine(10, 1.1).is_err());
        assert!(LrSchedule::cosine(10, f32::NAN).is_err());
        assert!(LrSchedule::warmup_cosine(0, 10, 0.1).is_err());
        assert!(LrSchedule::warmup_cosine(11, 10, 0.1).is_err());
        assert!(LrSchedule::step_decay(0, 0.5, 0.0).is_err());
        assert!(LrSchedule::step_decay(5, 0.0, 0.0).is_err());
        assert!(LrSchedule::step_decay(5, 1.5, 0.0).is_err());
        assert!(EarlyStopping::new(0, 0.0).is_err());
        assert!(EarlyStopping::new(3, -1.0).is_err());
    }
}
