//! Optimizers: SGD with momentum, and AdamW.
//!
//! Optimizers own their per-parameter state (velocity / moment estimates),
//! allocated lazily on the first step to match the parameter shapes.
//! `step` reads `param.grad` and updates `param.data` in place; it does not
//! clear gradients (the training loop zeroes them each step).
//!
//! The learning rate can be changed between steps with
//! [`Optimizer::set_lr`] — that is how [`crate::schedule::LrSchedule`]
//! drives an optimizer. Both built-in optimizers also expose their full
//! state ([`AdamW::state`] / [`Sgd::state`]) so a checkpoint can resume
//! training exactly where it stopped; see [`crate::checkpoint`].

use crate::error::{Error, Result};
use crate::nn::Param;

/// Anything that can update parameters from their gradients.
pub trait Optimizer {
    fn step(&mut self, params: &mut [Param]);

    /// Set the learning rate used by the next [`step`](Optimizer::step).
    /// Schedules call this before every update. The default ignores the
    /// value (for optimizers with no learning rate); [`Sgd`] and [`AdamW`]
    /// override it. A negative or non-finite rate is ignored by the
    /// built-in optimizers rather than corrupting the weights.
    fn set_lr(&mut self, _lr: f32) {}

    /// Current learning rate. The default is 0 for optimizers that do not
    /// expose one; training helpers use this as the schedule's base rate
    /// when the caller does not supply one explicitly.
    fn lr(&self) -> f32 {
        0.0
    }
}

fn accept_lr(lr: f32) -> Option<f32> {
    if lr.is_finite() && lr >= 0.0 {
        Some(lr)
    } else {
        None
    }
}

fn check_state_shapes(what: &str, state: &[Vec<f32>], params: &[Param]) -> Result<()> {
    if state.len() != params.len() {
        return Err(Error::Checkpoint(format!(
            "{what} state has {} parameter buffers, model has {} params",
            state.len(),
            params.len()
        )));
    }
    for (buffer, param) in state.iter().zip(params) {
        if buffer.len() != param.numel() {
            return Err(Error::Checkpoint(format!(
                "{what} state for param {:?} has {} values, model param has {}",
                param.name,
                buffer.len(),
                param.numel()
            )));
        }
        if buffer.iter().any(|v| !v.is_finite()) {
            return Err(Error::Checkpoint(format!(
                "{what} state for param {:?} contains non-finite values",
                param.name
            )));
        }
    }
    Ok(())
}

/// Stochastic gradient descent with (heavy-ball) momentum.
///
/// `v = momentum * v - lr * grad;  data += v`
#[derive(Debug, Clone)]
pub struct Sgd {
    pub lr: f32,
    pub momentum: f32,
    velocity: Vec<Vec<f32>>,
}

/// Serializable snapshot of an [`Sgd`] optimizer (checkpoint resume).
/// `velocity` holds one buffer per parameter, in parameter order; it is
/// empty if the optimizer has not stepped yet.
#[derive(Debug, Clone, PartialEq)]
pub struct SgdState {
    pub lr: f32,
    pub momentum: f32,
    pub velocity: Vec<Vec<f32>>,
}

impl Sgd {
    pub fn new(lr: f32, momentum: f32) -> Self {
        Self {
            lr,
            momentum,
            velocity: Vec::new(),
        }
    }

    /// Snapshot the full optimizer state for a checkpoint.
    pub fn state(&self) -> SgdState {
        SgdState {
            lr: self.lr,
            momentum: self.momentum,
            velocity: self.velocity.clone(),
        }
    }

    /// Restore a snapshot taken by [`Sgd::state`], validating buffer
    /// shapes against `params` (the model being resumed). An empty
    /// velocity (never stepped) restores as a fresh optimizer.
    pub fn restore_state(&mut self, state: SgdState, params: &[Param]) -> Result<()> {
        if !state.velocity.is_empty() {
            check_state_shapes("sgd velocity", &state.velocity, params)?;
        }
        self.lr = state.lr;
        self.momentum = state.momentum;
        self.velocity = state.velocity;
        Ok(())
    }
}

impl Optimizer for Sgd {
    fn set_lr(&mut self, lr: f32) {
        if let Some(lr) = accept_lr(lr) {
            self.lr = lr;
        }
    }

    fn lr(&self) -> f32 {
        self.lr
    }

    fn step(&mut self, params: &mut [Param]) {
        if self.velocity.len() != params.len() {
            self.velocity = params.iter().map(|p| vec![0.0; p.numel()]).collect();
        }
        for (param, vel) in params.iter_mut().zip(&mut self.velocity) {
            for i in 0..param.data.len() {
                vel[i] = self.momentum * vel[i] - self.lr * param.grad[i];
                param.data[i] += vel[i];
            }
        }
    }
}

/// AdamW: Adam with decoupled weight decay (Loshchilov & Hutter).
///
/// Per step `t` (1-based), for each parameter element:
/// `m = b1*m + (1-b1)*g`, `v = b2*v + (1-b2)*g^2`, bias-corrected
/// `m_hat`, `v_hat`, then `data -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * data)`.
#[derive(Debug, Clone)]
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    t: u64,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl AdamW {
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            t: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Number of steps taken so far.
    pub fn step_count(&self) -> u64 {
        self.t
    }

    /// Snapshot the full optimizer state for a checkpoint: hyper-parameters,
    /// step count `t` (drives bias correction), and the `m` / `v` moment
    /// buffers (one per parameter, in parameter order; empty before the
    /// first step). Restoring this into a fresh [`AdamW`] and continuing
    /// produces exactly the updates an uninterrupted run would.
    pub fn state(&self) -> AdamWState {
        AdamWState {
            lr: self.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            weight_decay: self.weight_decay,
            t: self.t,
            m: self.m.clone(),
            v: self.v.clone(),
        }
    }

    /// Restore a snapshot taken by [`AdamW::state`], validating the moment
    /// buffers against `params` (the model being resumed). Errors — without
    /// modifying the optimizer — if the buffers do not match the model, so
    /// resuming a checkpoint onto a different architecture fails loudly.
    pub fn restore_state(&mut self, state: AdamWState, params: &[Param]) -> Result<()> {
        if state.m.is_empty() && state.v.is_empty() {
            if state.t != 0 {
                return Err(Error::Checkpoint(format!(
                    "adamw state has step count {} but no moment buffers",
                    state.t
                )));
            }
        } else {
            check_state_shapes("adamw m", &state.m, params)?;
            check_state_shapes("adamw v", &state.v, params)?;
        }
        for (name, value) in [
            ("lr", state.lr),
            ("beta1", state.beta1),
            ("beta2", state.beta2),
            ("eps", state.eps),
            ("weight_decay", state.weight_decay),
        ] {
            if !value.is_finite() {
                return Err(Error::Checkpoint(format!(
                    "adamw state {name} is not finite: {value}"
                )));
            }
        }
        self.lr = state.lr;
        self.beta1 = state.beta1;
        self.beta2 = state.beta2;
        self.eps = state.eps;
        self.weight_decay = state.weight_decay;
        self.t = state.t;
        self.m = state.m;
        self.v = state.v;
        Ok(())
    }
}

/// Serializable snapshot of an [`AdamW`] optimizer (checkpoint resume).
/// See [`AdamW::state`].
#[derive(Debug, Clone, PartialEq)]
pub struct AdamWState {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Steps taken so far (bias-correction exponent).
    pub t: u64,
    /// First-moment buffers, one per parameter in parameter order.
    pub m: Vec<Vec<f32>>,
    /// Second-moment buffers, one per parameter in parameter order.
    pub v: Vec<Vec<f32>>,
}

impl Optimizer for AdamW {
    fn set_lr(&mut self, lr: f32) {
        if let Some(lr) = accept_lr(lr) {
            self.lr = lr;
        }
    }

    fn lr(&self) -> f32 {
        self.lr
    }

    fn step(&mut self, params: &mut [Param]) {
        if self.m.len() != params.len() {
            self.m = params.iter().map(|p| vec![0.0; p.numel()]).collect();
            self.v = params.iter().map(|p| vec![0.0; p.numel()]).collect();
        }
        self.t += 1;
        let bias_correction1 = 1.0 - self.beta1.powi(self.t as i32);
        let bias_correction2 = 1.0 - self.beta2.powi(self.t as i32);
        for (idx, param) in params.iter_mut().enumerate() {
            for i in 0..param.data.len() {
                let g = param.grad[i];
                self.m[idx][i] = self.beta1 * self.m[idx][i] + (1.0 - self.beta1) * g;
                self.v[idx][i] = self.beta2 * self.v[idx][i] + (1.0 - self.beta2) * g * g;
                let m_hat = self.m[idx][i] / bias_correction1;
                let v_hat = self.v[idx][i] / bias_correction2;
                param.data[i] -= self.lr
                    * (m_hat / (v_hat.sqrt() + self.eps) + self.weight_decay * param.data[i]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn param(data: Vec<f32>, grad: Vec<f32>) -> Param {
        let n = data.len();
        let mut p = Param::new("p", vec![n], data).unwrap();
        p.grad = grad;
        p
    }

    #[test]
    fn sgd_plain_step() {
        let mut params = vec![param(vec![1.0, 2.0], vec![0.5, -0.5])];
        Sgd::new(0.1, 0.0).step(&mut params);
        assert!((params[0].data[0] - 0.95).abs() < 1e-7);
        assert!((params[0].data[1] - 2.05).abs() < 1e-7);
    }

    #[test]
    fn sgd_momentum_accumulates() {
        let mut params = vec![param(vec![0.0], vec![1.0])];
        let mut opt = Sgd::new(0.1, 0.9);
        opt.step(&mut params); // v = -0.1, data = -0.1
        assert!((params[0].data[0] + 0.1).abs() < 1e-7);
        opt.step(&mut params); // v = 0.9*-0.1 - 0.1 = -0.19, data = -0.29
        assert!((params[0].data[0] + 0.29).abs() < 1e-6);
    }

    #[test]
    fn adamw_first_step_moves_about_lr_against_grad() {
        // With bias correction, first Adam step is ~lr * sign(g).
        let mut params = vec![param(vec![1.0, 1.0], vec![0.3, -2.0])];
        let mut opt = AdamW::new(0.01);
        opt.step(&mut params);
        assert!(
            (params[0].data[0] - 0.99).abs() < 1e-5,
            "{}",
            params[0].data[0]
        );
        assert!(
            (params[0].data[1] - 1.01).abs() < 1e-5,
            "{}",
            params[0].data[1]
        );
        assert_eq!(opt.step_count(), 1);
    }

    #[test]
    fn adamw_weight_decay_shrinks_even_with_zero_grad() {
        let mut params = vec![param(vec![1.0], vec![0.0])];
        AdamW::new(0.1).with_weight_decay(0.1).step(&mut params);
        // data -= lr * wd * data = 0.01
        assert!((params[0].data[0] - 0.99).abs() < 1e-7);
    }

    #[test]
    fn optimizers_minimise_a_quadratic() {
        // f(x) = (x - 3)^2, grad = 2(x - 3). Both optimizers should reach ~3.
        for use_adam in [false, true] {
            let mut params = vec![param(vec![0.0], vec![0.0])];
            let mut sgd = Sgd::new(0.1, 0.9);
            let mut adam = AdamW::new(0.05);
            for _ in 0..500 {
                params[0].grad[0] = 2.0 * (params[0].data[0] - 3.0);
                if use_adam {
                    adam.step(&mut params);
                } else {
                    sgd.step(&mut params);
                }
            }
            assert!(
                (params[0].data[0] - 3.0).abs() < 0.05,
                "adam={use_adam} x={}",
                params[0].data[0]
            );
        }
    }
}
