//! Time-series forecasting: window MLP or single-layer GRU.
//!
//! Two model kinds ([`ForecastKind`]) share the same data path: the last
//! `window` values of a univariate series go in (normalized by the training
//! mean/std stored in the model) and the next `horizon` values come out.
//!
//! - [`ForecastKind::Mlp`] (the original, [`ForecastModel::train`]): a plain
//!   feed-forward [`Mlp`] over the whole window at once, tanh hidden layers,
//!   linear output layer. No recurrence, no attention.
//! - [`ForecastKind::Gru`] ([`ForecastModel::train_gru`] /
//!   [`ForecastModel::train_with_kind`]): a real single-layer gated recurrent
//!   unit consumed one scalar step at a time over the window, hidden state
//!   starting at zero for every window, then a linear head from the final
//!   hidden state to the `horizon` outputs. Per step `t` (input `x`, previous
//!   hidden `h`):
//!   `z = sigmoid(x*Wz + h*Uz + bz)` (update/keep gate),
//!   `r = sigmoid(x*Wr + h*Ur + br)` (reset gate),
//!   `n = tanh(x*Wn + (r*h)*Un + bn)` (candidate),
//!   `h' = z*h + (1-z)*n`.
//!   Training unrolls the window on the crate's tape autodiff
//!   ([`crate::tape`]), so gradients flow back through every step (BPTT);
//!   the same unrolled forward is used for prediction. There is still no
//!   attention and no state carried between windows, so structure longer
//!   than the window cannot be represented by either kind.
//!
//! Training windows are sliding `(past window -> next horizon)` pairs. The
//! last 20% of windows (in time order, never shuffled) form the validation
//! set, and every report carries a naive last-value-repeat baseline measured
//! on that same validation set, so a model that fails to beat "tomorrow =
//! today" is visible instead of hidden. Adjacent windows overlap, so the
//! validation windows are not fully independent of the training windows;
//! the mean/std, however, are computed only from series values before the
//! first validation target, so no validation target leaks into normalization.
//!
//! Metrics (MAE/RMSE) are in the series' original units. `final_loss` is the
//! last epoch's training MSE in *normalized* units.
//!
//! Multivariate forecasting ([`ForecastModel::train_multi`] /
//! [`train_forecast_multi`]) generalizes the same two kinds to `N >= 1`
//! input columns: each window step carries all `N` columns (MLP input is
//! the flattened `window * N` values in time-major order; the GRU consumes
//! one `N`-wide vector per step), and the model predicts the next
//! `horizon` values of one chosen *target* column only. Every column is
//! normalized by its own training-split mean/std (same no-leakage cutoff
//! as univariate); outputs are denormalized with the target column's
//! stats, and the naive baseline repeats the target's last value. A
//! univariate model is exactly the `N = 1`, target 0 case, and GGUF files
//! written before multivariate support (no `mmte.forecast_columns`
//! metadata) load unchanged as one column.
//!
//! Prediction intervals ([`ForecastModel::predict_with_interval`] and
//! friends) are split-conformal style: at train time the per-horizon-step
//! absolute residuals on the held-out last-20% validation windows (never
//! trained on) give a half-width per step for the 80/90/95% levels
//! (rank `ceil((n+1) * level)`, capped at `n`). Honest limit: adjacent
//! windows overlap and time-series residuals are dependent, so the
//! exchangeability split-conformal coverage proof does **not** hold
//! exactly here — coverage is approximate, not guaranteed, and degrades
//! further if the series' behaviour drifts after training. Models saved
//! before intervals existed carry no calibration and interval prediction
//! on them is an error asking for a retrain, never a fabricated width.
//!
//! Future exogenous inputs ([`ForecastModel::train_multi_future_exog`]
//! for the MLP, [`ForecastModel::train_gru_multi_future_exog`] for the
//! GRU): the model additionally reads the *known future* values of the
//! non-target (exogenous) columns over the horizon — e.g. a planned
//! promotion or a weather forecast — aligned step-for-step with the
//! target horizon. The MLP takes them as extra flat inputs after the
//! past window. The GRU instead extends its sequence: the `window`
//! past steps (all columns) are followed by `horizon` future steps,
//! each future step carrying the known exogenous values (normalized
//! per column) in their column slots and `0.0` in the target slot —
//! `0.0` normalized is the target's training mean, a placeholder for
//! the unknown future target, so no target value leaks into the
//! input. The linear head then maps the final hidden state (after the
//! last future step) to the `horizon` outputs, as for a plain GRU.
//! Predicting such a model without those future values is an error,
//! never a silent fallback.

use crate::data::{DataLoader, Dataset};
use crate::error::{shape_err, Result};
use crate::formats::{csv_columns, csv_feature_rows};
use crate::nn::{Activation, Linear, Mlp, Param};
use crate::optim::{AdamW, Optimizer};
use crate::rng::Rng;
use crate::tape::{Tape, TensorId};
use crate::train::train_epoch_regression;

/// Longest series accepted by [`ForecastModel::train`] / [`parse_series_csv`].
pub const MAX_SERIES_LEN: usize = 100_000;
/// Largest input window (past values per sample).
pub const MAX_WINDOW: usize = 512;
/// Largest forecast horizon (future values per sample).
pub const MAX_HORIZON: usize = 128;
/// Largest hidden-layer width.
pub const MAX_HIDDEN: usize = 1024;
/// Most hidden layers.
pub const MAX_HIDDEN_LAYERS: usize = 8;
/// Most training epochs in one [`ForecastModel::train`] call.
pub const MAX_EPOCHS: usize = 10_000;
/// Cap on total window elements (`n_windows * (window + horizon)`), so a
/// long series with a wide window cannot demand unbounded memory
/// (16M f32 = 64 MiB of window data, before per-row overhead).
pub const MAX_WINDOW_ELEMENTS: usize = 16 * 1024 * 1024;
/// Floor for the normalization std: a constant (or near-constant) series
/// normalizes to ~0 instead of dividing by ~0.
pub const STD_FLOOR: f32 = 1e-6;
/// Minimum windows needed to train: at least 4 train + 1 validation.
pub const MIN_WINDOWS: usize = 5;
/// Most input columns in a multivariate forecast
/// ([`ForecastModel::train_multi`]).
pub const MAX_COLUMNS: usize = 64;
/// Longest column name stored with a multivariate model.
pub const MAX_COLUMN_NAME_LEN: usize = 128;
/// Largest GRU hidden-state width ([`ForecastKind::Gru`] is single-layer).
pub const MAX_GRU_HIDDEN: usize = 256;
/// Cap on `steps * gru_hidden^2`, where `steps` is the unrolled
/// sequence length: `window` for a plain GRU, `window + horizon` for a
/// future-exogenous GRU (its sequence continues over the horizon).
/// GRU training/prediction unrolls the sequence on the tape, copying
/// the three `[hidden, hidden]` recurrent matrices into the tape at
/// every step, so tape memory grows with this product; the cap keeps
/// one unrolled batch's weight copies in the tens-of-MiB range instead
/// of letting a long sequence with a wide hidden state demand
/// unbounded memory. E.g. 24 steps allow hidden up to 256, 512 steps
/// allow hidden up to 64.
pub const MAX_GRU_UNROLL: usize = 2_097_152;
/// Cap on one sample's total input elements: `window * columns`, plus
/// `horizon * (columns - 1)` for a future-exogenous model. The existing
/// window/horizon/column caps already bound this to 40,832; the explicit
/// cap keeps that bound if those caps ever grow.
pub const MAX_FORECAST_INPUT_DIM: usize = 65_536;
/// Prediction-interval levels (percent) calibrated at train time.
pub const INTERVAL_LEVELS: [u8; 3] = [80, 90, 95];

const BATCH_SIZE: usize = 32;
/// Cap on `batch * steps * gru_hidden` for one unrolled GRU batch
/// (`steps` = `window`, or `window + horizon` for a future-exogenous
/// GRU), so activation memory on the tape stays bounded at long
/// sequences / wide hidden states (the batch shrinks below
/// [`BATCH_SIZE`] instead of the tape growing). Ordinary sizes
/// (24 steps, hidden 32) keep batch 32.
const GRU_BATCH_ELEMENTS: usize = 262_144;

/// Which architecture a [`ForecastModel`] is. Stored in GGUF as
/// `mmte.forecast_kind` (`"mlp"` / `"gru"`); files written before the GRU
/// existed have no such key and load as [`ForecastKind::Mlp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ForecastKind {
    /// Window MLP: whole window in at once, tanh hidden layers.
    #[default]
    Mlp,
    /// Single-layer GRU over the window sequence (extended over the
    /// horizon for a future-exogenous model) + linear horizon head.
    Gru,
}

impl ForecastKind {
    /// Stable lowercase name (`"mlp"` / `"gru"`), as stored in GGUF
    /// `mmte.forecast_kind` metadata and accepted by [`Self::from_name`]
    /// (and intended for a CLI `--model mlp|gru` flag).
    pub fn name(self) -> &'static str {
        match self {
            ForecastKind::Mlp => "mlp",
            ForecastKind::Gru => "gru",
        }
    }

    /// Parse a kind name (`"mlp"` / `"gru"`, case-insensitive).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "mlp" => Some(ForecastKind::Mlp),
            "gru" => Some(ForecastKind::Gru),
            _ => None,
        }
    }
}

/// What [`ForecastModel::train`] measured. MAE/RMSE are in original units;
/// `final_loss` is normalized-space training MSE of the last epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForecastReport {
    /// Model MAE on the training windows.
    pub train_mae: f32,
    /// Model MAE on the validation windows (last 20%, time order).
    pub val_mae: f32,
    /// Model RMSE on the validation windows.
    pub val_rmse: f32,
    /// Naive last-value-repeat MAE on the same validation windows.
    pub naive_val_mae: f32,
    /// Naive last-value-repeat RMSE on the same validation windows.
    pub naive_val_rmse: f32,
    /// Last epoch's mean training MSE in normalized units.
    pub final_loss: f32,
}

/// One horizon step of an interval forecast: point prediction plus the
/// calibrated lower/upper bounds at the requested level, original units.
/// `lower <= point <= upper` always (half-widths are non-negative).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForecastInterval {
    /// Point forecast for this step.
    pub point: f32,
    /// Lower bound (`point - half_width`).
    pub lower: f32,
    /// Upper bound (`point + half_width`).
    pub upper: f32,
}

/// Split-conformal-style interval calibration measured at train time on
/// the held-out last-20% validation windows: one half-width per horizon
/// step for each of the 80/90/95% levels, in the target's original
/// units. See the module docs for why coverage is approximate (overlap
/// + time dependence break exchangeability), not guaranteed.
#[derive(Debug, Clone, PartialEq)]
pub struct IntervalCalibration {
    windows: usize,
    /// `[level_index][horizon_step]`, level order [`INTERVAL_LEVELS`].
    half_widths: [Vec<f32>; 3],
}

impl IntervalCalibration {
    /// Build from stored parts (GGUF import / tests). `q80`/`q90`/`q95`
    /// must share one non-zero length (the horizon), hold finite
    /// non-negative half-widths, and be ordered `q80 <= q90 <= q95` per
    /// step; `windows` (calibration window count) must be at least 1.
    pub fn new(windows: usize, q80: Vec<f32>, q90: Vec<f32>, q95: Vec<f32>) -> Result<Self> {
        if windows == 0 {
            return shape_err("forecast interval: calibration windows must be at least 1");
        }
        if q80.is_empty() || q90.len() != q80.len() || q95.len() != q80.len() {
            return shape_err(format!(
                "forecast interval: half-width arrays must share one non-zero length, got {}/{}/{}",
                q80.len(),
                q90.len(),
                q95.len()
            ));
        }
        for (step, ((&a, &b), &c)) in q80.iter().zip(&q90).zip(&q95).enumerate() {
            if ![a, b, c].iter().all(|v| v.is_finite() && *v >= 0.0) {
                return shape_err(format!(
                    "forecast interval: half-widths at step {step} must be finite and non-negative, got {a}/{b}/{c}"
                ));
            }
            if !(a <= b && b <= c) {
                return shape_err(format!(
                    "forecast interval: half-widths at step {step} must satisfy q80 <= q90 <= q95, got {a}/{b}/{c}"
                ));
            }
        }
        Ok(Self {
            windows,
            half_widths: [q80, q90, q95],
        })
    }

    /// Number of held-out validation windows the calibration residuals
    /// came from. Small counts make the quantiles coarse (with fewer
    /// than ~20 windows the 95% width is simply the largest residual).
    pub fn windows(&self) -> usize {
        self.windows
    }

    /// Horizon steps calibrated (one half-width per step).
    pub fn horizon(&self) -> usize {
        self.half_widths[0].len()
    }

    /// Per-step half-widths at `level` (80, 90, or 95). Any other level
    /// is an error — widths are only calibrated at those three levels.
    pub fn half_widths(&self, level: u8) -> Result<&[f32]> {
        Ok(&self.half_widths[interval_level_index(level)?])
    }

    /// Mean half-width over horizon steps at `level` (80/90/95).
    pub fn mean_half_width(&self, level: u8) -> Result<f32> {
        let widths = self.half_widths(level)?;
        Ok(widths.iter().sum::<f32>() / widths.len() as f32)
    }
}

/// Index into [`INTERVAL_LEVELS`] for `level`, or a clear error.
fn interval_level_index(level: u8) -> Result<usize> {
    INTERVAL_LEVELS
        .iter()
        .position(|&l| l == level)
        .ok_or_else(|| {
            crate::error::Error::ShapeMismatch(format!(
                "forecast interval: level must be 80, 90, or 95 (percent), got {level}"
            ))
        })
}

/// Split-conformal half-width from absolute residuals at `level`
/// (80/90/95): sort the residuals and take rank
/// `ceil((n + 1) * level / 100)`, capped at `n` (so a small calibration
/// set yields its largest residual rather than an infinite width).
/// Residuals must be finite and non-negative; empty is an error.
pub fn conformal_half_width(abs_residuals: &[f32], level: u8) -> Result<f32> {
    interval_level_index(level)?;
    if abs_residuals.is_empty() {
        return shape_err("forecast interval: no calibration residuals");
    }
    if let Some(&v) = abs_residuals.iter().find(|v| !v.is_finite() || **v < 0.0) {
        return shape_err(format!(
            "forecast interval: residuals must be finite and non-negative, got {v}"
        ));
    }
    let mut sorted = abs_residuals.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("finite checked above"));
    let n = sorted.len();
    let rank = (((n + 1) as f64 * level as f64 / 100.0).ceil() as usize).clamp(1, n);
    Ok(sorted[rank - 1])
}

/// Calibrate [`IntervalCalibration`] from held-out `predictions` vs
/// `targets` (one row per calibration window, one value per horizon
/// step, original units): per-step absolute residuals feed
/// [`conformal_half_width`] at 80/90/95.
pub fn calibrate_intervals(
    predictions: &[Vec<f32>],
    targets: &[Vec<f32>],
) -> Result<IntervalCalibration> {
    if predictions.is_empty() || predictions.len() != targets.len() {
        return shape_err(format!(
            "forecast interval: {} prediction rows for {} target rows (need equal, non-zero)",
            predictions.len(),
            targets.len()
        ));
    }
    let horizon = predictions[0].len();
    if horizon == 0
        || predictions.iter().any(|r| r.len() != horizon)
        || targets.iter().any(|r| r.len() != horizon)
    {
        return shape_err("forecast interval: rows must share one non-zero horizon length");
    }
    let mut widths: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for step in 0..horizon {
        let residuals: Vec<f32> = predictions
            .iter()
            .zip(targets)
            .map(|(p, t)| (p[step] - t[step]).abs())
            .collect();
        for (i, &level) in INTERVAL_LEVELS.iter().enumerate() {
            widths[i].push(conformal_half_width(&residuals, level)?);
        }
    }
    let [q80, q90, q95] = widths;
    IntervalCalibration::new(predictions.len(), q80, q90, q95)
}

/// Parameter specs of a GRU forecaster, in stored order: gate input
/// weights `[input_dim, hidden]` (`input_dim` = column count, 1 for
/// univariate), recurrent weights `[hidden, hidden]`, gate
/// biases `[hidden]` (z = update, r = reset, n = candidate), then the
/// linear head `[hidden, horizon]` + `[horizon]`.
fn gru_param_specs(
    hidden: usize,
    horizon: usize,
    input_dim: usize,
) -> Vec<(&'static str, Vec<usize>)> {
    vec![
        ("gru.w_z", vec![input_dim, hidden]),
        ("gru.u_z", vec![hidden, hidden]),
        ("gru.b_z", vec![hidden]),
        ("gru.w_r", vec![input_dim, hidden]),
        ("gru.u_r", vec![hidden, hidden]),
        ("gru.b_r", vec![hidden]),
        ("gru.w_n", vec![input_dim, hidden]),
        ("gru.u_n", vec![hidden, hidden]),
        ("gru.b_n", vec![hidden]),
        ("head.weight", vec![hidden, horizon]),
        ("head.bias", vec![horizon]),
    ]
}

// Indices into the GRU parameter list (see `gru_param_specs`).
const P_W_Z: usize = 0;
const P_U_Z: usize = 1;
const P_B_Z: usize = 2;
const P_W_R: usize = 3;
const P_U_R: usize = 4;
const P_B_R: usize = 5;
const P_W_N: usize = 6;
const P_U_N: usize = 7;
const P_B_N: usize = 8;
const P_HEAD_W: usize = 9;
const P_HEAD_B: usize = 10;

/// Single-layer GRU + linear horizon head. Parameters are plain
/// [`Param`]s so the optimizer and GGUF export treat them exactly like
/// MLP parameters.
#[derive(Debug, Clone)]
struct GruForecaster {
    hidden: usize,
    /// Values per step = input column count (1 = univariate).
    input_dim: usize,
    params: Vec<Param>,
}

impl GruForecaster {
    /// Seeded init: Xavier/Glorot std for the weight matrices, zero
    /// biases. Deterministic for a given `rng` state.
    fn new(hidden: usize, horizon: usize, input_dim: usize, rng: &mut Rng) -> Self {
        let mut params = Vec::with_capacity(11);
        for (name, shape) in gru_param_specs(hidden, horizon, input_dim) {
            let numel: usize = shape.iter().product();
            let data = if shape.len() == 2 {
                let std = (2.0 / (shape[0] + shape[1]) as f32).sqrt();
                (0..numel).map(|_| rng.normal_with(0.0, std)).collect()
            } else {
                vec![0.0; numel]
            };
            params.push(
                Param::new(name, shape, data)
                    .expect("gru param shape matches data by construction"),
            );
        }
        Self {
            hidden,
            input_dim,
            params,
        }
    }

    /// Rebuild from stored parameters (e.g. GGUF import). Parameters may
    /// arrive in any order but the set must match [`gru_param_specs`]
    /// exactly — no missing, extra, duplicated, mis-shaped, or non-finite
    /// tensors. They are reordered into spec order.
    fn from_params(
        hidden: usize,
        horizon: usize,
        input_dim: usize,
        params: Vec<Param>,
    ) -> Result<Self> {
        if hidden == 0 || hidden > MAX_GRU_HIDDEN {
            return shape_err(format!(
                "forecast gru: hidden width must be in 1..={MAX_GRU_HIDDEN}, got {hidden}"
            ));
        }
        if horizon == 0 || horizon > MAX_HORIZON {
            return shape_err(format!(
                "forecast gru: horizon must be in 1..={MAX_HORIZON}, got {horizon}"
            ));
        }
        if input_dim == 0 || input_dim > MAX_COLUMNS {
            return shape_err(format!(
                "forecast gru: input columns must be in 1..={MAX_COLUMNS}, got {input_dim}"
            ));
        }
        let specs = gru_param_specs(hidden, horizon, input_dim);
        if params.len() != specs.len() {
            return shape_err(format!(
                "forecast gru: {} parameter tensors, expected {} for hidden {hidden} / horizon {horizon}",
                params.len(),
                specs.len()
            ));
        }
        let mut ordered: Vec<Option<Param>> = (0..specs.len()).map(|_| None).collect();
        for param in params {
            let Some(idx) = specs.iter().position(|(name, _)| *name == param.name) else {
                return shape_err(format!(
                    "forecast gru: unexpected parameter tensor {:?}",
                    param.name
                ));
            };
            if ordered[idx].is_some() {
                return shape_err(format!(
                    "forecast gru: duplicate parameter tensor {:?}",
                    param.name
                ));
            }
            let expected_shape = &specs[idx].1;
            if &param.shape != expected_shape
                || param.data.len() != expected_shape.iter().product::<usize>()
            {
                return shape_err(format!(
                    "forecast gru: tensor {:?} has shape {:?} ({} values), expected {expected_shape:?}",
                    param.name,
                    param.shape,
                    param.data.len()
                ));
            }
            if param.data.iter().any(|v| !v.is_finite()) {
                return shape_err(format!(
                    "forecast gru: tensor {:?} contains non-finite values",
                    param.name
                ));
            }
            ordered[idx] = Some(param);
        }
        let params = ordered
            .into_iter()
            .map(|p| p.expect("every spec slot filled: count and names checked"))
            .collect();
        Ok(Self {
            hidden,
            input_dim,
            params,
        })
    }

    /// Copy parameter `idx` into the tape as a leaf and record the leaf id
    /// under that parameter (a recurrent parameter gets one leaf per step;
    /// gradients are summed over all of them after backward).
    fn leaf(
        &self,
        tape: &mut Tape,
        leaf_ids: &mut [Vec<TensorId>],
        idx: usize,
    ) -> Result<TensorId> {
        let param = &self.params[idx];
        let id = tape.leaf(param.data.clone(), param.shape.clone())?;
        leaf_ids[idx].push(id);
        Ok(id)
    }

    /// Unrolled forward over normalized input rows (`rows[i]` is one
    /// sequence flattened time-major: `steps * input_dim` values, oldest
    /// step first, columns in order within a step; `steps` is the
    /// window, or window + horizon for a future-exogenous model).
    /// Returns
    /// `(output_id, leaf_ids_by_param)` with output `[batch, horizon]`
    /// in normalized units.
    fn forward(
        &self,
        tape: &mut Tape,
        rows: &[Vec<f32>],
    ) -> Result<(TensorId, Vec<Vec<TensorId>>)> {
        if rows.is_empty() {
            return shape_err("forecast gru: no input rows");
        }
        let flat = rows[0].len();
        if flat == 0 || flat % self.input_dim != 0 || rows.iter().any(|row| row.len() != flat) {
            return shape_err(format!(
                "forecast gru: input rows must share a non-zero length that is a                  multiple of {} columns",
                self.input_dim
            ));
        }
        let window = flat / self.input_dim;
        let batch = rows.len();
        let hidden = self.hidden;
        let mut leaf_ids: Vec<Vec<TensorId>> = vec![Vec::new(); self.params.len()];
        let ones = tape.leaf(vec![1.0; batch * hidden], vec![batch, hidden])?;
        let mut h = tape.zeros(vec![batch, hidden])?;
        for t in 0..window {
            let x_data: Vec<f32> = rows
                .iter()
                .flat_map(|row| {
                    row[t * self.input_dim..(t + 1) * self.input_dim]
                        .iter()
                        .copied()
                })
                .collect();
            let x = tape.leaf(x_data, vec![batch, self.input_dim])?;
            // z = sigmoid(x*Wz + h*Uz + bz)
            let z = {
                let w = self.leaf(tape, &mut leaf_ids, P_W_Z)?;
                let xw = tape.matmul(x, w)?;
                let u = self.leaf(tape, &mut leaf_ids, P_U_Z)?;
                let hu = tape.matmul(h, u)?;
                let b = self.leaf(tape, &mut leaf_ids, P_B_Z)?;
                let pre = tape.add(xw, hu)?;
                let pre = tape.add(pre, b)?;
                tape.sigmoid(pre)?
            };
            // r = sigmoid(x*Wr + h*Ur + br)
            let r = {
                let w = self.leaf(tape, &mut leaf_ids, P_W_R)?;
                let xw = tape.matmul(x, w)?;
                let u = self.leaf(tape, &mut leaf_ids, P_U_R)?;
                let hu = tape.matmul(h, u)?;
                let b = self.leaf(tape, &mut leaf_ids, P_B_R)?;
                let pre = tape.add(xw, hu)?;
                let pre = tape.add(pre, b)?;
                tape.sigmoid(pre)?
            };
            // n = tanh(x*Wn + (r*h)*Un + bn)
            let n = {
                let w = self.leaf(tape, &mut leaf_ids, P_W_N)?;
                let xw = tape.matmul(x, w)?;
                let rh = tape.mul(r, h)?;
                let u = self.leaf(tape, &mut leaf_ids, P_U_N)?;
                let hu = tape.matmul(rh, u)?;
                let b = self.leaf(tape, &mut leaf_ids, P_B_N)?;
                let pre = tape.add(xw, hu)?;
                let pre = tape.add(pre, b)?;
                tape.tanh(pre)?
            };
            // h' = z*h + (1-z)*n
            let keep = tape.mul(z, h)?;
            let one_minus_z = tape.sub(ones, z)?;
            let take = tape.mul(one_minus_z, n)?;
            h = tape.add(keep, take)?;
        }
        let head_w = self.leaf(tape, &mut leaf_ids, P_HEAD_W)?;
        let head_b = self.leaf(tape, &mut leaf_ids, P_HEAD_B)?;
        let head = tape.matmul(h, head_w)?;
        let out = tape.add(head, head_b)?;
        Ok((out, leaf_ids))
    }

    /// Sum tape gradients over every leaf copy of each parameter into
    /// `param.grad` (zeroed first).
    fn collect_grads(&mut self, tape: &Tape, leaf_ids: &[Vec<TensorId>]) -> Result<()> {
        if leaf_ids.len() != self.params.len() {
            return shape_err(format!(
                "forecast gru: {} leaf groups for {} params",
                leaf_ids.len(),
                self.params.len()
            ));
        }
        for (param, ids) in self.params.iter_mut().zip(leaf_ids) {
            param.zero_grad();
            for &id in ids {
                let grad = tape.grad(id)?;
                if grad.len() != param.grad.len() {
                    return shape_err(format!(
                        "forecast gru: grad length {} != param {} length {}",
                        grad.len(),
                        param.name,
                        param.grad.len()
                    ));
                }
                for (dst, &src) in param.grad.iter_mut().zip(grad) {
                    *dst += src;
                }
            }
        }
        Ok(())
    }

    /// Batch size for one unrolled tape at this sequence length
    /// (`steps` = window, or window + horizon with future exogenous
    /// inputs) and hidden size.
    fn batch_size(&self, steps: usize) -> usize {
        let per_row = steps.saturating_mul(self.hidden).max(1);
        (GRU_BATCH_ELEMENTS / per_row).clamp(1, BATCH_SIZE)
    }
}

#[derive(Debug, Clone)]
enum ForecastInner {
    Mlp(Mlp),
    Gru(GruForecaster),
}

/// A trained forecaster (window MLP or GRU; see [`ForecastKind`] and the
/// module docs for what each is and is not).
#[derive(Debug, Clone)]
pub struct ForecastModel {
    inner: ForecastInner,
    window: usize,
    horizon: usize,
    /// Target column's normalization mean (== `means[target_idx]`).
    mean: f32,
    /// Target column's normalization std (== `stds[target_idx]`).
    std: f32,
    /// Input column count `N >= 1` (1 = univariate).
    n_columns: usize,
    /// Which input column is forecast.
    target_idx: usize,
    /// Column names in input order; empty for a plain univariate model
    /// (multivariate models carry one name per column).
    column_names: Vec<String>,
    /// Per-column normalization means, input order.
    means: Vec<f32>,
    /// Per-column normalization stds, input order.
    stds: Vec<f32>,
    /// True when the model also consumes known future exogenous values
    /// over the horizon (see [`ForecastModel::train_multi_future_exog`]
    /// / [`ForecastModel::train_gru_multi_future_exog`]).
    future_exog: bool,
    /// Interval calibration from training validation residuals; `None`
    /// for models built from parts / loaded from pre-interval GGUF.
    interval_calibration: Option<IntervalCalibration>,
}

fn validate_window_horizon(window: usize, horizon: usize) -> Result<()> {
    if window == 0 || window > MAX_WINDOW {
        return shape_err(format!(
            "forecast: window must be in 1..={MAX_WINDOW}, got {window}"
        ));
    }
    if horizon == 0 || horizon > MAX_HORIZON {
        return shape_err(format!(
            "forecast: horizon must be in 1..={MAX_HORIZON}, got {horizon}"
        ));
    }
    Ok(())
}

fn validate_series(series: &[f32]) -> Result<()> {
    if series.len() > MAX_SERIES_LEN {
        return shape_err(format!(
            "forecast: series has {} values (limit {MAX_SERIES_LEN})",
            series.len()
        ));
    }
    if let Some((i, v)) = series.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return shape_err(format!(
            "forecast: series value at index {i} is not finite ({v})"
        ));
    }
    Ok(())
}

/// Sliding `(input window, target horizon)` pairs over `series`, in time
/// order: sample `i` is `series[i..i+window]` -> `series[i+window..i+window+horizon]`.
///
/// Returns two empty vecs when the series is too short for even one pair or
/// `window`/`horizon` is 0. (Bounds/finiteness for training are enforced by
/// [`ForecastModel::train`]; this helper only slices.)
pub fn make_windows(
    series: &[f32],
    window: usize,
    horizon: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    if window == 0 || horizon == 0 || series.len() < window + horizon {
        return (Vec::new(), Vec::new());
    }
    let n = series.len() - window - horizon + 1;
    let mut inputs = Vec::with_capacity(n);
    let mut targets = Vec::with_capacity(n);
    for i in 0..n {
        inputs.push(series[i..i + window].to_vec());
        targets.push(series[i + window..i + window + horizon].to_vec());
    }
    (inputs, targets)
}

/// Number of validation windows in a set of `n_windows`: the last 20%
/// (at least 1 when `n_windows >= 2`, leaving at least 1 training window).
pub fn val_window_count(n_windows: usize) -> usize {
    if n_windows < 2 {
        return 0;
    }
    ((n_windows * 20) / 100).max(1).min(n_windows - 1)
}

/// Split window pairs into `(train_inputs, train_targets, val_inputs,
/// val_targets)` with the last 20% of windows (time order, no shuffling)
/// as validation. Mismatched input/target counts split at the shorter
/// length; fewer than 2 windows yields an empty validation set.
pub fn split_train_val(
    inputs: Vec<Vec<f32>>,
    targets: Vec<Vec<f32>>,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let n = inputs.len().min(targets.len());
    let val = val_window_count(n);
    let cut = n - val;
    let mut inputs = inputs;
    let mut targets = targets;
    inputs.truncate(n);
    targets.truncate(n);
    let val_inputs = inputs.split_off(cut);
    let val_targets = targets.split_off(cut);
    (inputs, targets, val_inputs, val_targets)
}

fn metric(
    predictions: &[Vec<f32>],
    targets: &[Vec<f32>],
    what: &str,
    f: impl Fn(f64, usize) -> f64,
) -> Result<f32> {
    if predictions.len() != targets.len() {
        return shape_err(format!(
            "forecast {what}: {} prediction rows but {} target rows",
            predictions.len(),
            targets.len()
        ));
    }
    if predictions.is_empty() {
        return shape_err(format!("forecast {what}: no rows"));
    }
    let mut acc = 0.0f64;
    let mut count = 0usize;
    for (row, (pred, target)) in predictions.iter().zip(targets).enumerate() {
        if pred.len() != target.len() || pred.is_empty() {
            return shape_err(format!(
                "forecast {what}: row {row} has {} predictions for {} targets",
                pred.len(),
                target.len()
            ));
        }
        for (&p, &t) in pred.iter().zip(target) {
            if !p.is_finite() || !t.is_finite() {
                return shape_err(format!("forecast {what}: non-finite value in row {row}"));
            }
            let d = p as f64 - t as f64;
            acc += if what == "mae" { d.abs() } else { d * d };
            count += 1;
        }
    }
    Ok(f(acc, count) as f32)
}

/// Mean absolute error over all rows/values.
pub fn mae(predictions: &[Vec<f32>], targets: &[Vec<f32>]) -> Result<f32> {
    metric(predictions, targets, "mae", |acc, n| acc / n as f64)
}

/// Root mean squared error over all rows/values.
pub fn rmse(predictions: &[Vec<f32>], targets: &[Vec<f32>]) -> Result<f32> {
    metric(predictions, targets, "rmse", |acc, n| {
        (acc / n as f64).sqrt()
    })
}

/// Naive baseline: repeat each input window's last value `horizon` times.
pub fn naive_last_value(inputs: &[Vec<f32>], horizon: usize) -> Vec<Vec<f32>> {
    inputs
        .iter()
        .map(|row| vec![row.last().copied().unwrap_or(0.0); horizon])
        .collect()
}

/// Naive baseline: repeat each input window's mean `horizon` times.
pub fn naive_mean(inputs: &[Vec<f32>], horizon: usize) -> Vec<Vec<f32>> {
    inputs
        .iter()
        .map(|row| {
            let mean = if row.is_empty() {
                0.0
            } else {
                row.iter().sum::<f32>() / row.len() as f32
            };
            vec![mean; horizon]
        })
        .collect()
}

/// Parse a univariate series from CSV text.
///
/// With `column = Some(name)`, that header column is read (via
/// [`crate::formats`], so quoting etc. behave as elsewhere in the engine).
/// With `None`: a single-column CSV with a header is read as-is, a
/// headerless single column of numbers is read directly, and a multi-column
/// CSV is an error asking for `column` (guessing would silently forecast
/// the wrong series). Values must be finite; length is capped at
/// [`MAX_SERIES_LEN`].
pub fn parse_series_csv(text: &str, column: Option<&str>) -> Result<Vec<f32>> {
    let series = match column {
        Some(name) => csv_feature_rows(text, &[name])?
            .into_iter()
            .map(|row| row[0])
            .collect::<Vec<f32>>(),
        None => {
            // Headerless single numeric column: every non-empty line is
            // one finite number.
            let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
            let headerless: Option<Vec<f32>> = lines
                .iter()
                .map(|l| l.trim().parse::<f32>().ok().filter(|v| v.is_finite()))
                .collect();
            match headerless {
                Some(values) if !values.is_empty() => values,
                _ => {
                    let columns = csv_columns(text)?;
                    match columns.len() {
                        1 => csv_feature_rows(text, &[columns[0].as_str()])?
                            .into_iter()
                            .map(|row| row[0])
                            .collect(),
                        _ => {
                            return shape_err(format!(
                                "forecast csv: {} columns {columns:?}; pass a column name",
                                columns.len()
                            ))
                        }
                    }
                }
            }
        }
    };
    if series.is_empty() {
        return shape_err("forecast csv: no values");
    }
    validate_series(&series)?;
    Ok(series)
}

/// Parse several named columns from CSV text as column-major series
/// (`result[c]` is column `columns[c]`, in file row order) — the input
/// shape of [`ForecastModel::train_multi`]. Column order follows
/// `columns`, not file order, so a CLI `--columns a,b,c --target a` maps
/// directly: target index = position of the target name in `columns`.
/// Values must be finite; each column is capped at [`MAX_SERIES_LEN`]
/// and the column count at [`MAX_COLUMNS`].
pub fn parse_series_csv_multi(text: &str, columns: &[&str]) -> Result<Vec<Vec<f32>>> {
    if columns.is_empty() || columns.len() > MAX_COLUMNS {
        return shape_err(format!(
            "forecast csv: column count must be in 1..={MAX_COLUMNS}, got {}",
            columns.len()
        ));
    }
    validate_column_names(&columns.iter().map(|c| c.to_string()).collect::<Vec<_>>())?;
    let rows = csv_feature_rows(text, columns)?;
    if rows.is_empty() {
        return shape_err("forecast csv: no values");
    }
    let mut out: Vec<Vec<f32>> = vec![Vec::with_capacity(rows.len()); columns.len()];
    for row in &rows {
        for (c, &v) in row.iter().enumerate() {
            out[c].push(v);
        }
    }
    for column in &out {
        validate_series(column)?;
    }
    Ok(out)
}

/// Parse known future exogenous values from CSV text: a header row
/// naming exactly `exog_names` (any order; missing, extra, or duplicate
/// names are errors) and exactly `horizon` data rows of finite values.
/// Returns rows in step order, `result[step][j]` = future value of
/// `exog_names[j]` at horizon step `step` — the shape
/// [`ForecastModel::predict_future_exog`] takes. This is the
/// `predict-forecast --future-data` file format.
pub fn parse_future_exog_csv(
    text: &str,
    exog_names: &[String],
    horizon: usize,
) -> Result<Vec<Vec<f32>>> {
    if exog_names.is_empty() {
        return shape_err("forecast future-exog csv: no exogenous column names");
    }
    let header = csv_columns(text)?;
    let header: Vec<String> = header.iter().map(|h| h.trim().to_string()).collect();
    for name in &header {
        if !exog_names.contains(name) {
            return shape_err(format!(
                "forecast future-exog csv: unexpected column {name:?}; expected exactly the exogenous columns {exog_names:?}"
            ));
        }
        if header.iter().filter(|h| *h == name).count() > 1 {
            return shape_err(format!(
                "forecast future-exog csv: duplicate column {name:?}"
            ));
        }
    }
    for name in exog_names {
        if !header.contains(name) {
            return shape_err(format!(
                "forecast future-exog csv: missing exogenous column {name:?} (header {header:?})"
            ));
        }
    }
    let refs: Vec<&str> = exog_names.iter().map(|n| n.as_str()).collect();
    let rows = csv_feature_rows(text, &refs)?;
    if rows.len() != horizon {
        return shape_err(format!(
            "forecast future-exog csv: {} data rows, expected exactly {horizon} (one per horizon step)",
            rows.len()
        ));
    }
    for (step, row) in rows.iter().enumerate() {
        if let Some((j, v)) = row.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return shape_err(format!(
                "forecast future-exog csv: value at step {step} column {:?} is not finite ({v})",
                exog_names[j]
            ));
        }
    }
    Ok(rows)
}

/// Validate multivariate column names: non-empty after trimming, at most
/// [`MAX_COLUMN_NAME_LEN`] chars, no duplicates (a duplicate would make
/// `--target name` ambiguous).
fn validate_column_names(names: &[String]) -> Result<()> {
    for (i, name) in names.iter().enumerate() {
        if name.trim().is_empty() {
            return shape_err(format!("forecast: column name {i} is empty"));
        }
        if name.chars().count() > MAX_COLUMN_NAME_LEN {
            return shape_err(format!(
                "forecast: column name {i} is longer than {MAX_COLUMN_NAME_LEN} chars"
            ));
        }
        if names[..i].contains(name) {
            return shape_err(format!("forecast: duplicate column name {name:?}"));
        }
    }
    Ok(())
}

/// Generated names (`col0`, `col1`, ...) for unnamed multivariate input,
/// so GGUF metadata always carries a name per column.
fn generated_column_names(n_columns: usize) -> Vec<String> {
    (0..n_columns).map(|i| format!("col{i}")).collect()
}

/// Shared training data preparation for both kinds: validation, sliding
/// windows, last-20% validation split, and normalization stats computed
/// only from series values before the first validation target (no
/// validation target leaks into mean/std). Identical for MLP and GRU, so
/// their reports are directly comparable.
struct Prepared {
    /// Flat time-major window rows (`window * n_columns` values each).
    train_x: Vec<Vec<f32>>,
    train_y: Vec<Vec<f32>>,
    val_x: Vec<Vec<f32>>,
    val_y: Vec<Vec<f32>>,
    /// Per-column normalization means/stds (train-split stats).
    means: Vec<f32>,
    stds: Vec<f32>,
    n_columns: usize,
    target_idx: usize,
    /// Input rows carry future exogenous values after the past window.
    future_exog: bool,
}

impl Prepared {
    fn mean(&self) -> f32 {
        self.means[self.target_idx]
    }
    fn std(&self) -> f32 {
        self.stds[self.target_idx]
    }
}

/// Column-major preparation shared by univariate (`columns.len() == 1`)
/// and multivariate training. All columns must share one length; the
/// target column supplies the horizon targets and naive baseline.
fn prepare_columns(
    columns: &[&[f32]],
    target_idx: usize,
    window: usize,
    horizon: usize,
    epochs: usize,
    lr: f32,
    future_exog: bool,
) -> Result<Prepared> {
    validate_window_horizon(window, horizon)?;
    if columns.is_empty() || columns.len() > MAX_COLUMNS {
        return shape_err(format!(
            "forecast: column count must be in 1..={MAX_COLUMNS}, got {}",
            columns.len()
        ));
    }
    if target_idx >= columns.len() {
        return shape_err(format!(
            "forecast: target column index {target_idx} out of range for {} columns",
            columns.len()
        ));
    }
    let series_len = columns[0].len();
    for (c, column) in columns.iter().enumerate() {
        if column.len() != series_len {
            return shape_err(format!(
                "forecast: column {c} has {} values, expected {series_len} (all columns must share one length)",
                column.len()
            ));
        }
        validate_series(column).map_err(|e| match e {
            crate::error::Error::ShapeMismatch(msg) => {
                crate::error::Error::ShapeMismatch(format!("column {c}: {msg}"))
            }
            other => other,
        })?;
    }
    let series = columns[target_idx];
    if epochs == 0 || epochs > MAX_EPOCHS {
        return shape_err(format!(
            "forecast: epochs must be in 1..={MAX_EPOCHS}, got {epochs}"
        ));
    }
    if !lr.is_finite() || lr <= 0.0 || lr > 1.0 {
        return shape_err(format!(
            "forecast: lr must be finite and in (0, 1], got {lr}"
        ));
    }
    let need = window + horizon + MIN_WINDOWS - 1;
    if series.len() < need {
        return shape_err(format!(
            "forecast: series of {} values is too short for window {window} + \
             horizon {horizon} (need at least {need} values for {MIN_WINDOWS} windows)",
            series.len()
        ));
    }
    let n_columns = columns.len();
    if future_exog && n_columns < 2 {
        return shape_err(
            "forecast future-exog: need at least 2 columns (one target plus at least one exogenous column)",
        );
    }
    let input_dim = forecast_input_dim(window, horizon, n_columns, future_exog);
    if input_dim > MAX_FORECAST_INPUT_DIM {
        return shape_err(format!(
            "forecast: input dimension {input_dim} (window {window} x {n_columns} columns{}) exceeds the {MAX_FORECAST_INPUT_DIM} cap",
            if future_exog {
                format!(" + horizon {horizon} x {} future exogenous", n_columns - 1)
            } else {
                String::new()
            }
        ));
    }
    let n_windows = series.len() - window - horizon + 1;
    let row_len = input_dim + horizon;
    if n_windows
        .checked_mul(row_len)
        .is_none_or(|n| n > MAX_WINDOW_ELEMENTS)
    {
        return shape_err(format!(
            "forecast: {n_windows} windows x {row_len} values exceeds the \
             {MAX_WINDOW_ELEMENTS}-element cap; shorten the series, window, or column count"
        ));
    }

    // Flat input rows: past window time-major (all columns), then — for
    // a future-exogenous model — the known future values of the
    // non-target columns aligned with the horizon (step-major, exogenous
    // columns in input order). Targets are the target column only.
    let exog_idx = exog_indices(n_columns, target_idx);
    let mut inputs = Vec::with_capacity(n_windows);
    let mut targets = Vec::with_capacity(n_windows);
    for i in 0..n_windows {
        let mut row = Vec::with_capacity(input_dim);
        for t in 0..window {
            for column in columns {
                row.push(column[i + t]);
            }
        }
        if future_exog {
            for step in 0..horizon {
                for &c in &exog_idx {
                    row.push(columns[c][i + window + step]);
                }
            }
        }
        inputs.push(row);
        targets.push(series[i + window..i + window + horizon].to_vec());
    }
    let (train_x, train_y, val_x, val_y) = split_train_val(inputs, targets);

    // Per-column mean/std from values before the first validation target
    // (train inputs end at train_x.len() + window), in f64. No validation
    // target of any column leaks into normalization.
    let stats_end = train_x.len() + window;
    let mut means = Vec::with_capacity(n_columns);
    let mut stds = Vec::with_capacity(n_columns);
    for (c, column) in columns.iter().enumerate() {
        let stats = &column[..stats_end];
        let mean = stats.iter().map(|&v| v as f64).sum::<f64>() / stats.len() as f64;
        let var = stats
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / stats.len() as f64;
        let mean = mean as f32;
        let std = (var.sqrt() as f32).max(STD_FLOOR);
        if !mean.is_finite() || !std.is_finite() {
            return shape_err(format!(
                "forecast: column {c} magnitude too large to normalize"
            ));
        }
        means.push(mean);
        stds.push(std);
    }
    Ok(Prepared {
        train_x,
        train_y,
        val_x,
        val_y,
        means,
        stds,
        n_columns,
        target_idx,
        future_exog,
    })
}

/// Non-target column indices in input order.
fn exog_indices(n_columns: usize, target_idx: usize) -> Vec<usize> {
    (0..n_columns).filter(|&c| c != target_idx).collect()
}

/// One sample's input width: past `window * n_columns`, plus future
/// `horizon * (n_columns - 1)` exogenous values when `future_exog`.
fn forecast_input_dim(window: usize, horizon: usize, n_columns: usize, future_exog: bool) -> usize {
    let past = window * n_columns;
    if future_exog {
        past + horizon * n_columns.saturating_sub(1)
    } else {
        past
    }
}

/// Column index owning each position of a flat input row (past window
/// time-major, then future exogenous step-major). Drives per-column
/// normalization for both layouts.
fn input_column_indices(
    window: usize,
    horizon: usize,
    n_columns: usize,
    target_idx: usize,
    future_exog: bool,
) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..window).flat_map(|_| 0..n_columns).collect();
    if future_exog {
        let exog = exog_indices(n_columns, target_idx);
        for _ in 0..horizon {
            idx.extend_from_slice(&exog);
        }
    }
    idx
}

fn normalize_rows(rows: &[Vec<f32>], mean: f32, std: f32) -> Vec<Vec<f32>> {
    rows.iter()
        .map(|row| row.iter().map(|&v| (v - mean) / std).collect())
        .collect()
}

/// Normalize flat input rows per column: `col_idx[j]` is the column
/// owning position `j` (see `input_column_indices` — past window
/// time-major, then future exogenous step-major), `means`/`stds` are
/// in column order.
fn normalize_rows_multi(
    rows: &[Vec<f32>],
    means: &[f32],
    stds: &[f32],
    col_idx: &[usize],
) -> Vec<Vec<f32>> {
    rows.iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(j, &v)| {
                    let c = col_idx[j];
                    (v - means[c]) / stds[c]
                })
                .collect()
        })
        .collect()
}

/// Transform normalized flat rows (the `prepare_columns` /
/// `predict_rows` layout: past `window * n_columns`, plus future
/// `horizon * (n_columns - 1)` exogenous values when `future_exog`)
/// into GRU sequence rows of `(window + horizon) * n_columns` values:
/// the past steps unchanged, then one future step per horizon step
/// holding the known exogenous values in their column slots and `0.0`
/// in the target slot. `0.0` normalized is the target column's
/// training mean — a placeholder for the unknown future target, never
/// the true value, so nothing leaks. Without `future_exog` the rows
/// already are the GRU sequence and pass through unchanged.
fn gru_sequence_rows(
    normalized: Vec<Vec<f32>>,
    window: usize,
    horizon: usize,
    n_columns: usize,
    target_idx: usize,
    future_exog: bool,
) -> Vec<Vec<f32>> {
    if !future_exog {
        return normalized;
    }
    let exog = exog_indices(n_columns, target_idx);
    let past = window * n_columns;
    normalized
        .into_iter()
        .map(|row| {
            let mut seq = Vec::with_capacity((window + horizon) * n_columns);
            seq.extend_from_slice(&row[..past]);
            for step in 0..horizon {
                let mut future_step = vec![0.0; n_columns];
                for (j, &c) in exog.iter().enumerate() {
                    future_step[c] = row[past + step * exog.len() + j];
                }
                seq.extend_from_slice(&future_step);
            }
            seq
        })
        .collect()
}

fn validate_mean_std(mean: f32, std: f32) -> Result<()> {
    if !mean.is_finite() {
        return shape_err(format!("forecast: mean must be finite, got {mean}"));
    }
    if !std.is_finite() || std < STD_FLOOR {
        return shape_err(format!(
            "forecast: std must be finite and >= {STD_FLOOR}, got {std}"
        ));
    }
    Ok(())
}

/// Validate stored multivariate metadata (GGUF import / `from_parts*`):
/// column count, target index, per-column stats, and names (empty =
/// unnamed, otherwise exactly one valid name per column).
fn validate_columns_meta(
    means: &[f32],
    stds: &[f32],
    target_idx: usize,
    column_names: &[String],
) -> Result<()> {
    if means.is_empty() || means.len() > MAX_COLUMNS || stds.len() != means.len() {
        return shape_err(format!(
            "forecast: need 1..={MAX_COLUMNS} column means with matching stds, got {} means / {} stds",
            means.len(),
            stds.len()
        ));
    }
    if target_idx >= means.len() {
        return shape_err(format!(
            "forecast: target column index {target_idx} out of range for {} columns",
            means.len()
        ));
    }
    for (&mean, &std) in means.iter().zip(stds) {
        validate_mean_std(mean, std)?;
    }
    if !column_names.is_empty() {
        if column_names.len() != means.len() {
            return shape_err(format!(
                "forecast: {} column names for {} columns",
                column_names.len(),
                means.len()
            ));
        }
        validate_column_names(column_names)?;
    }
    Ok(())
}

/// GRU shape caps: hidden width range plus the unroll-memory cap
/// ([`MAX_GRU_UNROLL`]) over `steps` unrolled steps (`window`, or
/// `window + horizon` for a future-exogenous GRU). Checked arithmetic
/// throughout — a hostile steps/hidden pair is an error, never an
/// overflow or huge allocation.
fn validate_gru_shape(steps: usize, hidden: usize) -> Result<()> {
    if hidden == 0 || hidden > MAX_GRU_HIDDEN {
        return shape_err(format!(
            "forecast gru: hidden width must be in 1..={MAX_GRU_HIDDEN}, got {hidden}"
        ));
    }
    let unroll = hidden
        .checked_mul(hidden)
        .and_then(|sq| sq.checked_mul(steps));
    match unroll {
        Some(n) if n <= MAX_GRU_UNROLL => Ok(()),
        _ => shape_err(format!(
            "forecast gru: {steps} steps x hidden {hidden}^2 exceeds the \
             {MAX_GRU_UNROLL} unroll cap; shorten the window/horizon or narrow the hidden state"
        )),
    }
}

impl ForecastModel {
    /// Train a window MLP on `series`.
    ///
    /// `hidden` lists hidden-layer widths (empty = a direct linear
    /// window->horizon model). Training is AdamW on normalized MSE with
    /// seeded init + seeded batch shuffling, so the same arguments and
    /// `seed` reproduce the same model and report exactly.
    ///
    /// Errors: non-finite or over-long series, `window` outside
    /// `1..=512`, `horizon` outside `1..=128`, a series too short for
    /// [`MIN_WINDOWS`] windows, bad `hidden`/`epochs`/`lr`, or a
    /// non-finite training loss.
    pub fn train(
        series: &[f32],
        window: usize,
        horizon: usize,
        hidden: &[usize],
        epochs: usize,
        lr: f32,
        seed: u64,
    ) -> Result<(Self, ForecastReport)> {
        Self::train_mlp_columns(
            &[series],
            0,
            window,
            horizon,
            hidden,
            epochs,
            lr,
            seed,
            Vec::new(),
            false,
        )
    }

    /// Train a multivariate window MLP: `columns[c]` is input column `c`
    /// (all columns share one length), the model reads the last `window`
    /// steps of every column (`window * columns.len()` inputs, time-major)
    /// and predicts the next `horizon` values of `columns[target_idx]`
    /// only. Per-column normalization, last-20% validation split, naive
    /// last-target-value baseline, and seeded determinism are as in
    /// [`ForecastModel::train`]. Column names default to `col0`, `col1`,
    /// ...; rename with [`ForecastModel::set_column_names`] (or train via
    /// [`train_forecast_multi`] with names in the config) before saving
    /// so GGUF metadata carries real names.
    ///
    /// Errors: as [`ForecastModel::train`], plus 0 or more than
    /// [`MAX_COLUMNS`] columns, `target_idx` out of range, or columns of
    /// differing lengths.
    #[allow(clippy::too_many_arguments)] // mirrors `train` plus columns/target
    pub fn train_multi(
        columns: &[Vec<f32>],
        target_idx: usize,
        window: usize,
        horizon: usize,
        hidden: &[usize],
        epochs: usize,
        lr: f32,
        seed: u64,
    ) -> Result<(Self, ForecastReport)> {
        let refs: Vec<&[f32]> = columns.iter().map(|c| c.as_slice()).collect();
        Self::train_mlp_columns(
            &refs,
            target_idx,
            window,
            horizon,
            hidden,
            epochs,
            lr,
            seed,
            generated_column_names(columns.len()),
            false,
        )
    }

    /// Train a multivariate window MLP with **future exogenous** inputs:
    /// besides the last `window` steps of every column, the model reads
    /// the known future values of the non-target columns over the
    /// horizon (`horizon * (columns - 1)` extra inputs, step-major,
    /// exogenous columns in input order), aligned step-for-step with
    /// the target values it predicts. Use when future exogenous values
    /// are genuinely known at predict time (planned prices/promotions,
    /// calendar features, weather forecasts); feeding guessed values
    /// later makes the forecast only as good as the guess. Prediction
    /// requires those values ([`ForecastModel::predict_future_exog`]);
    /// the plain predict paths error on such a model. Interval
    /// calibration uses the true future exogenous values on the
    /// validation windows. For the GRU equivalent see
    /// [`ForecastModel::train_gru_multi_future_exog`].
    ///
    /// Errors: as [`ForecastModel::train_multi`], plus fewer than 2
    /// columns (no exogenous column) or an input dimension over
    /// [`MAX_FORECAST_INPUT_DIM`].
    #[allow(clippy::too_many_arguments)] // mirrors `train_multi`
    pub fn train_multi_future_exog(
        columns: &[Vec<f32>],
        target_idx: usize,
        window: usize,
        horizon: usize,
        hidden: &[usize],
        epochs: usize,
        lr: f32,
        seed: u64,
    ) -> Result<(Self, ForecastReport)> {
        let refs: Vec<&[f32]> = columns.iter().map(|c| c.as_slice()).collect();
        Self::train_mlp_columns(
            &refs,
            target_idx,
            window,
            horizon,
            hidden,
            epochs,
            lr,
            seed,
            generated_column_names(columns.len()),
            true,
        )
    }

    /// [`ForecastModel::train_multi_with_kind`] with future exogenous
    /// inputs. Both kinds support them: the MLP reads the future
    /// values as extra flat inputs, the GRU extends its sequence over
    /// the horizon (see [`ForecastModel::train_gru_multi_future_exog`]).
    /// `hidden` follows the same convention (MLP layer widths, or
    /// exactly one GRU hidden-state width).
    #[allow(clippy::too_many_arguments)] // mirrors `train_multi_with_kind`
    pub fn train_multi_with_kind_future_exog(
        kind: ForecastKind,
        columns: &[Vec<f32>],
        target_idx: usize,
        window: usize,
        horizon: usize,
        hidden: &[usize],
        epochs: usize,
        lr: f32,
        seed: u64,
    ) -> Result<(Self, ForecastReport)> {
        match kind {
            ForecastKind::Mlp => Self::train_multi_future_exog(
                columns, target_idx, window, horizon, hidden, epochs, lr, seed,
            ),
            ForecastKind::Gru => {
                let [width] = hidden else {
                    return shape_err(format!(
                        "forecast gru: hidden must hold exactly one width \
                         (single-layer GRU), got {hidden:?}"
                    ));
                };
                Self::train_gru_multi_future_exog(
                    columns, target_idx, window, horizon, *width, epochs, lr, seed,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn train_mlp_columns(
        columns: &[&[f32]],
        target_idx: usize,
        window: usize,
        horizon: usize,
        hidden: &[usize],
        epochs: usize,
        lr: f32,
        seed: u64,
        column_names: Vec<String>,
        future_exog: bool,
    ) -> Result<(Self, ForecastReport)> {
        validate_window_horizon(window, horizon)?;
        if hidden.len() > MAX_HIDDEN_LAYERS {
            return shape_err(format!(
                "forecast: {} hidden layers (limit {MAX_HIDDEN_LAYERS})",
                hidden.len()
            ));
        }
        if let Some(&h) = hidden.iter().find(|&&h| h == 0 || h > MAX_HIDDEN) {
            return shape_err(format!(
                "forecast: hidden width must be in 1..={MAX_HIDDEN}, got {h}"
            ));
        }
        let prepared = prepare_columns(
            columns,
            target_idx,
            window,
            horizon,
            epochs,
            lr,
            future_exog,
        )?;

        let mut sizes = vec![forecast_input_dim(
            window,
            horizon,
            prepared.n_columns,
            future_exog,
        )];
        sizes.extend_from_slice(hidden);
        sizes.push(horizon);
        let mut mlp = Mlp::new(&sizes, Activation::Tanh, &mut Rng::new(seed))?;

        let col_idx =
            input_column_indices(window, horizon, prepared.n_columns, target_idx, future_exog);
        let dataset = Dataset::regression(
            normalize_rows_multi(&prepared.train_x, &prepared.means, &prepared.stds, &col_idx),
            normalize_rows(&prepared.train_y, prepared.mean(), prepared.std()),
        )?;
        let batch = BATCH_SIZE.min(dataset.len());
        let mut loader = DataLoader::new(dataset, batch, true, seed ^ 0x9e37_79b9_7f4a_7c15)?;
        let mut optimizer = AdamW::new(lr);
        let mut final_loss = f64::NAN;
        for _ in 0..epochs {
            final_loss = train_epoch_regression(&mut mlp, &mut loader, &mut optimizer)?;
            if !final_loss.is_finite() {
                return shape_err(
                    "forecast: training loss became non-finite; lower the learning rate",
                );
            }
        }

        let model = Self::assemble(
            ForecastInner::Mlp(mlp),
            window,
            horizon,
            &prepared,
            column_names,
        );
        model.finish(&prepared, final_loss)
    }

    /// Train either kind; the dispatch a CLI `--model mlp|gru` flag wants.
    ///
    /// `hidden` means the same as in [`ForecastModel::train`] for
    /// [`ForecastKind::Mlp`] (hidden-layer widths, empty = linear). For
    /// [`ForecastKind::Gru`] the model is single-layer, so `hidden` must
    /// hold exactly one width (the GRU hidden-state size); anything else
    /// is an error rather than silently dropping widths. All other
    /// arguments, validation, normalization, splitting, and the report
    /// are identical between kinds.
    #[allow(clippy::too_many_arguments)] // mirrors `train`'s signature plus `kind`
    pub fn train_with_kind(
        kind: ForecastKind,
        series: &[f32],
        window: usize,
        horizon: usize,
        hidden: &[usize],
        epochs: usize,
        lr: f32,
        seed: u64,
    ) -> Result<(Self, ForecastReport)> {
        match kind {
            ForecastKind::Mlp => Self::train(series, window, horizon, hidden, epochs, lr, seed),
            ForecastKind::Gru => {
                let [width] = hidden else {
                    return shape_err(format!(
                        "forecast gru: hidden must hold exactly one width \
                         (single-layer GRU), got {hidden:?}"
                    ));
                };
                Self::train_gru(series, window, horizon, *width, epochs, lr, seed)
            }
        }
    }

    /// Multivariate [`ForecastModel::train_with_kind`]: dispatch on
    /// `kind` for column-major `columns` forecasting `columns[target_idx]`.
    /// `hidden` follows the same convention (MLP layer widths, or exactly
    /// one GRU hidden-state width).
    #[allow(clippy::too_many_arguments)] // mirrors `train_with_kind` plus columns/target
    pub fn train_multi_with_kind(
        kind: ForecastKind,
        columns: &[Vec<f32>],
        target_idx: usize,
        window: usize,
        horizon: usize,
        hidden: &[usize],
        epochs: usize,
        lr: f32,
        seed: u64,
    ) -> Result<(Self, ForecastReport)> {
        match kind {
            ForecastKind::Mlp => Self::train_multi(
                columns, target_idx, window, horizon, hidden, epochs, lr, seed,
            ),
            ForecastKind::Gru => {
                let [width] = hidden else {
                    return shape_err(format!(
                        "forecast gru: hidden must hold exactly one width \
                         (single-layer GRU), got {hidden:?}"
                    ));
                };
                Self::train_gru_multi(
                    columns, target_idx, window, horizon, *width, epochs, lr, seed,
                )
            }
        }
    }

    /// Train a single-layer GRU forecaster on `series`.
    ///
    /// Each training window is consumed one normalized scalar at a time
    /// (hidden state starts at zero per window); a linear head maps the
    /// final hidden state to the `horizon` outputs. Training is AdamW on
    /// normalized MSE, unrolling the window on the tape autodiff so
    /// gradients flow through every step (BPTT), with seeded init +
    /// seeded batch shuffling — same arguments and `seed` reproduce the
    /// same model and report exactly. Batch size is 32, shrinking at
    /// long windows / wide hidden states to bound tape memory.
    ///
    /// Errors: as [`ForecastModel::train`], plus `hidden` outside
    /// `1..=`[`MAX_GRU_HIDDEN`] or `steps * hidden^2` over
    /// [`MAX_GRU_UNROLL`] (`steps` = `window` here).
    pub fn train_gru(
        series: &[f32],
        window: usize,
        horizon: usize,
        hidden: usize,
        epochs: usize,
        lr: f32,
        seed: u64,
    ) -> Result<(Self, ForecastReport)> {
        Self::train_gru_columns(
            &[series],
            0,
            window,
            horizon,
            hidden,
            epochs,
            lr,
            seed,
            Vec::new(),
            false,
        )
    }

    /// Train a multivariate GRU: each step consumes one vector of all
    /// `columns.len()` values (per-column normalized), the head predicts
    /// the next `horizon` values of `columns[target_idx]` only.
    /// Otherwise as [`ForecastModel::train_gru`] /
    /// [`ForecastModel::train_multi`].
    #[allow(clippy::too_many_arguments)] // mirrors `train_gru` plus columns/target
    pub fn train_gru_multi(
        columns: &[Vec<f32>],
        target_idx: usize,
        window: usize,
        horizon: usize,
        hidden: usize,
        epochs: usize,
        lr: f32,
        seed: u64,
    ) -> Result<(Self, ForecastReport)> {
        let refs: Vec<&[f32]> = columns.iter().map(|c| c.as_slice()).collect();
        Self::train_gru_columns(
            &refs,
            target_idx,
            window,
            horizon,
            hidden,
            epochs,
            lr,
            seed,
            generated_column_names(columns.len()),
            false,
        )
    }

    /// Train a multivariate GRU with **future exogenous** inputs: the
    /// GRU sequence is the last `window` steps of every column
    /// followed by `horizon` future steps. Each future step carries
    /// the known future values of the non-target columns (normalized
    /// per column) in their column slots and `0.0` in the target slot
    /// — `0.0` normalized is the target's training mean, a placeholder
    /// for the unknown future target, so the true future target never
    /// enters the input (no leakage). The linear head maps the final
    /// hidden state, after the last future step, to the `horizon`
    /// target values, exactly as in [`ForecastModel::train_gru`].
    /// Use when future exogenous values are genuinely known at predict
    /// time (planned prices/promotions, calendar features, weather
    /// forecasts); prediction requires them
    /// ([`ForecastModel::predict_future_exog`]) and the plain predict
    /// paths error on such a model. Interval calibration uses the true
    /// future exogenous values on the validation windows. Otherwise as
    /// [`ForecastModel::train_gru_multi`] /
    /// [`ForecastModel::train_multi_future_exog`]; the unroll cap
    /// ([`MAX_GRU_UNROLL`]) and the training batch size account for
    /// all `window + horizon` steps.
    ///
    /// Errors: as [`ForecastModel::train_gru_multi`], plus fewer than
    /// 2 columns (no exogenous column).
    #[allow(clippy::too_many_arguments)] // mirrors `train_gru_multi`
    pub fn train_gru_multi_future_exog(
        columns: &[Vec<f32>],
        target_idx: usize,
        window: usize,
        horizon: usize,
        hidden: usize,
        epochs: usize,
        lr: f32,
        seed: u64,
    ) -> Result<(Self, ForecastReport)> {
        let refs: Vec<&[f32]> = columns.iter().map(|c| c.as_slice()).collect();
        Self::train_gru_columns(
            &refs,
            target_idx,
            window,
            horizon,
            hidden,
            epochs,
            lr,
            seed,
            generated_column_names(columns.len()),
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn train_gru_columns(
        columns: &[&[f32]],
        target_idx: usize,
        window: usize,
        horizon: usize,
        hidden: usize,
        epochs: usize,
        lr: f32,
        seed: u64,
        column_names: Vec<String>,
        future_exog: bool,
    ) -> Result<(Self, ForecastReport)> {
        validate_window_horizon(window, horizon)?;
        // A future-exogenous GRU unrolls over the horizon too, so the
        // unroll cap and batch size see all window + horizon steps.
        let steps = if future_exog {
            window + horizon
        } else {
            window
        };
        validate_gru_shape(steps, hidden)?;
        let prepared = prepare_columns(
            columns,
            target_idx,
            window,
            horizon,
            epochs,
            lr,
            future_exog,
        )?;
        let col_idx =
            input_column_indices(window, horizon, prepared.n_columns, target_idx, future_exog);
        let train_x = gru_sequence_rows(
            normalize_rows_multi(&prepared.train_x, &prepared.means, &prepared.stds, &col_idx),
            window,
            horizon,
            prepared.n_columns,
            target_idx,
            future_exog,
        );
        let train_y = normalize_rows(&prepared.train_y, prepared.mean(), prepared.std());

        let mut gru = GruForecaster::new(hidden, horizon, prepared.n_columns, &mut Rng::new(seed));
        let mut optimizer = AdamW::new(lr);
        let mut shuffle_rng = Rng::new(seed ^ 0x9e37_79b9_7f4a_7c15);
        let mut order: Vec<usize> = (0..train_x.len()).collect();
        let batch_size = gru.batch_size(steps).min(train_x.len()).max(1);
        let mut final_loss = f64::NAN;
        for _ in 0..epochs {
            shuffle_rng.shuffle(&mut order);
            let mut weighted_loss = 0.0f64;
            for chunk in order.chunks(batch_size) {
                let rows: Vec<Vec<f32>> = chunk.iter().map(|&i| train_x[i].clone()).collect();
                let targets: Vec<f32> = chunk
                    .iter()
                    .flat_map(|&i| train_y[i].iter().copied())
                    .collect();
                let mut tape = Tape::new();
                let (out, leaf_ids) = gru.forward(&mut tape, &rows)?;
                let loss = tape.mse(out, &targets)?;
                let loss_value = tape.scalar(loss)?;
                if !loss_value.is_finite() {
                    return shape_err(
                        "forecast gru: training loss became non-finite; lower the learning rate",
                    );
                }
                tape.backward(loss)?;
                gru.collect_grads(&tape, &leaf_ids)?;
                if gru
                    .params
                    .iter()
                    .any(|p| p.grad.iter().any(|g| !g.is_finite()))
                {
                    return shape_err(
                        "forecast gru: training gradient became non-finite; lower the learning rate",
                    );
                }
                optimizer.step(&mut gru.params);
                weighted_loss += loss_value as f64 * chunk.len() as f64;
            }
            final_loss = weighted_loss / train_x.len() as f64;
            if !final_loss.is_finite() {
                return shape_err(
                    "forecast gru: training loss became non-finite; lower the learning rate",
                );
            }
        }

        let model = Self::assemble(
            ForecastInner::Gru(gru),
            window,
            horizon,
            &prepared,
            column_names,
        );
        model.finish(&prepared, final_loss)
    }

    fn assemble(
        inner: ForecastInner,
        window: usize,
        horizon: usize,
        prepared: &Prepared,
        column_names: Vec<String>,
    ) -> Self {
        Self {
            inner,
            window,
            horizon,
            mean: prepared.mean(),
            std: prepared.std(),
            n_columns: prepared.n_columns,
            target_idx: prepared.target_idx,
            column_names,
            means: prepared.means.clone(),
            stds: prepared.stds.clone(),
            future_exog: prepared.future_exog,
            interval_calibration: None,
        }
    }

    /// Shared report: train/val metrics plus the naive last-value
    /// baseline (target column's last window value, repeated) on the
    /// same validation windows, original units.
    fn finish(mut self, prepared: &Prepared, final_loss: f64) -> Result<(Self, ForecastReport)> {
        let train_pred = self.predict_rows(&prepared.train_x)?;
        let val_pred = self.predict_rows(&prepared.val_x)?;
        // Split-conformal-style calibration on the held-out validation
        // windows (never trained on; for a future-exogenous model the
        // validation rows carry the true future exogenous values).
        self.interval_calibration = Some(calibrate_intervals(&val_pred, &prepared.val_y)?);
        let last = (self.window - 1) * self.n_columns + self.target_idx;
        let naive: Vec<Vec<f32>> = prepared
            .val_x
            .iter()
            .map(|row| vec![row[last]; self.horizon])
            .collect();
        let report = ForecastReport {
            train_mae: mae(&train_pred, &prepared.train_y)?,
            val_mae: mae(&val_pred, &prepared.val_y)?,
            val_rmse: rmse(&val_pred, &prepared.val_y)?,
            naive_val_mae: mae(&naive, &prepared.val_y)?,
            naive_val_rmse: rmse(&naive, &prepared.val_y)?,
            final_loss: final_loss as f32,
        };
        Ok((self, report))
    }

    /// Rebuild an MLP model from stored parts (e.g. GGUF import).
    /// Validates that `mlp` maps `window -> horizon` and the
    /// normalization stats are sane.
    pub fn from_parts(
        window: usize,
        horizon: usize,
        mean: f32,
        std: f32,
        mlp: Mlp,
    ) -> Result<Self> {
        Self::from_parts_multi(window, horizon, &[mean], &[std], 0, Vec::new(), mlp)
    }

    /// Rebuild a multivariate MLP model from stored parts (GGUF import).
    /// `means`/`stds` are per input column (their length is the column
    /// count `N`), `target_idx` the forecast column, `column_names`
    /// either empty (unnamed) or one name per column. Validates that
    /// `mlp` maps `window * N -> horizon` and all metadata is sane.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts_multi(
        window: usize,
        horizon: usize,
        means: &[f32],
        stds: &[f32],
        target_idx: usize,
        column_names: Vec<String>,
        mlp: Mlp,
    ) -> Result<Self> {
        Self::from_parts_multi_future_exog(
            window,
            horizon,
            means,
            stds,
            target_idx,
            column_names,
            mlp,
            false,
        )
    }

    /// [`ForecastModel::from_parts_multi`] with the future-exogenous
    /// flag (GGUF import): when `future_exog` is true the MLP must map
    /// `window * N + horizon * (N - 1) -> horizon` and `N >= 2`.
    /// Interval calibration is attached separately with
    /// [`ForecastModel::set_interval_calibration`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts_multi_future_exog(
        window: usize,
        horizon: usize,
        means: &[f32],
        stds: &[f32],
        target_idx: usize,
        column_names: Vec<String>,
        mlp: Mlp,
        future_exog: bool,
    ) -> Result<Self> {
        validate_window_horizon(window, horizon)?;
        validate_columns_meta(means, stds, target_idx, &column_names)?;
        let n_columns = means.len();
        if future_exog && n_columns < 2 {
            return shape_err(
                "forecast future-exog: need at least 2 columns (one target plus at least one exogenous column)",
            );
        }
        let input_dim = forecast_input_dim(window, horizon, n_columns, future_exog);
        if input_dim > MAX_FORECAST_INPUT_DIM {
            return shape_err(format!(
                "forecast: input dimension {input_dim} exceeds the {MAX_FORECAST_INPUT_DIM} cap"
            ));
        }
        if mlp.input_dim() != input_dim || mlp.output_dim() != horizon {
            return shape_err(format!(
                "forecast: mlp maps {} -> {}, expected {} = {input_dim} -> horizon {horizon}",
                mlp.input_dim(),
                mlp.output_dim(),
                if future_exog {
                    format!(
                        "window {window} x {n_columns} columns + horizon {horizon} x {} future exogenous",
                        n_columns - 1
                    )
                } else {
                    format!("window {window} x {n_columns} columns")
                }
            ));
        }
        Ok(Self {
            inner: ForecastInner::Mlp(mlp),
            window,
            horizon,
            mean: means[target_idx],
            std: stds[target_idx],
            n_columns,
            target_idx,
            column_names,
            means: means.to_vec(),
            stds: stds.to_vec(),
            future_exog,
            interval_calibration: None,
        })
    }

    /// Attach interval calibration (GGUF import). The calibration
    /// horizon must match the model's horizon.
    pub fn set_interval_calibration(&mut self, calibration: IntervalCalibration) -> Result<()> {
        if calibration.horizon() != self.horizon {
            return shape_err(format!(
                "forecast interval: calibration covers {} steps, model horizon is {}",
                calibration.horizon(),
                self.horizon
            ));
        }
        self.interval_calibration = Some(calibration);
        Ok(())
    }

    /// Rebuild a GRU model from stored parts (e.g. GGUF import).
    ///
    /// `params` is the GRU parameter set for hidden width `hidden`:
    /// `gru.w_z`/`gru.u_z`/`gru.b_z`, `gru.w_r`/`gru.u_r`/`gru.b_r`,
    /// `gru.w_n`/`gru.u_n`/`gru.b_n`, `head.weight`, `head.bias` with
    /// shapes `[1, hidden]`, `[hidden, hidden]`, `[hidden]` per gate and
    /// `[hidden, horizon]`, `[horizon]` for the head (see
    /// [`ForecastModel::params`]). Parameters may be in any order; the
    /// set must match exactly — missing, extra, duplicated, mis-shaped,
    /// or non-finite tensors are errors, as are out-of-range
    /// `window`/`horizon`/`hidden`, a `steps * hidden^2` over
    /// [`MAX_GRU_UNROLL`] (`steps` = `window` here), and insane
    /// normalization stats.
    pub fn from_parts_gru(
        window: usize,
        horizon: usize,
        mean: f32,
        std: f32,
        hidden: usize,
        params: Vec<Param>,
    ) -> Result<Self> {
        Self::from_parts_gru_multi(
            window,
            horizon,
            &[mean],
            &[std],
            0,
            Vec::new(),
            hidden,
            params,
        )
    }

    /// Rebuild a multivariate GRU model from stored parts (GGUF import).
    /// As [`ForecastModel::from_parts_gru`], except gate input weights
    /// are `[N, hidden]` for `N = means.len()` input columns and
    /// `means`/`stds`/`target_idx`/`column_names` follow
    /// [`ForecastModel::from_parts_multi`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts_gru_multi(
        window: usize,
        horizon: usize,
        means: &[f32],
        stds: &[f32],
        target_idx: usize,
        column_names: Vec<String>,
        hidden: usize,
        params: Vec<Param>,
    ) -> Result<Self> {
        Self::from_parts_gru_multi_future_exog(
            window,
            horizon,
            means,
            stds,
            target_idx,
            column_names,
            hidden,
            params,
            false,
        )
    }

    /// [`ForecastModel::from_parts_gru_multi`] with the
    /// future-exogenous flag (GGUF import): when `future_exog` is true
    /// the model needs at least 2 columns (one target plus at least one
    /// exogenous column) and the unroll cap ([`MAX_GRU_UNROLL`])
    /// covers all `window + horizon` sequence steps. The parameter
    /// shapes are unchanged — a future-exogenous GRU differs only in
    /// how prediction extends the sequence over the horizon (known
    /// exogenous values, `0.0` normalized target placeholder; see
    /// [`ForecastModel::train_gru_multi_future_exog`]). Interval
    /// calibration is attached separately with
    /// [`ForecastModel::set_interval_calibration`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts_gru_multi_future_exog(
        window: usize,
        horizon: usize,
        means: &[f32],
        stds: &[f32],
        target_idx: usize,
        column_names: Vec<String>,
        hidden: usize,
        params: Vec<Param>,
        future_exog: bool,
    ) -> Result<Self> {
        validate_window_horizon(window, horizon)?;
        let steps = if future_exog {
            window + horizon
        } else {
            window
        };
        validate_gru_shape(steps, hidden)?;
        validate_columns_meta(means, stds, target_idx, &column_names)?;
        let n_columns = means.len();
        if future_exog && n_columns < 2 {
            return shape_err(
                "forecast future-exog: need at least 2 columns (one target plus at least one exogenous column)",
            );
        }
        let input_dim = forecast_input_dim(window, horizon, n_columns, future_exog);
        if input_dim > MAX_FORECAST_INPUT_DIM {
            return shape_err(format!(
                "forecast: input dimension {input_dim} exceeds the {MAX_FORECAST_INPUT_DIM} cap"
            ));
        }
        let gru = GruForecaster::from_params(hidden, horizon, n_columns, params)?;
        Ok(Self {
            inner: ForecastInner::Gru(gru),
            window,
            horizon,
            mean: means[target_idx],
            std: stds[target_idx],
            n_columns,
            target_idx,
            column_names,
            means: means.to_vec(),
            stds: stds.to_vec(),
            future_exog,
            interval_calibration: None,
        })
    }

    /// Forecast the next `horizon` values from the last `window` values of
    /// `recent` (extra older values are ignored). Output is denormalized
    /// to the series' original units.
    pub fn predict(&self, recent: &[f32]) -> Result<Vec<f32>> {
        self.reject_future_exog("predict")?;
        if self.n_columns != 1 {
            return shape_err(format!(
                "forecast predict: model takes {} input columns {:?} (target {:?}); \
                 use predict_multi with one row per step",
                self.n_columns,
                self.column_names,
                self.column_names.get(self.target_idx)
            ));
        }
        if recent.len() < self.window {
            return shape_err(format!(
                "forecast predict: need at least {} recent values, got {}",
                self.window,
                recent.len()
            ));
        }
        let tail = &recent[recent.len() - self.window..];
        if let Some((i, v)) = tail.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return shape_err(format!(
                "forecast predict: recent value at offset {i} is not finite ({v})"
            ));
        }
        Ok(self.predict_rows(&[tail.to_vec()])?.remove(0))
    }

    /// Forecast the target column's next `horizon` values from recent
    /// multivariate rows: `recent_rows[t]` is one time step holding all
    /// input columns in training order. At least `window` rows are
    /// required (extra older rows are ignored); every row must have
    /// exactly [`ForecastModel::n_columns`] finite values — a wrong
    /// width is an error naming the expected columns, never a silent
    /// truncation. Also works for a univariate model (rows of width 1).
    pub fn predict_multi(&self, recent_rows: &[Vec<f32>]) -> Result<Vec<f32>> {
        self.reject_future_exog("predict_multi")?;
        let flat = self.recent_flat(recent_rows)?;
        Ok(self.predict_rows(&[flat])?.remove(0))
    }

    /// Validate recent rows and flatten the last `window` of them
    /// time-major (shared by the plain and future-exogenous paths).
    fn recent_flat(&self, recent_rows: &[Vec<f32>]) -> Result<Vec<f32>> {
        if recent_rows.len() < self.window {
            return shape_err(format!(
                "forecast predict: need at least {} recent rows (the window), got {}",
                self.window,
                recent_rows.len()
            ));
        }
        let tail = &recent_rows[recent_rows.len() - self.window..];
        let mut flat = Vec::with_capacity(self.window * self.n_columns);
        for (t, row) in tail.iter().enumerate() {
            if row.len() != self.n_columns {
                return shape_err(format!(
                    "forecast predict: row {t} has {} values, expected {} columns {:?}",
                    row.len(),
                    self.n_columns,
                    self.column_names
                ));
            }
            if let Some((c, v)) = row.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return shape_err(format!(
                    "forecast predict: value at row {t} column {c} is not finite ({v})"
                ));
            }
            flat.extend_from_slice(row);
        }
        Ok(flat)
    }

    /// Error when a plain predict path is used on a future-exogenous
    /// model: those inputs are required, never silently ignored.
    fn reject_future_exog(&self, what: &str) -> Result<()> {
        if self.future_exog {
            return shape_err(format!(
                "forecast {what}: this model was trained with future exogenous inputs and needs the known future values of {:?} over the {}-step horizon; use predict_future_exog / predict_future_exog_with_interval (CLI: --future-data <future.csv>)",
                self.exog_column_names(),
                self.horizon
            ));
        }
        Ok(())
    }

    /// Forecast with known future exogenous values.
    ///
    /// `recent_rows` is as in [`ForecastModel::predict_multi`] (last
    /// `window` steps, all columns). `future_exog` holds exactly
    /// `horizon` rows, `future_exog[step][j]` = known future value of
    /// exogenous column `j` (non-target columns in input order, see
    /// [`ForecastModel::exog_column_names`]) at horizon step `step`,
    /// original units, all finite — any other shape is an error.
    /// Only valid on a model trained with
    /// [`ForecastModel::train_multi_future_exog`] (MLP) or
    /// [`ForecastModel::train_gru_multi_future_exog`] (GRU); on any
    /// other model this is an error (the values would have nowhere to
    /// go).
    pub fn predict_future_exog(
        &self,
        recent_rows: &[Vec<f32>],
        future_exog: &[Vec<f32>],
    ) -> Result<Vec<f32>> {
        let flat = self.future_flat(recent_rows, future_exog)?;
        Ok(self.predict_rows(&[flat])?.remove(0))
    }

    /// [`ForecastModel::predict_future_exog`] over column-major recent
    /// data (`recent_columns[c]` = column `c`, as in
    /// [`ForecastModel::predict_multi_columns`]).
    pub fn predict_future_exog_columns(
        &self,
        recent_columns: &[Vec<f32>],
        future_exog: &[Vec<f32>],
    ) -> Result<Vec<f32>> {
        let rows = self.columns_to_rows(recent_columns)?;
        self.predict_future_exog(&rows, future_exog)
    }

    fn future_flat(&self, recent_rows: &[Vec<f32>], future_exog: &[Vec<f32>]) -> Result<Vec<f32>> {
        if !self.future_exog {
            return shape_err(
                "forecast predict_future_exog: this model was not trained with future exogenous inputs; use predict / predict_multi (retrain with train_multi_future_exog / train_gru_multi_future_exog / --future-exog to use future values)",
            );
        }
        let n_exog = self.n_columns - 1;
        if future_exog.len() != self.horizon {
            return shape_err(format!(
                "forecast predict_future_exog: {} future rows, expected exactly {} (one per horizon step)",
                future_exog.len(),
                self.horizon
            ));
        }
        let mut flat = self.recent_flat(recent_rows)?;
        for (step, row) in future_exog.iter().enumerate() {
            if row.len() != n_exog {
                return shape_err(format!(
                    "forecast predict_future_exog: future row {step} has {} values, expected {n_exog} exogenous columns {:?}",
                    row.len(),
                    self.exog_column_names()
                ));
            }
            if let Some((j, v)) = row.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return shape_err(format!(
                    "forecast predict_future_exog: future value at step {step} column {:?} is not finite ({v})",
                    self.exog_column_names()[j]
                ));
            }
            flat.extend_from_slice(row);
        }
        Ok(flat)
    }

    /// Interval forecast from recent univariate values:
    /// [`ForecastModel::predict`] plus calibrated bounds at `level`
    /// (80, 90, or 95 percent; anything else is an error). One
    /// [`ForecastInterval`] per horizon step. A model without interval
    /// calibration (saved before intervals existed, or built from
    /// parts) is an error asking for a retrain. Coverage is
    /// approximate, not guaranteed — see the module docs.
    pub fn predict_with_interval(
        &self,
        recent: &[f32],
        level: u8,
    ) -> Result<Vec<ForecastInterval>> {
        let point = self.predict(recent)?;
        self.with_interval(point, level)
    }

    /// [`ForecastModel::predict_multi`] with calibrated interval bounds
    /// at `level` (80/90/95). Same errors as
    /// [`ForecastModel::predict_with_interval`]; a future-exogenous
    /// model needs [`ForecastModel::predict_future_exog_with_interval`].
    pub fn predict_multi_with_interval(
        &self,
        recent_rows: &[Vec<f32>],
        level: u8,
    ) -> Result<Vec<ForecastInterval>> {
        let point = self.predict_multi(recent_rows)?;
        self.with_interval(point, level)
    }

    /// [`ForecastModel::predict_multi_columns`] with interval bounds.
    pub fn predict_multi_columns_with_interval(
        &self,
        recent_columns: &[Vec<f32>],
        level: u8,
    ) -> Result<Vec<ForecastInterval>> {
        let point = self.predict_multi_columns(recent_columns)?;
        self.with_interval(point, level)
    }

    /// [`ForecastModel::predict_future_exog`] with calibrated interval
    /// bounds at `level` (80/90/95).
    pub fn predict_future_exog_with_interval(
        &self,
        recent_rows: &[Vec<f32>],
        future_exog: &[Vec<f32>],
        level: u8,
    ) -> Result<Vec<ForecastInterval>> {
        let point = self.predict_future_exog(recent_rows, future_exog)?;
        self.with_interval(point, level)
    }

    /// [`ForecastModel::predict_future_exog_columns`] with intervals.
    pub fn predict_future_exog_columns_with_interval(
        &self,
        recent_columns: &[Vec<f32>],
        future_exog: &[Vec<f32>],
        level: u8,
    ) -> Result<Vec<ForecastInterval>> {
        let point = self.predict_future_exog_columns(recent_columns, future_exog)?;
        self.with_interval(point, level)
    }

    fn with_interval(&self, point: Vec<f32>, level: u8) -> Result<Vec<ForecastInterval>> {
        interval_level_index(level)?;
        let widths = self.interval_half_widths(level)?;
        Ok(point
            .iter()
            .zip(widths)
            .map(|(&point, &w)| ForecastInterval {
                point,
                lower: point - w,
                upper: point + w,
            })
            .collect())
    }

    /// [`ForecastModel::predict_multi`] over a flat time-major buffer:
    /// `recent.len()` must be a multiple of the column count and cover
    /// at least `window` steps (extra older steps are ignored).
    pub fn predict_multi_flat(&self, recent: &[f32]) -> Result<Vec<f32>> {
        if recent.len() % self.n_columns != 0 {
            return shape_err(format!(
                "forecast predict: {} flat values is not a multiple of {} columns {:?}",
                recent.len(),
                self.n_columns,
                self.column_names
            ));
        }
        let rows: Vec<Vec<f32>> = recent
            .chunks(self.n_columns)
            .map(|chunk| chunk.to_vec())
            .collect();
        self.predict_multi(&rows)
    }

    /// [`ForecastModel::predict_multi`] over column-major recent data
    /// (`recent_columns[c]` is column `c`'s recent values, the training
    /// input shape). The column count must match the model exactly and
    /// all columns must share one length of at least `window`.
    pub fn predict_multi_columns(&self, recent_columns: &[Vec<f32>]) -> Result<Vec<f32>> {
        let rows = self.columns_to_rows(recent_columns)?;
        self.predict_multi(&rows)
    }

    fn columns_to_rows(&self, recent_columns: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        if recent_columns.len() != self.n_columns {
            return shape_err(format!(
                "forecast predict: got {} columns, expected {} columns {:?}",
                recent_columns.len(),
                self.n_columns,
                self.column_names
            ));
        }
        let len = recent_columns.first().map_or(0, |c| c.len());
        if recent_columns.iter().any(|c| c.len() != len) {
            return shape_err("forecast predict: recent columns must share one length");
        }
        Ok((0..len)
            .map(|t| recent_columns.iter().map(|c| c[t]).collect())
            .collect())
    }

    fn predict_rows(&self, rows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let flat_len = self.input_dim();
        if rows.iter().any(|row| row.len() != flat_len) {
            return shape_err(format!(
                "forecast predict: rows must hold exactly {flat_len} values \
                 (window {} x {} columns{})",
                self.window,
                self.n_columns,
                if self.future_exog {
                    format!(
                        " + horizon {} x {} future exogenous",
                        self.horizon,
                        self.n_columns - 1
                    )
                } else {
                    String::new()
                }
            ));
        }
        let col_idx = input_column_indices(
            self.window,
            self.horizon,
            self.n_columns,
            self.target_idx,
            self.future_exog,
        );
        let normalized = normalize_rows_multi(rows, &self.means, &self.stds, &col_idx);
        // Flat normalized outputs, `rows.len() * horizon` values.
        let out: Vec<f32> = match &self.inner {
            ForecastInner::Mlp(mlp) => {
                let flat: Vec<f32> = normalized.into_iter().flatten().collect();
                mlp.predict(&flat, rows.len())?
            }
            ForecastInner::Gru(gru) => {
                // A future-exogenous GRU's sequence continues over the
                // horizon: known exogenous values in their slots, 0.0
                // normalized (training mean) in the target slot.
                let steps = if self.future_exog {
                    self.window + self.horizon
                } else {
                    self.window
                };
                let sequence = gru_sequence_rows(
                    normalized,
                    self.window,
                    self.horizon,
                    self.n_columns,
                    self.target_idx,
                    self.future_exog,
                );
                // Chunked so one unrolled tape stays memory-bounded
                // however many rows are predicted at once.
                let mut out = Vec::with_capacity(rows.len() * self.horizon);
                for chunk in sequence.chunks(gru.batch_size(steps).max(1)) {
                    let mut tape = Tape::new();
                    let (out_id, _) = gru.forward(&mut tape, chunk)?;
                    out.extend_from_slice(tape.data(out_id)?);
                }
                out
            }
        };
        if out.len() != rows.len() * self.horizon {
            return shape_err(format!(
                "forecast predict: model produced {} values for {} rows x horizon {}",
                out.len(),
                rows.len(),
                self.horizon
            ));
        }
        let mut result = Vec::with_capacity(rows.len());
        for chunk in out.chunks(self.horizon) {
            let row: Vec<f32> = chunk.iter().map(|&v| v * self.std + self.mean).collect();
            if row.iter().any(|v| !v.is_finite()) {
                return shape_err("forecast predict: model produced a non-finite value");
            }
            result.push(row);
        }
        Ok(result)
    }

    pub fn window(&self) -> usize {
        self.window
    }

    pub fn horizon(&self) -> usize {
        self.horizon
    }

    /// Training mean used for normalization (store this with the weights).
    pub fn mean(&self) -> f32 {
        self.mean
    }

    /// Training std used for normalization, floored at [`STD_FLOOR`].
    /// For a multivariate model this is the *target* column's std.
    pub fn std(&self) -> f32 {
        self.std
    }

    /// Input column count `N` (1 = univariate).
    pub fn n_columns(&self) -> usize {
        self.n_columns
    }

    /// Index of the forecast (target) input column.
    pub fn target_idx(&self) -> usize {
        self.target_idx
    }

    /// Column names in input order. Empty for a plain univariate model;
    /// multivariate models carry one name per column.
    pub fn column_names(&self) -> &[String] {
        &self.column_names
    }

    /// Target column name, if names are stored.
    pub fn target_name(&self) -> Option<&str> {
        self.column_names.get(self.target_idx).map(|s| s.as_str())
    }

    /// Per-column normalization means, input order.
    pub fn means(&self) -> &[f32] {
        &self.means
    }

    /// Per-column normalization stds, input order.
    pub fn stds(&self) -> &[f32] {
        &self.stds
    }

    /// True when the model takes more than one input column.
    pub fn is_multivariate(&self) -> bool {
        self.n_columns > 1
    }

    /// Flattened input width of one sample (`window * n_columns`, plus
    /// `horizon * (n_columns - 1)` future exogenous values for a
    /// future-exogenous model); the MLP's input dimension. (The GRU
    /// consumes `n_columns` per step over `window` steps — or
    /// `window + horizon` steps for a future-exogenous model, whose
    /// future steps add a `0.0` normalized target placeholder — so its
    /// sequence row is wider than this flat layout.)
    pub fn input_dim(&self) -> usize {
        forecast_input_dim(self.window, self.horizon, self.n_columns, self.future_exog)
    }

    /// True when the model requires known future exogenous values at
    /// predict time ([`ForecastModel::predict_future_exog`]).
    pub fn future_exog(&self) -> bool {
        self.future_exog
    }

    /// Exogenous (non-target) column indices, input order.
    pub fn exog_indices(&self) -> Vec<usize> {
        exog_indices(self.n_columns, self.target_idx)
    }

    /// Exogenous column names in input order (generated `col{i}` names
    /// when the model carries no names). Empty for a univariate model.
    pub fn exog_column_names(&self) -> Vec<String> {
        self.exog_indices()
            .iter()
            .map(|&c| {
                self.column_names
                    .get(c)
                    .cloned()
                    .unwrap_or_else(|| format!("col{c}"))
            })
            .collect()
    }

    /// Interval calibration measured at train time, if present.
    /// `None` for a model loaded from a pre-interval GGUF or built
    /// from parts — interval prediction then errors (retrain to get
    /// calibrated widths).
    pub fn interval_calibration(&self) -> Option<&IntervalCalibration> {
        self.interval_calibration.as_ref()
    }

    /// Number of held-out validation windows behind the interval
    /// calibration, if calibrated.
    pub fn calibration_windows(&self) -> Option<usize> {
        self.interval_calibration.as_ref().map(|c| c.windows())
    }

    /// Per-horizon-step interval half-widths at `level` (80/90/95),
    /// original units. Errors on an unsupported level or when the
    /// model carries no calibration.
    pub fn interval_half_widths(&self, level: u8) -> Result<&[f32]> {
        interval_level_index(level)?;
        match &self.interval_calibration {
            Some(calibration) => calibration.half_widths(level),
            None => shape_err(
                "forecast interval: this model has no interval calibration (it was saved before prediction intervals existed, or built from parts); retrain it to get calibrated 80/90/95 intervals",
            ),
        }
    }

    /// Replace the column names (e.g. real CSV headers after
    /// [`ForecastModel::train_multi`], before GGUF export). Exactly one
    /// non-empty, unique name per input column is required.
    pub fn set_column_names(&mut self, names: Vec<String>) -> Result<()> {
        if names.len() != self.n_columns {
            return shape_err(format!(
                "forecast: {} column names for {} columns",
                names.len(),
                self.n_columns
            ));
        }
        validate_column_names(&names)?;
        self.column_names = names;
        Ok(())
    }

    /// Which architecture this model is.
    pub fn kind(&self) -> ForecastKind {
        match self.inner {
            ForecastInner::Mlp(_) => ForecastKind::Mlp,
            ForecastInner::Gru(_) => ForecastKind::Gru,
        }
    }

    /// GRU hidden-state width; `None` for an MLP model.
    pub fn gru_hidden(&self) -> Option<usize> {
        match &self.inner {
            ForecastInner::Mlp(_) => None,
            ForecastInner::Gru(gru) => Some(gru.hidden),
        }
    }

    /// The underlying MLP (tanh hidden layers, linear output);
    /// `None` for a GRU model.
    pub fn mlp(&self) -> Option<&Mlp> {
        match &self.inner {
            ForecastInner::Mlp(mlp) => Some(mlp),
            ForecastInner::Gru(_) => None,
        }
    }

    /// Architecture sizes. MLP: layer sizes, e.g. `[24, 64, 32, 6]`
    /// (window x columns, hidden..., horizon). GRU: `[window, hidden, horizon]`
    /// (past window, hidden-state width, horizon) — not layer sizes,
    /// since the GRU consumes the sequence one step at a time. A
    /// future-exogenous GRU keeps this same triple; its sequence runs
    /// `window + horizon` steps, which the future-exogenous flag
    /// records separately.
    pub fn sizes(&self) -> Vec<usize> {
        match &self.inner {
            ForecastInner::Mlp(mlp) => mlp.sizes(),
            ForecastInner::Gru(gru) => vec![self.window, gru.hidden, self.horizon],
        }
    }

    /// Hidden activation: tanh for both kinds (MLP hidden layers; the
    /// GRU candidate `n` — its gates are sigmoid).
    pub fn activation(&self) -> Activation {
        match &self.inner {
            ForecastInner::Mlp(mlp) => mlp.activation(),
            ForecastInner::Gru(_) => Activation::Tanh,
        }
    }

    /// MLP layer specs (in/out features + param indices), for GGUF
    /// export; `None` for a GRU model (its tensors are the named
    /// parameters from [`ForecastModel::params`]).
    pub fn layers(&self) -> Option<&[Linear]> {
        match &self.inner {
            ForecastInner::Mlp(mlp) => Some(mlp.layers()),
            ForecastInner::Gru(_) => None,
        }
    }

    /// All parameters, for GGUF export. MLP: layer order (weight, bias,
    /// weight, bias, ...), named `layer{i}.weight` / `layer{i}.bias`.
    /// GRU: `gru.w_z`, `gru.u_z`, `gru.b_z`, `gru.w_r`, `gru.u_r`,
    /// `gru.b_r`, `gru.w_n`, `gru.u_n`, `gru.b_n`, `head.weight`,
    /// `head.bias` (shapes in [`ForecastModel::from_parts_gru`]).
    pub fn params(&self) -> &[Param] {
        match &self.inner {
            ForecastInner::Mlp(mlp) => mlp.params(),
            ForecastInner::Gru(gru) => &gru.params,
        }
    }
}

/// Configuration for [`train_forecast_multi`].
#[derive(Debug, Clone, PartialEq)]
pub struct ForecastMultiConfig {
    /// Architecture (MLP or GRU).
    pub kind: ForecastKind,
    /// Past steps per sample.
    pub window: usize,
    /// Future target values per sample.
    pub horizon: usize,
    /// MLP hidden-layer widths (empty = linear), or exactly one GRU
    /// hidden-state width for [`ForecastKind::Gru`].
    pub hidden: Vec<usize>,
    /// Training epochs.
    pub epochs: usize,
    /// AdamW learning rate, in `(0, 1]`.
    pub lr: f32,
    /// Init/shuffle seed (same seed + data = same model).
    pub seed: u64,
    /// Column names in input order; empty generates `col0`, `col1`, ...
    pub column_names: Vec<String>,
    /// Also read known future exogenous values over the horizon
    /// ([`ForecastModel::train_multi_future_exog`] for the MLP,
    /// [`ForecastModel::train_gru_multi_future_exog`] for the GRU).
    pub future_exog: bool,
}

impl Default for ForecastMultiConfig {
    fn default() -> Self {
        Self {
            kind: ForecastKind::Mlp,
            window: 24,
            horizon: 6,
            hidden: vec![64, 32],
            epochs: 200,
            lr: 0.01,
            seed: 42,
            column_names: Vec::new(),
            future_exog: false,
        }
    }
}

/// Train a multivariate forecaster from column-major `f64` columns:
/// `columns[c]` is input column `c` (all one length), forecasting
/// `columns[target_idx]` `config.horizon` steps ahead from the last
/// `config.window` steps of every column. Values are converted to
/// `f32` (non-finite or out-of-`f32`-range values are errors, never
/// silently saturated). See [`ForecastModel::train_multi`] for the
/// training semantics and error cases; `config.column_names`, when
/// given, must hold one name per column.
pub fn train_forecast_multi(
    columns: &[Vec<f64>],
    target_idx: usize,
    config: &ForecastMultiConfig,
) -> Result<(ForecastModel, ForecastReport)> {
    let mut converted: Vec<Vec<f32>> = Vec::with_capacity(columns.len());
    for (c, column) in columns.iter().enumerate() {
        let mut out = Vec::with_capacity(column.len());
        for (i, &v) in column.iter().enumerate() {
            let v32 = v as f32;
            if !v.is_finite() || !v32.is_finite() {
                return shape_err(format!(
                    "forecast: column {c} value at index {i} is not finite in f32 ({v})"
                ));
            }
            out.push(v32);
        }
        converted.push(out);
    }
    let (mut model, report) = if config.future_exog {
        ForecastModel::train_multi_with_kind_future_exog(
            config.kind,
            &converted,
            target_idx,
            config.window,
            config.horizon,
            &config.hidden,
            config.epochs,
            config.lr,
            config.seed,
        )?
    } else {
        ForecastModel::train_multi_with_kind(
            config.kind,
            &converted,
            target_idx,
            config.window,
            config.horizon,
            &config.hidden,
            config.epochs,
            config.lr,
            config.seed,
        )?
    };
    if !config.column_names.is_empty() {
        model.set_column_names(config.column_names.clone())?;
    }
    Ok((model, report))
}
