//! Time-series forecasting with a window MLP.
//!
//! This is honestly a plain feed-forward model, **not** a GRU/LSTM/Transformer:
//! the last `window` values of a univariate series go in (normalized by the
//! training mean/std stored in the model) and the next `horizon` values come
//! out of an [`Mlp`] with tanh hidden layers and a linear output layer. There
//! is no recurrence and no attention; long-range structure beyond the window
//! cannot be represented.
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

use crate::data::{DataLoader, Dataset};
use crate::error::{shape_err, Result};
use crate::formats::{csv_columns, csv_feature_rows};
use crate::nn::{Activation, Linear, Mlp, Param};
use crate::optim::AdamW;
use crate::rng::Rng;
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

const BATCH_SIZE: usize = 32;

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

/// A trained window-MLP forecaster. See the module docs for what this is
/// (and is not).
#[derive(Debug, Clone)]
pub struct ForecastModel {
    mlp: Mlp,
    window: usize,
    horizon: usize,
    mean: f32,
    std: f32,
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
        validate_window_horizon(window, horizon)?;
        validate_series(series)?;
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
        let n_windows = series.len() - window - horizon + 1;
        if n_windows * (window + horizon) > MAX_WINDOW_ELEMENTS {
            return shape_err(format!(
                "forecast: {n_windows} windows x {} values exceeds the \
                 {MAX_WINDOW_ELEMENTS}-element cap; shorten the series or window",
                window + horizon
            ));
        }

        let (inputs, targets) = make_windows(series, window, horizon);
        let (train_x, train_y, val_x, val_y) = split_train_val(inputs, targets);

        // Mean/std from series values before the first validation target
        // (train inputs end at train_x.len() + window), in f64.
        let stats_end = train_x.len() + window;
        let stats = &series[..stats_end];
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
            return shape_err("forecast: series magnitude too large to normalize");
        }
        let normalize = |rows: &[Vec<f32>]| -> Vec<Vec<f32>> {
            rows.iter()
                .map(|row| row.iter().map(|&v| (v - mean) / std).collect())
                .collect()
        };

        let mut sizes = vec![window];
        sizes.extend_from_slice(hidden);
        sizes.push(horizon);
        let mut mlp = Mlp::new(&sizes, Activation::Tanh, &mut Rng::new(seed))?;

        let dataset = Dataset::regression(normalize(&train_x), normalize(&train_y))?;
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

        let model = Self {
            mlp,
            window,
            horizon,
            mean,
            std,
        };
        let train_pred = model.predict_rows(&train_x)?;
        let val_pred = model.predict_rows(&val_x)?;
        let naive = naive_last_value(&val_x, horizon);
        let report = ForecastReport {
            train_mae: mae(&train_pred, &train_y)?,
            val_mae: mae(&val_pred, &val_y)?,
            val_rmse: rmse(&val_pred, &val_y)?,
            naive_val_mae: mae(&naive, &val_y)?,
            naive_val_rmse: rmse(&naive, &val_y)?,
            final_loss: final_loss as f32,
        };
        Ok((model, report))
    }

    /// Rebuild a model from stored parts (e.g. GGUF import). Validates that
    /// `mlp` maps `window -> horizon` and the normalization stats are sane.
    pub fn from_parts(
        window: usize,
        horizon: usize,
        mean: f32,
        std: f32,
        mlp: Mlp,
    ) -> Result<Self> {
        validate_window_horizon(window, horizon)?;
        if mlp.input_dim() != window || mlp.output_dim() != horizon {
            return shape_err(format!(
                "forecast: mlp maps {} -> {}, expected window {window} -> horizon {horizon}",
                mlp.input_dim(),
                mlp.output_dim()
            ));
        }
        if !mean.is_finite() {
            return shape_err(format!("forecast: mean must be finite, got {mean}"));
        }
        if !std.is_finite() || std < STD_FLOOR {
            return shape_err(format!(
                "forecast: std must be finite and >= {STD_FLOOR}, got {std}"
            ));
        }
        Ok(Self {
            mlp,
            window,
            horizon,
            mean,
            std,
        })
    }

    /// Forecast the next `horizon` values from the last `window` values of
    /// `recent` (extra older values are ignored). Output is denormalized
    /// to the series' original units.
    pub fn predict(&self, recent: &[f32]) -> Result<Vec<f32>> {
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

    fn predict_rows(&self, rows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let flat: Vec<f32> = rows
            .iter()
            .flat_map(|row| row.iter().map(|&v| (v - self.mean) / self.std))
            .collect();
        let out = self.mlp.predict(&flat, rows.len())?;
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
    pub fn std(&self) -> f32 {
        self.std
    }

    /// The underlying MLP (tanh hidden layers, linear output).
    pub fn mlp(&self) -> &Mlp {
        &self.mlp
    }

    /// Layer sizes, e.g. `[24, 64, 32, 6]` (window, hidden..., horizon).
    pub fn sizes(&self) -> Vec<usize> {
        self.mlp.sizes()
    }

    pub fn activation(&self) -> Activation {
        self.mlp.activation()
    }

    /// Layer specs (in/out features + param indices), for GGUF export.
    pub fn layers(&self) -> &[Linear] {
        self.mlp.layers()
    }

    /// All parameters in layer order (weight, bias, weight, bias, ...),
    /// named `layer{i}.weight` / `layer{i}.bias`, for GGUF export.
    pub fn params(&self) -> &[Param] {
        self.mlp.params()
    }
}
