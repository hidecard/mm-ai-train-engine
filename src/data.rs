//! Dataset + DataLoader: batching and seeded shuffling.
//!
//! A [`Dataset`] holds feature rows plus either class labels
//! (classification) or target rows (regression). A [`DataLoader`] yields
//! flat [`Batch`]es; with shuffling enabled the order is a Fisher-Yates
//! permutation from the loader's own seeded [`Rng`], so training runs are
//! reproducible for a given seed.

use crate::error::{shape_err, Result};
use crate::rng::{Rng, RngState};

/// Largest accepted class id + 1 (see `Dataset::classification`).
const MAX_CLASSES: usize = 1 << 20;

/// In-memory dataset of `(features, label/target)` rows.
#[derive(Debug, Clone)]
pub struct Dataset {
    inputs: Vec<Vec<f32>>,
    /// Regression targets, one row per sample (empty for classification).
    targets: Vec<Vec<f32>>,
    /// Class labels, one per sample (empty for regression).
    labels: Vec<usize>,
    input_dim: usize,
    target_dim: usize,
}

impl Dataset {
    /// Classification dataset: feature rows + one class label per row.
    pub fn classification(inputs: Vec<Vec<f32>>, labels: Vec<usize>) -> Result<Self> {
        let input_dim = validate_rows(&inputs, "inputs")?;
        if inputs.len() != labels.len() {
            return shape_err(format!(
                "{} input rows but {} labels",
                inputs.len(),
                labels.len()
            ));
        }
        // A label near usize::MAX would overflow `max_label + 1`
        // class-count math downstream (and no model can have that
        // many classes); reject implausible class ids at the door.
        if let Some(&label) = labels.iter().max() {
            if label >= MAX_CLASSES {
                return shape_err(format!(
                    "class label {label} is implausibly large (limit {MAX_CLASSES} classes)"
                ));
            }
        }
        Ok(Self {
            inputs,
            targets: Vec::new(),
            labels,
            input_dim,
            target_dim: 0,
        })
    }

    /// Regression dataset: feature rows + target rows.
    pub fn regression(inputs: Vec<Vec<f32>>, targets: Vec<Vec<f32>>) -> Result<Self> {
        let input_dim = validate_rows(&inputs, "inputs")?;
        let target_dim = validate_rows(&targets, "targets")?;
        if inputs.len() != targets.len() {
            return shape_err(format!(
                "{} input rows but {} target rows",
                inputs.len(),
                targets.len()
            ));
        }
        Ok(Self {
            inputs,
            targets,
            labels: Vec::new(),
            input_dim,
            target_dim,
        })
    }

    pub fn len(&self) -> usize {
        self.inputs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inputs.is_empty()
    }

    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    pub fn target_dim(&self) -> usize {
        self.target_dim
    }

    /// Feature rows.
    pub fn inputs(&self) -> &[Vec<f32>] {
        &self.inputs
    }

    /// Regression target rows (empty for classification).
    pub fn targets(&self) -> &[Vec<f32>] {
        &self.targets
    }

    /// Class labels (empty for regression).
    pub fn labels(&self) -> &[usize] {
        &self.labels
    }

    pub fn is_classification(&self) -> bool {
        !self.labels.is_empty()
    }
}

fn validate_rows(rows: &[Vec<f32>], what: &str) -> Result<usize> {
    if rows.is_empty() {
        return shape_err(format!("{what}: dataset is empty"));
    }
    let dim = rows[0].len();
    if dim == 0 {
        return shape_err(format!("{what}: rows must be non-empty"));
    }
    if rows.iter().any(|r| r.len() != dim) {
        return shape_err(format!("{what}: ragged rows, expected width {dim}"));
    }
    Ok(dim)
}

/// One flat batch ready to feed a tape leaf: `x` is `[batch, input_dim]`
/// row-major; `y` is `[batch, target_dim]` for regression; `labels` holds
/// class ids for classification.
#[derive(Debug, Clone)]
pub struct Batch {
    pub x: Vec<f32>,
    pub batch: usize,
    pub input_dim: usize,
    pub y: Vec<f32>,
    pub labels: Vec<usize>,
}

/// Batching iterator factory over a [`Dataset`].
#[derive(Debug, Clone)]
pub struct DataLoader {
    dataset: Dataset,
    batch_size: usize,
    shuffle: bool,
    rng: Rng,
}

impl DataLoader {
    pub fn new(dataset: Dataset, batch_size: usize, shuffle: bool, seed: u64) -> Result<Self> {
        if batch_size == 0 {
            return shape_err("batch_size must be at least 1");
        }
        Ok(Self {
            dataset,
            batch_size,
            shuffle,
            rng: Rng::new(seed),
        })
    }

    pub fn dataset(&self) -> &Dataset {
        &self.dataset
    }

    /// Snapshot the shuffle RNG state (checkpoint resume). Store this
    /// alongside the weights/optimizer and restore it with
    /// [`DataLoader::set_rng_state`] so the resumed run sees the same
    /// batch order an uninterrupted run would.
    pub fn rng_state(&self) -> RngState {
        self.rng.state()
    }

    /// Restore a shuffle RNG snapshot taken by [`DataLoader::rng_state`].
    pub fn set_rng_state(&mut self, state: RngState) {
        self.rng.set_state(state);
    }

    /// Number of batches per epoch (last batch may be smaller).
    pub fn num_batches(&self) -> usize {
        self.dataset.len().div_ceil(self.batch_size)
    }

    /// All batches for one epoch. Each call advances the RNG, so successive
    /// epochs get different shuffles while the whole run stays deterministic
    /// for a given seed.
    pub fn batches(&mut self) -> Vec<Batch> {
        let mut order: Vec<usize> = (0..self.dataset.len()).collect();
        if self.shuffle {
            self.rng.shuffle(&mut order);
        }
        order
            .chunks(self.batch_size)
            .map(|idxs| {
                let mut x = Vec::with_capacity(idxs.len() * self.dataset.input_dim);
                let mut y = Vec::with_capacity(idxs.len() * self.dataset.target_dim);
                let mut labels = Vec::new();
                for &i in idxs {
                    x.extend_from_slice(&self.dataset.inputs[i]);
                    if self.dataset.is_classification() {
                        labels.push(self.dataset.labels[i]);
                    } else {
                        y.extend_from_slice(&self.dataset.targets[i]);
                    }
                }
                Batch {
                    x,
                    batch: idxs.len(),
                    input_dim: self.dataset.input_dim,
                    y,
                    labels,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classification_dataset(n: usize) -> Dataset {
        let inputs: Vec<Vec<f32>> = (0..n).map(|i| vec![i as f32, 0.0]).collect();
        let labels: Vec<usize> = (0..n).map(|i| i % 3).collect();
        Dataset::classification(inputs, labels).unwrap()
    }

    #[test]
    fn batches_cover_every_sample_once() {
        let mut loader = DataLoader::new(classification_dataset(10), 4, true, 5).unwrap();
        assert_eq!(loader.num_batches(), 3);
        let batches = loader.batches();
        assert_eq!(
            batches.iter().map(|b| b.batch).collect::<Vec<_>>(),
            vec![4, 4, 2]
        );
        let mut seen: Vec<i32> = batches
            .iter()
            .flat_map(|b| b.x.chunks(2).map(|row| row[0] as i32))
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..10).collect::<Vec<_>>());
        for b in &batches {
            assert_eq!(b.labels.len(), b.batch);
        }
    }

    #[test]
    fn shuffle_is_deterministic_and_changes_per_epoch() {
        let mut a = DataLoader::new(classification_dataset(20), 20, true, 99).unwrap();
        let mut b = DataLoader::new(classification_dataset(20), 20, true, 99).unwrap();
        let epoch1_a = a.batches()[0].x.clone();
        let epoch1_b = b.batches()[0].x.clone();
        assert_eq!(epoch1_a, epoch1_b);
        let epoch2_a = a.batches()[0].x.clone();
        assert_ne!(epoch1_a, epoch2_a);
    }

    #[test]
    fn no_shuffle_keeps_order() {
        let mut loader = DataLoader::new(classification_dataset(5), 2, false, 1).unwrap();
        let batches = loader.batches();
        assert_eq!(batches[0].x, vec![0.0, 0.0, 1.0, 0.0]);
        assert_eq!(batches[2].x, vec![4.0, 0.0]);
    }

    #[test]
    fn regression_batches_carry_targets() {
        let ds = Dataset::regression(
            vec![vec![1.0], vec![2.0], vec![3.0]],
            vec![vec![2.0], vec![4.0], vec![6.0]],
        )
        .unwrap();
        let mut loader = DataLoader::new(ds, 2, false, 1).unwrap();
        let batches = loader.batches();
        assert_eq!(batches[0].y, vec![2.0, 4.0]);
        assert!(batches[0].labels.is_empty());
    }

    #[test]
    fn invalid_datasets_are_errors() {
        assert!(Dataset::classification(vec![], vec![]).is_err());
        assert!(Dataset::classification(vec![vec![1.0], vec![1.0, 2.0]], vec![0, 1]).is_err());
        assert!(Dataset::classification(vec![vec![1.0]], vec![0, 1]).is_err());
        assert!(Dataset::regression(vec![vec![1.0]], vec![vec![1.0], vec![2.0]]).is_err());
        let ds = classification_dataset(4);
        assert!(DataLoader::new(ds, 0, false, 1).is_err());
    }
}
