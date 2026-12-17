//! Small convolutional neural network for grayscale image classification.
//!
//! Architecture (fixed shape, configurable widths):
//!
//! ```text
//! x [N, 1, S, S]
//!   -> conv3x3(channels1, padding 1) -> relu -> maxpool2
//!   -> conv3x3(channels2, padding 1) -> relu -> maxpool2
//!   -> flatten -> linear head -> logits [N, num_classes]
//! ```
//!
//! Trained with AdamW + softmax cross-entropy, deterministic for a fixed
//! seed. Sized for small images (e.g. 16x16 or 28x28) on CPU — this is a
//! learning/personal-dataset model, not an ImageNet competitor.

use crate::error::{shape_err, Result};
use crate::image::ImageDataset;
use crate::nn::{check_param_total, Param};
use crate::optim::{AdamW, Optimizer};
use crate::rng::Rng;
use crate::tape::{Tape, TensorId};

/// Hyper-parameters of a [`Cnn`] model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CnnConfig {
    /// Square input size (images are `input_size x input_size`, 1 channel).
    pub input_size: usize,
    /// Output channels of the first convolution.
    pub channels1: usize,
    /// Output channels of the second convolution.
    pub channels2: usize,
    pub num_classes: usize,
}

impl CnnConfig {
    pub fn validate(&self) -> Result<()> {
        if self.input_size < 4 {
            return shape_err(format!(
                "cnn input_size {} too small: two 2x2 pools need at least 4",
                self.input_size
            ));
        }
        if self.channels1 == 0 || self.channels2 == 0 || self.num_classes < 2 {
            return shape_err(format!(
                "cnn channels must be non-zero and num_classes at least 2: {self:?}"
            ));
        }
        // Total parameters, checked: config dims come from model
        // files, and Cnn::new allocates every parameter up front.
        let (c1, c2, classes) = (self.channels1, self.channels2, self.num_classes);
        let pooled = self.pooled_size();
        let total = (|| {
            let flat = c2.checked_mul(pooled)?.checked_mul(pooled)?;
            c1.checked_mul(9)? // conv1 weight
                .checked_add(c1)?
                .checked_add(c2.checked_mul(c1)?.checked_mul(9)?)? // conv2
                .checked_add(c2)?
                .checked_add(flat.checked_mul(classes)?)? // head
                .checked_add(classes)
        })();
        check_param_total(total, "cnn config")
    }

    /// Spatial size after both 2x2 stride-2 pools.
    pub fn pooled_size(&self) -> usize {
        (self.input_size / 2) / 2
    }

    /// Flattened feature count feeding the linear head.
    pub fn flat_dim(&self) -> usize {
        // Saturating: callable on an unvalidated config from a file.
        self.channels2
            .saturating_mul(self.pooled_size())
            .saturating_mul(self.pooled_size())
    }
}

#[derive(Debug, Clone)]
pub struct Cnn {
    config: CnnConfig,
    params: Vec<Param>,
}

// Parameter indices, in params() order.
const CONV1_W: usize = 0;
const CONV1_B: usize = 1;
const CONV2_W: usize = 2;
const CONV2_B: usize = 3;
const HEAD_W: usize = 4;
const HEAD_B: usize = 5;

impl Cnn {
    /// Build a randomly initialized CNN (He init for conv/head weights).
    pub fn new(config: CnnConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let he = |rng: &mut Rng, fan_in: usize, count: usize| -> Vec<f32> {
            let std = (2.0 / fan_in as f32).sqrt();
            (0..count).map(|_| rng.normal_with(0.0, std)).collect()
        };
        let (c1, c2) = (config.channels1, config.channels2);
        let params = vec![
            Param::new("conv1.weight", vec![c1, 1, 3, 3], he(rng, 9, c1 * 9))?,
            Param::zeros("conv1.bias", vec![c1]),
            Param::new(
                "conv2.weight",
                vec![c2, c1, 3, 3],
                he(rng, c1 * 9, c2 * c1 * 9),
            )?,
            Param::zeros("conv2.bias", vec![c2]),
            Param::new(
                "head.weight",
                vec![config.flat_dim(), config.num_classes],
                he(
                    rng,
                    config.flat_dim(),
                    config.flat_dim() * config.num_classes,
                ),
            )?,
            Param::zeros("head.bias", vec![config.num_classes]),
        ];
        Ok(Self { config, params })
    }

    /// Rebuild from config + saved parameters, validating names/shapes.
    pub fn from_params(config: CnnConfig, params: Vec<Param>) -> Result<Self> {
        let mut model = Self::new(config, &mut Rng::new(0))?;
        if model.params.len() != params.len() {
            return shape_err(format!(
                "cnn params: file has {}, config {config:?} needs {}",
                params.len(),
                model.params.len()
            ));
        }
        for (dst, src) in model.params.iter_mut().zip(&params) {
            if dst.name != src.name || dst.shape != src.shape {
                return shape_err(format!(
                    "cnn param mismatch: file has {} {:?}, config expects {} {:?}",
                    src.name, src.shape, dst.name, dst.shape
                ));
            }
            dst.data.copy_from_slice(&src.data);
            dst.zero_grad();
        }
        Ok(model)
    }

    pub fn config(&self) -> CnnConfig {
        self.config
    }

    pub fn params(&self) -> &[Param] {
        &self.params
    }

    pub fn params_mut(&mut self) -> &mut [Param] {
        &mut self.params
    }

    pub fn param_count(&self) -> usize {
        self.params.iter().map(|p| p.numel()).sum()
    }

    pub fn zero_grad(&mut self) {
        for p in &mut self.params {
            p.zero_grad();
        }
    }

    /// Forward pass. `images` is a flat batch of `batch` normalized
    /// `input_size x input_size` grayscale images.
    /// Returns `(logits_id [batch, num_classes], param_leaf_ids)`.
    pub fn forward(
        &self,
        tape: &mut Tape,
        images: &[f32],
        batch: usize,
    ) -> Result<(TensorId, Vec<TensorId>)> {
        let size = self.config.input_size;
        let expected = batch.checked_mul(size).and_then(|n| n.checked_mul(size));
        if batch == 0 || expected != Some(images.len()) {
            return shape_err(format!(
                "cnn forward: {} pixels for batch {batch} of {size}x{size} images",
                images.len()
            ));
        }
        let mut leaf: Vec<TensorId> = Vec::with_capacity(self.params.len());
        for param in &self.params {
            leaf.push(tape.leaf(param.data.clone(), param.shape.clone())?);
        }
        let x = tape.leaf(images.to_vec(), vec![batch, 1, size, size])?;
        let h = tape.conv2d(x, leaf[CONV1_W], leaf[CONV1_B], 1, 1)?;
        let h = tape.relu(h)?;
        let h = tape.max_pool2d(h, 2, 2)?;
        let h = tape.conv2d(h, leaf[CONV2_W], leaf[CONV2_B], 1, 1)?;
        let h = tape.relu(h)?;
        let h = tape.max_pool2d(h, 2, 2)?;
        let flat = tape.reshape(h, vec![batch, self.config.flat_dim()])?;
        let logits = tape.matmul(flat, leaf[HEAD_W])?;
        let logits = tape.add(logits, leaf[HEAD_B])?;
        Ok((logits, leaf))
    }

    /// Copy gradients from the tape back into the parameters.
    pub fn collect_grads(&mut self, tape: &Tape, leaf_ids: &[TensorId]) -> Result<()> {
        if leaf_ids.len() != self.params.len() {
            return shape_err(format!(
                "collect_grads: {} leaf ids for {} params",
                leaf_ids.len(),
                self.params.len()
            ));
        }
        for (param, &leaf) in self.params.iter_mut().zip(leaf_ids) {
            let grad = tape.grad(leaf)?;
            for (dst, &src) in param.grad.iter_mut().zip(grad) {
                *dst += src;
            }
        }
        Ok(())
    }

    /// Logits for a flat batch of images: `[batch * num_classes]`.
    pub fn logits(&self, images: &[f32], batch: usize) -> Result<Vec<f32>> {
        let mut tape = Tape::new();
        let (logits, _) = self.forward(&mut tape, images, batch)?;
        Ok(tape.data(logits)?.to_vec())
    }

    /// Class probabilities for one image.
    pub fn predict_proba(&self, image: &[f32]) -> Result<Vec<f32>> {
        let logits = self.logits(image, 1)?;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        Ok(exps.iter().map(|e| e / sum).collect())
    }

    /// Fraction of `dataset` classified correctly (argmax vs label).
    pub fn accuracy(&self, dataset: &ImageDataset) -> Result<f64> {
        if dataset.size != self.config.input_size {
            return shape_err(format!(
                "cnn accuracy: dataset images are {}x{}, model expects {}x{}",
                dataset.size, dataset.size, self.config.input_size, self.config.input_size
            ));
        }
        if dataset.is_empty() {
            return Ok(0.0);
        }
        // Evaluate in chunks so a large dataset does not build one huge tape.
        let mut correct = 0usize;
        for chunk in dataset.images.chunks(64).zip(dataset.labels.chunks(64)) {
            let (images, labels) = chunk;
            let flat: Vec<f32> = images.iter().flatten().copied().collect();
            let logits = self.logits(&flat, images.len())?;
            let classes = self.config.num_classes;
            for (i, &label) in labels.iter().enumerate() {
                let row = &logits[i * classes..(i + 1) * classes];
                let best = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                if best == label {
                    correct += 1;
                }
            }
        }
        Ok(correct as f64 / dataset.len() as f64)
    }

    /// Train on `dataset` for `epochs` passes (shuffled mini-batches,
    /// AdamW). `on_epoch` receives `(epoch_1_based, mean_loss,
    /// train_accuracy)`; returns the final epoch's `(loss, accuracy)`.
    pub fn train(
        &mut self,
        dataset: &ImageDataset,
        epochs: usize,
        batch_size: usize,
        lr: f32,
        seed: u64,
        mut on_epoch: impl FnMut(usize, f64, f64),
    ) -> Result<(f64, f64)> {
        if dataset.is_empty() {
            return shape_err("cnn train: dataset is empty");
        }
        if dataset.size != self.config.input_size {
            return shape_err(format!(
                "cnn train: dataset images are {}x{}, model expects {}x{}",
                dataset.size, dataset.size, self.config.input_size, self.config.input_size
            ));
        }
        if dataset.num_classes() != self.config.num_classes {
            return shape_err(format!(
                "cnn train: dataset has {} classes, model head has {}",
                dataset.num_classes(),
                self.config.num_classes
            ));
        }
        if epochs == 0 || batch_size == 0 {
            return shape_err("cnn train: epochs and batch_size must be at least 1");
        }
        let mut optimizer = AdamW::new(lr).with_weight_decay(0.0001);
        let mut rng = Rng::new(seed);
        let mut order: Vec<usize> = (0..dataset.len()).collect();
        let mut final_loss = f64::NAN;
        let mut final_accuracy = 0.0f64;
        for epoch in 1..=epochs {
            rng.shuffle(&mut order);
            let mut total_loss = 0.0f64;
            let mut seen = 0usize;
            let mut correct = 0usize;
            for batch_indices in order.chunks(batch_size) {
                let batch = batch_indices.len();
                let mut images = Vec::with_capacity(batch * dataset.size * dataset.size);
                let mut labels = Vec::with_capacity(batch);
                for &index in batch_indices {
                    images.extend_from_slice(&dataset.images[index]);
                    labels.push(dataset.labels[index]);
                }
                let mut tape = Tape::new();
                let (logits, leaf_ids) = self.forward(&mut tape, &images, batch)?;
                let loss_id = tape.softmax_cross_entropy(logits, &labels)?;
                let loss = tape.scalar(loss_id)?;
                // Train accuracy from this batch's pre-step logits (avoids
                // a second full forward pass over the dataset per epoch).
                {
                    let logits_data = tape.data(logits)?;
                    let classes = self.config.num_classes;
                    for (i, &label) in labels.iter().enumerate() {
                        let row = &logits_data[i * classes..(i + 1) * classes];
                        let best = row
                            .iter()
                            .enumerate()
                            .max_by(|a, b| {
                                a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .map(|(idx, _)| idx)
                            .unwrap_or(0);
                        if best == label {
                            correct += 1;
                        }
                    }
                }
                tape.backward(loss_id)?;
                self.zero_grad();
                self.collect_grads(&tape, &leaf_ids)?;
                optimizer.step(&mut self.params);
                total_loss += loss as f64 * batch as f64;
                seen += batch;
            }
            final_loss = total_loss / seen.max(1) as f64;
            final_accuracy = correct as f64 / seen.max(1) as f64;
            on_epoch(epoch, final_loss, final_accuracy);
        }
        Ok((final_loss, final_accuracy))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::synthetic_shapes;

    fn tiny_config() -> CnnConfig {
        CnnConfig {
            input_size: 16,
            channels1: 4,
            channels2: 8,
            num_classes: 3,
        }
    }

    #[test]
    fn forward_logits_shape_and_param_count() {
        let model = Cnn::new(tiny_config(), &mut Rng::new(5)).unwrap();
        // conv1 4*9+4=40, conv2 8*4*9+8=296, head (8*4*4)*3+3=387
        assert_eq!(model.param_count(), 40 + 296 + 387);
        let images = vec![0.5f32; 2 * 16 * 16];
        let logits = model.logits(&images, 2).unwrap();
        assert_eq!(logits.len(), 2 * 3);
        assert!(logits.iter().all(|v| v.is_finite()));
        let probs = model.predict_proba(&images[..16 * 16]).unwrap();
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn config_validation() {
        let mut cfg = tiny_config();
        cfg.input_size = 3;
        assert!(Cnn::new(cfg, &mut Rng::new(1)).is_err());
        cfg = tiny_config();
        cfg.num_classes = 1;
        assert!(Cnn::new(cfg, &mut Rng::new(1)).is_err());
    }

    #[test]
    fn learns_synthetic_shapes_small() {
        // Small/fast version; the held-out >=90% check lives in tests/image.rs.
        let train = synthetic_shapes(12, 30, 42);
        let cfg = CnnConfig {
            input_size: 12,
            channels1: 6,
            channels2: 12,
            num_classes: 3,
        };
        let mut model = Cnn::new(cfg, &mut Rng::new(42)).unwrap();
        let (loss, accuracy) = model
            .train(&train, 15, 30, 0.005, 42, |_, _, _| {})
            .unwrap();
        assert!(loss < 0.5, "final loss {loss}");
        assert!(accuracy > 0.9, "train accuracy {accuracy}");
    }
}
