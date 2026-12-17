//! Neural-network layers: [`Param`], [`Linear`], and an [`Mlp`] builder.
//!
//! Parameters live outside the tape. A forward pass copies each parameter
//! into the tape as a leaf node and returns the leaf ids **in the same order
//! as `model.params()`**, so after `tape.backward(loss)` the training loop
//! can copy gradients straight back into the parameters and let an optimizer
//! update them.

use crate::error::{shape_err, Error, Result};
use crate::rng::Rng;
use crate::tape::{Tape, TensorId};

/// Largest total parameter count a model constructor will allocate.
/// Model dimensions come from files (checkpoint/GGUF/JSON headers),
/// so a tiny corrupt file must not be able to demand unbounded
/// allocation before its tensors are checked. 256M parameters is
/// far beyond this engine's tiny-model scope (data + grad = 2 GiB).
pub(crate) const MAX_MODEL_PARAMS: usize = 256 * 1024 * 1024;

/// Checked total-parameter validation shared by model constructors.
pub(crate) fn check_param_total(total: Option<usize>, what: &str) -> Result<()> {
    match total {
        Some(n) if n <= MAX_MODEL_PARAMS => Ok(()),
        _ => Err(Error::ShapeMismatch(format!(
            "{what} is implausibly large (limit {MAX_MODEL_PARAMS} parameters)"
        ))),
    }
}

/// A trainable parameter tensor (weights or biases) plus its gradient.
#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
    pub grad: Vec<f32>,
}

impl Param {
    pub fn new(name: impl Into<String>, shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        // Checked: shape dims come from files and their product can
        // overflow usize (panic in debug, wrap in release).
        let expected = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                Error::ShapeMismatch(format!("param shape {shape:?} element count overflow"))
            })?;
        if data.len() != expected {
            return shape_err(format!(
                "param data length {} does not match shape {shape:?}",
                data.len()
            ));
        }
        let grad = vec![0.0; data.len()];
        Ok(Self {
            name: name.into(),
            shape,
            data,
            grad,
        })
    }

    pub fn zeros(name: impl Into<String>, shape: Vec<usize>) -> Self {
        let n: usize = shape.iter().product();
        Self {
            name: name.into(),
            shape,
            data: vec![0.0; n],
            grad: vec![0.0; n],
        }
    }

    pub fn zero_grad(&mut self) {
        for g in &mut self.grad {
            *g = 0.0;
        }
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }
}

/// Hidden-layer activation for [`Mlp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Relu,
    Tanh,
    Sigmoid,
}

impl Activation {
    pub fn name(self) -> &'static str {
        match self {
            Activation::Relu => "relu",
            Activation::Tanh => "tanh",
            Activation::Sigmoid => "sigmoid",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "relu" => Some(Activation::Relu),
            "tanh" => Some(Activation::Tanh),
            "sigmoid" => Some(Activation::Sigmoid),
            _ => None,
        }
    }

    fn apply(self, tape: &mut Tape, x: TensorId) -> Result<TensorId> {
        match self {
            Activation::Relu => tape.relu(x),
            Activation::Tanh => tape.tanh(x),
            Activation::Sigmoid => tape.sigmoid(x),
        }
    }

    /// Weight-init standard deviation for a layer with `fan_in` inputs:
    /// He init for ReLU, Xavier/Glorot for tanh/sigmoid.
    fn init_std(self, fan_in: usize, fan_out: usize) -> f32 {
        match self {
            Activation::Relu => (2.0 / fan_in as f32).sqrt(),
            Activation::Tanh | Activation::Sigmoid => (2.0 / (fan_in + fan_out) as f32).sqrt(),
        }
    }
}

/// Fully-connected layer spec: `y = x @ W + b` with `W: [in, out]`, `b: [out]`.
/// The actual parameter tensors are stored in the owning model's param list;
/// this struct records which indices they are.
#[derive(Debug, Clone, Copy)]
pub struct Linear {
    pub in_features: usize,
    pub out_features: usize,
    pub weight_idx: usize,
    pub bias_idx: usize,
}

impl Linear {
    /// Append this layer's parameters to `params` (weight first, then bias)
    /// and return the layer spec pointing at them.
    pub fn init(
        params: &mut Vec<Param>,
        name_prefix: &str,
        in_features: usize,
        out_features: usize,
        activation: Activation,
        rng: &mut Rng,
    ) -> Self {
        let std = activation.init_std(in_features, out_features);
        let weight_data: Vec<f32> = (0..in_features * out_features)
            .map(|_| rng.normal_with(0.0, std))
            .collect();
        let weight_idx = params.len();
        params.push(
            Param::new(
                format!("{name_prefix}.weight"),
                vec![in_features, out_features],
                weight_data,
            )
            .expect("weight shape matches data by construction"),
        );
        let bias_idx = params.len();
        params.push(Param::zeros(
            format!("{name_prefix}.bias"),
            vec![out_features],
        ));
        Self {
            in_features,
            out_features,
            weight_idx,
            bias_idx,
        }
    }

    /// Forward: `x [batch, in] -> [batch, out]`.
    /// Returns the output id and the leaf ids of (weight, bias).
    pub fn forward(
        &self,
        tape: &mut Tape,
        params: &[Param],
        x: TensorId,
    ) -> Result<(TensorId, TensorId, TensorId)> {
        let w = &params[self.weight_idx];
        let b = &params[self.bias_idx];
        let w_id = tape.leaf(w.data.clone(), w.shape.clone())?;
        let b_id = tape.leaf(b.data.clone(), b.shape.clone())?;
        let h = tape.matmul(x, w_id)?;
        let y = tape.add(h, b_id)?;
        Ok((y, w_id, b_id))
    }
}

/// Multi-layer perceptron: stacked [`Linear`] layers with an activation
/// after every hidden layer (the output layer is linear, producing logits
/// or regression values).
#[derive(Debug, Clone)]
pub struct Mlp {
    layers: Vec<Linear>,
    params: Vec<Param>,
    activation: Activation,
    input_dim: usize,
    output_dim: usize,
}

impl Mlp {
    /// Build an MLP from layer sizes, e.g. `&[2, 16, 1]` is
    /// 2 inputs -> 16 hidden -> 1 output. Needs at least input + output.
    pub fn new(sizes: &[usize], activation: Activation, rng: &mut Rng) -> Result<Self> {
        if sizes.len() < 2 {
            return shape_err("Mlp needs at least [input, output] sizes");
        }
        if sizes.contains(&0) {
            return shape_err(format!("Mlp sizes must be non-zero: {sizes:?}"));
        }
        if sizes.len() > 4096 {
            return shape_err(format!("Mlp has {} layers (limit 4096)", sizes.len()));
        }
        let mut total = 0usize;
        for pair in sizes.windows(2) {
            total = match pair[0]
                .checked_mul(pair[1])
                .and_then(|w| w.checked_add(pair[1]))
                .and_then(|layer| total.checked_add(layer))
            {
                Some(n) => n,
                None => {
                    check_param_total(None, "Mlp architecture")?;
                    unreachable!("check_param_total(None) always errors")
                }
            };
        }
        check_param_total(Some(total), "Mlp architecture")?;
        let mut params = Vec::new();
        let mut layers = Vec::new();
        for i in 0..sizes.len() - 1 {
            layers.push(Linear::init(
                &mut params,
                &format!("layer{i}"),
                sizes[i],
                sizes[i + 1],
                activation,
                rng,
            ));
        }
        Ok(Self {
            layers,
            params,
            activation,
            input_dim: sizes[0],
            output_dim: *sizes.last().unwrap(),
        })
    }

    /// Layer sizes, e.g. `[2, 16, 8, 3]`.
    pub fn sizes(&self) -> Vec<usize> {
        let mut sizes = vec![self.input_dim];
        sizes.extend(self.layers.iter().map(|l| l.out_features));
        sizes
    }

    pub fn activation(&self) -> Activation {
        self.activation
    }

    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    pub fn output_dim(&self) -> usize {
        self.output_dim
    }

    pub fn layers(&self) -> &[Linear] {
        &self.layers
    }

    pub fn params(&self) -> &[Param] {
        &self.params
    }

    pub fn params_mut(&mut self) -> &mut [Param] {
        &mut self.params
    }

    /// Total number of trainable scalars.
    pub fn param_count(&self) -> usize {
        self.params.iter().map(|p| p.numel()).sum()
    }

    pub fn zero_grad(&mut self) {
        for p in &mut self.params {
            p.zero_grad();
        }
    }

    /// Forward pass on a tape.
    ///
    /// Returns `(output_id, param_leaf_ids)` where `param_leaf_ids[i]` is
    /// the tape node holding a copy of `self.params()[i]`. After
    /// `tape.backward(loss)`, call [`Mlp::collect_grads`] with those ids.
    pub fn forward(&self, tape: &mut Tape, x: TensorId) -> Result<(TensorId, Vec<TensorId>)> {
        let mut leaf_ids = Vec::with_capacity(self.params.len());
        let mut h = x;
        let last = self.layers.len() - 1;
        for (i, layer) in self.layers.iter().enumerate() {
            let (y, w_id, b_id) = layer.forward(tape, &self.params, h)?;
            leaf_ids.push(w_id);
            leaf_ids.push(b_id);
            h = if i == last {
                y
            } else {
                self.activation.apply(tape, y)?
            };
        }
        Ok((h, leaf_ids))
    }

    /// Copy gradients from the tape back into the parameters (accumulating
    /// onto whatever is already there — call [`Mlp::zero_grad`] first for a
    /// fresh step).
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
            if grad.len() != param.grad.len() {
                return shape_err(format!(
                    "grad length {} != param {} length {}",
                    grad.len(),
                    param.name,
                    param.grad.len()
                ));
            }
            for (dst, &src) in param.grad.iter_mut().zip(grad) {
                *dst += src;
            }
        }
        Ok(())
    }

    /// Inference helper: run a flat batch of inputs, return flat outputs.
    pub fn predict(&self, inputs: &[f32], batch: usize) -> Result<Vec<f32>> {
        if batch.checked_mul(self.input_dim) != Some(inputs.len()) {
            return shape_err(format!(
                "predict: {} values for batch {batch} x input_dim {}",
                inputs.len(),
                self.input_dim
            ));
        }
        let mut tape = Tape::new();
        let x = tape.leaf(inputs.to_vec(), vec![batch, self.input_dim])?;
        let (out, _) = self.forward(&mut tape, x)?;
        Ok(tape.data(out)?.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlp_forward_shape_and_param_count() {
        let mut rng = Rng::new(3);
        let model = Mlp::new(&[2, 8, 3], Activation::Relu, &mut rng).unwrap();
        // (2*8+8) + (8*3+3) = 24 + 27
        assert_eq!(model.param_count(), 51);
        let out = model.predict(&[0.5, -1.0, 2.0, 0.0], 2).unwrap();
        assert_eq!(out.len(), 2 * 3);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn mlp_rejects_bad_sizes() {
        let mut rng = Rng::new(3);
        assert!(Mlp::new(&[2], Activation::Relu, &mut rng).is_err());
        assert!(Mlp::new(&[2, 0, 1], Activation::Relu, &mut rng).is_err());
    }

    #[test]
    fn init_is_deterministic() {
        let a = Mlp::new(&[4, 8, 2], Activation::Tanh, &mut Rng::new(11)).unwrap();
        let b = Mlp::new(&[4, 8, 2], Activation::Tanh, &mut Rng::new(11)).unwrap();
        for (pa, pb) in a.params().iter().zip(b.params()) {
            assert_eq!(pa.data, pb.data);
        }
    }
}
