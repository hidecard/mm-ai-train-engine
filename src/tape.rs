//! Tensor core + reverse-mode automatic differentiation (backpropagation).
//!
//! Design: an arena "tape". Every tensor created during a forward pass is a
//! node in [`Tape`]; a tensor handle is just its node id ([`TensorId`]).
//! Each node stores its forward `data`, its `shape`, its accumulated `grad`,
//! and the operation that produced it. Because parents are always created
//! before their children, node ids are already in topological order, so
//! [`Tape::backward`] is a single reverse sweep propagating gradients
//! op-by-op (the chain rule).
//!
//! A fresh tape is built for every training step. Model parameters live
//! outside the tape (see `nn::Param`); each forward pass copies them in as
//! leaf nodes, and after `backward` their gradients are copied back out.
//! That keeps parameter lifetime independent of any single graph.
//!
//! All tensors are dense, row-major, `f32`, CPU. Ops are 2D-focused
//! (matrices and row vectors), which covers MLP-style models in v0.1.
//! Every op returns [`Result`] — shape errors are values, not panics.

use crate::error::{shape_err, Error, Result};

/// Handle to a tensor node on a [`Tape`].
pub type TensorId = usize;

#[derive(Debug, Clone)]
enum Op {
    Leaf,
    Add(TensorId, TensorId),
    Sub(TensorId, TensorId),
    Mul(TensorId, TensorId),
    MatMul(TensorId, TensorId),
    Transpose(TensorId),
    Relu(TensorId),
    Tanh(TensorId),
    Sigmoid(TensorId),
    SumAll(TensorId),
    MeanAll(TensorId),
    Scale(TensorId, f32),
    Mse {
        pred: TensorId,
        target: Vec<f32>,
    },
    SoftmaxCrossEntropy {
        logits: TensorId,
        labels: Vec<usize>,
    },
}

#[derive(Debug, Clone)]
struct Node {
    data: Vec<f32>,
    shape: Vec<usize>,
    grad: Vec<f32>,
    op: Op,
}

/// Arena holding every tensor of one forward/backward pass.
#[derive(Debug, Default)]
pub struct Tape {
    nodes: Vec<Node>,
}

fn numel(shape: &[usize]) -> Result<usize> {
    let mut n = 1usize;
    for &d in shape {
        if d == 0 {
            return shape_err(format!("zero dimension in shape {shape:?}"));
        }
        n = n
            .checked_mul(d)
            .ok_or_else(|| Error::ShapeMismatch(format!("shape {shape:?} too large")))?;
    }
    Ok(n)
}

impl Tape {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    /// Number of tensor nodes recorded so far.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    fn push(&mut self, data: Vec<f32>, shape: Vec<usize>, op: Op) -> TensorId {
        let grad = vec![0.0; data.len()];
        self.nodes.push(Node {
            data,
            shape,
            grad,
            op,
        });
        self.nodes.len() - 1
    }

    fn node(&self, id: TensorId) -> Result<&Node> {
        self.nodes.get(id).ok_or(Error::InvalidNode(id))
    }

    /// Create a leaf tensor (input data or a model parameter copy).
    pub fn leaf(&mut self, data: Vec<f32>, shape: Vec<usize>) -> Result<TensorId> {
        let expected = numel(&shape)?;
        if data.len() != expected {
            return shape_err(format!(
                "data length {} does not match shape {shape:?} ({expected} elements)",
                data.len()
            ));
        }
        Ok(self.push(data, shape, Op::Leaf))
    }

    /// Leaf tensor filled with zeros.
    pub fn zeros(&mut self, shape: Vec<usize>) -> Result<TensorId> {
        let n = numel(&shape)?;
        Ok(self.push(vec![0.0; n], shape, Op::Leaf))
    }

    /// Forward values of a tensor.
    pub fn data(&self, id: TensorId) -> Result<&[f32]> {
        Ok(&self.node(id)?.data)
    }

    /// Shape of a tensor.
    pub fn shape(&self, id: TensorId) -> Result<&[usize]> {
        Ok(&self.node(id)?.shape)
    }

    /// Accumulated gradient of a tensor (meaningful after [`Tape::backward`]).
    pub fn grad(&self, id: TensorId) -> Result<&[f32]> {
        Ok(&self.node(id)?.grad)
    }

    /// Value of a single-element tensor (e.g. a loss).
    pub fn scalar(&self, id: TensorId) -> Result<f32> {
        let node = self.node(id)?;
        if node.data.len() != 1 {
            return shape_err(format!(
                "expected scalar tensor, got shape {:?}",
                node.shape
            ));
        }
        Ok(node.data[0])
    }

    // ------------------------------------------------------------------ ops

    /// Elementwise add. Shapes must match, except a row vector `[n]` may be
    /// added to a matrix `[batch, n]` (bias broadcasting), on either side.
    pub fn add(&mut self, a: TensorId, b: TensorId) -> Result<TensorId> {
        self.add_sub(a, b, 1.0, true)
    }

    /// Elementwise subtract, with the same broadcasting rule as [`Tape::add`].
    pub fn sub(&mut self, a: TensorId, b: TensorId) -> Result<TensorId> {
        self.add_sub(a, b, -1.0, false)
    }

    fn add_sub(&mut self, a: TensorId, b: TensorId, sign: f32, is_add: bool) -> Result<TensorId> {
        let (a_data, a_shape) = {
            let n = self.node(a)?;
            (n.data.clone(), n.shape.clone())
        };
        let (b_data, b_shape) = {
            let n = self.node(b)?;
            (n.data.clone(), n.shape.clone())
        };
        let (data, shape) = broadcast_add_sub(&a_data, &a_shape, &b_data, &b_shape, sign)?;
        let op = if is_add { Op::Add(a, b) } else { Op::Sub(a, b) };
        Ok(self.push(data, shape, op))
    }

    /// Elementwise multiply. Shapes must match exactly.
    pub fn mul(&mut self, a: TensorId, b: TensorId) -> Result<TensorId> {
        let (a_data, a_shape) = {
            let n = self.node(a)?;
            (n.data.clone(), n.shape.clone())
        };
        let (b_data, b_shape) = {
            let n = self.node(b)?;
            (n.data.clone(), n.shape.clone())
        };
        if a_shape != b_shape {
            return shape_err(format!("mul: {a_shape:?} vs {b_shape:?}"));
        }
        let data: Vec<f32> = a_data.iter().zip(&b_data).map(|(x, y)| x * y).collect();
        Ok(self.push(data, a_shape, Op::Mul(a, b)))
    }

    /// Matrix multiply `[m, k] @ [k, n] -> [m, n]`. Both operands must be 2D.
    pub fn matmul(&mut self, a: TensorId, b: TensorId) -> Result<TensorId> {
        let (a_data, a_shape) = {
            let n = self.node(a)?;
            (n.data.clone(), n.shape.clone())
        };
        let (b_data, b_shape) = {
            let n = self.node(b)?;
            (n.data.clone(), n.shape.clone())
        };
        if a_shape.len() != 2 || b_shape.len() != 2 {
            return shape_err(format!(
                "matmul needs 2D operands, got {a_shape:?} and {b_shape:?}"
            ));
        }
        let (m, k) = (a_shape[0], a_shape[1]);
        let (k2, n) = (b_shape[0], b_shape[1]);
        if k != k2 {
            return shape_err(format!(
                "matmul inner dims differ: {a_shape:?} @ {b_shape:?}"
            ));
        }
        let mut data = vec![0.0f32; m * n];
        for i in 0..m {
            for p in 0..k {
                let a_ip = a_data[i * k + p];
                if a_ip == 0.0 {
                    continue;
                }
                for j in 0..n {
                    data[i * n + j] += a_ip * b_data[p * n + j];
                }
            }
        }
        Ok(self.push(data, vec![m, n], Op::MatMul(a, b)))
    }

    /// Transpose a 2D tensor `[m, n] -> [n, m]`.
    pub fn transpose(&mut self, a: TensorId) -> Result<TensorId> {
        let (a_data, a_shape) = {
            let n = self.node(a)?;
            (n.data.clone(), n.shape.clone())
        };
        if a_shape.len() != 2 {
            return shape_err(format!("transpose needs 2D, got {a_shape:?}"));
        }
        let (m, n) = (a_shape[0], a_shape[1]);
        let mut data = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                data[j * m + i] = a_data[i * n + j];
            }
        }
        Ok(self.push(data, vec![n, m], Op::Transpose(a)))
    }

    fn unary(
        &mut self,
        a: TensorId,
        f: impl Fn(f32) -> f32,
        make_op: impl Fn(TensorId) -> Op,
    ) -> Result<TensorId> {
        let (a_data, a_shape) = {
            let n = self.node(a)?;
            (n.data.clone(), n.shape.clone())
        };
        let data: Vec<f32> = a_data.iter().map(|&x| f(x)).collect();
        Ok(self.push(data, a_shape, make_op(a)))
    }

    /// Rectified linear unit: `max(0, x)`.
    pub fn relu(&mut self, a: TensorId) -> Result<TensorId> {
        self.unary(a, |x| x.max(0.0), Op::Relu)
    }

    /// Hyperbolic tangent.
    pub fn tanh(&mut self, a: TensorId) -> Result<TensorId> {
        self.unary(a, |x| x.tanh(), Op::Tanh)
    }

    /// Logistic sigmoid `1 / (1 + e^-x)`.
    pub fn sigmoid(&mut self, a: TensorId) -> Result<TensorId> {
        self.unary(a, |x| 1.0 / (1.0 + (-x).exp()), Op::Sigmoid)
    }

    /// Multiply every element by a constant.
    pub fn scale(&mut self, a: TensorId, factor: f32) -> Result<TensorId> {
        self.unary(a, |x| x * factor, |id| Op::Scale(id, factor))
    }

    /// Sum of all elements -> scalar `[1]`.
    pub fn sum(&mut self, a: TensorId) -> Result<TensorId> {
        let total: f32 = self.node(a)?.data.iter().sum();
        Ok(self.push(vec![total], vec![1], Op::SumAll(a)))
    }

    /// Mean of all elements -> scalar `[1]`.
    pub fn mean(&mut self, a: TensorId) -> Result<TensorId> {
        let node = self.node(a)?;
        let mean = node.data.iter().sum::<f32>() / node.data.len() as f32;
        Ok(self.push(vec![mean], vec![1], Op::MeanAll(a)))
    }

    // --------------------------------------------------------------- losses

    /// Mean squared error between `pred` and a flat target slice of the same
    /// length. Returns a scalar.
    pub fn mse(&mut self, pred: TensorId, target: &[f32]) -> Result<TensorId> {
        let node = self.node(pred)?;
        if node.data.len() != target.len() {
            return shape_err(format!(
                "mse: pred has {} elements, target has {}",
                node.data.len(),
                target.len()
            ));
        }
        let loss = node
            .data
            .iter()
            .zip(target)
            .map(|(p, t)| (p - t) * (p - t))
            .sum::<f32>()
            / target.len() as f32;
        Ok(self.push(
            vec![loss],
            vec![1],
            Op::Mse {
                pred,
                target: target.to_vec(),
            },
        ))
    }

    /// Softmax cross-entropy for classification.
    ///
    /// `logits` is `[batch, num_classes]`, `labels[i]` is the true class of
    /// row `i`. Numerically stable (per-row max subtraction). The loss is
    /// averaged over the batch. Returns a scalar.
    pub fn softmax_cross_entropy(
        &mut self,
        logits: TensorId,
        labels: &[usize],
    ) -> Result<TensorId> {
        let node = self.node(logits)?;
        if node.shape.len() != 2 {
            return shape_err(format!(
                "cross-entropy needs logits [batch, classes], got {:?}",
                node.shape
            ));
        }
        let (batch, classes) = (node.shape[0], node.shape[1]);
        if labels.len() != batch {
            return shape_err(format!(
                "cross-entropy: {batch} logit rows but {} labels",
                labels.len()
            ));
        }
        for &label in labels {
            if label >= classes {
                return Err(Error::InvalidLabel {
                    label,
                    num_classes: classes,
                });
            }
        }
        let mut total = 0.0f32;
        for i in 0..batch {
            let row = &node.data[i * classes..(i + 1) * classes];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = row.iter().map(|&x| (x - max).exp()).sum();
            // -log softmax(label) = log(sum(exp(x - max))) - (x_label - max)
            total += sum_exp.ln() - (row[labels[i]] - max);
        }
        let loss = total / batch as f32;
        Ok(self.push(
            vec![loss],
            vec![1],
            Op::SoftmaxCrossEntropy {
                logits,
                labels: labels.to_vec(),
            },
        ))
    }

    // ------------------------------------------------------------- backward

    /// Run backpropagation from `output`, seeding `d(output)/d(output) = 1`
    /// for every element (so `output` is normally a scalar loss).
    ///
    /// Gradients accumulate into each node's `grad`; read them afterwards
    /// with [`Tape::grad`]. Calling `backward` twice accumulates twice.
    pub fn backward(&mut self, output: TensorId) -> Result<()> {
        let out_len = self.node(output)?.data.len();
        for g in &mut self.nodes[output].grad {
            *g += 1.0;
        }
        debug_assert_eq!(out_len, self.nodes[output].grad.len());

        // Parents always have smaller ids than children, so reverse id
        // order is a valid reverse topological order.
        for id in (0..=output).rev() {
            let upstream = self.nodes[id].grad.clone();
            if upstream.iter().all(|&g| g == 0.0) {
                continue;
            }
            let op = self.nodes[id].op.clone();
            match op {
                Op::Leaf => {}
                Op::Add(a, b) => {
                    self.accumulate_broadcast(a, &upstream, 1.0);
                    self.accumulate_broadcast(b, &upstream, 1.0);
                }
                Op::Sub(a, b) => {
                    self.accumulate_broadcast(a, &upstream, 1.0);
                    self.accumulate_broadcast(b, &upstream, -1.0);
                }
                Op::Mul(a, b) => {
                    let a_data = self.nodes[a].data.clone();
                    let b_data = self.nodes[b].data.clone();
                    for i in 0..upstream.len() {
                        self.nodes[a].grad[i] += upstream[i] * b_data[i];
                        self.nodes[b].grad[i] += upstream[i] * a_data[i];
                    }
                }
                Op::MatMul(a, b) => {
                    let a_shape = self.nodes[a].shape.clone();
                    let b_shape = self.nodes[b].shape.clone();
                    let a_data = self.nodes[a].data.clone();
                    let b_data = self.nodes[b].data.clone();
                    let (m, k) = (a_shape[0], a_shape[1]);
                    let n = b_shape[1];
                    // dA = dOut @ B^T   [m,n] @ [n,k] -> [m,k]
                    for i in 0..m {
                        for p in 0..k {
                            let mut acc = 0.0f32;
                            for j in 0..n {
                                acc += upstream[i * n + j] * b_data[p * n + j];
                            }
                            self.nodes[a].grad[i * k + p] += acc;
                        }
                    }
                    // dB = A^T @ dOut   [k,m] @ [m,n] -> [k,n]
                    for p in 0..k {
                        for j in 0..n {
                            let mut acc = 0.0f32;
                            for i in 0..m {
                                acc += a_data[i * k + p] * upstream[i * n + j];
                            }
                            self.nodes[b].grad[p * n + j] += acc;
                        }
                    }
                }
                Op::Transpose(a) => {
                    let a_shape = self.nodes[a].shape.clone();
                    let (m, n) = (a_shape[0], a_shape[1]);
                    for i in 0..m {
                        for j in 0..n {
                            self.nodes[a].grad[i * n + j] += upstream[j * m + i];
                        }
                    }
                }
                Op::Relu(a) => {
                    let a_data = self.nodes[a].data.clone();
                    for i in 0..upstream.len() {
                        if a_data[i] > 0.0 {
                            self.nodes[a].grad[i] += upstream[i];
                        }
                    }
                }
                Op::Tanh(a) => {
                    let out_data = self.nodes[id].data.clone();
                    for i in 0..upstream.len() {
                        let y = out_data[i];
                        self.nodes[a].grad[i] += upstream[i] * (1.0 - y * y);
                    }
                }
                Op::Sigmoid(a) => {
                    let out_data = self.nodes[id].data.clone();
                    for i in 0..upstream.len() {
                        let y = out_data[i];
                        self.nodes[a].grad[i] += upstream[i] * y * (1.0 - y);
                    }
                }
                Op::SumAll(a) => {
                    for g in &mut self.nodes[a].grad {
                        *g += upstream[0];
                    }
                }
                Op::MeanAll(a) => {
                    let count = self.nodes[a].data.len() as f32;
                    for g in &mut self.nodes[a].grad {
                        *g += upstream[0] / count;
                    }
                }
                Op::Scale(a, factor) => {
                    for i in 0..upstream.len() {
                        self.nodes[a].grad[i] += upstream[i] * factor;
                    }
                }
                Op::Mse { pred, target } => {
                    let pred_data = self.nodes[pred].data.clone();
                    let count = target.len() as f32;
                    for i in 0..target.len() {
                        self.nodes[pred].grad[i] +=
                            upstream[0] * 2.0 * (pred_data[i] - target[i]) / count;
                    }
                }
                Op::SoftmaxCrossEntropy { logits, labels } => {
                    let shape = self.nodes[logits].shape.clone();
                    let (batch, classes) = (shape[0], shape[1]);
                    let logits_data = self.nodes[logits].data.clone();
                    for i in 0..batch {
                        let row = &logits_data[i * classes..(i + 1) * classes];
                        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let sum_exp: f32 = row.iter().map(|&x| (x - max).exp()).sum();
                        for j in 0..classes {
                            let p = (row[j] - max).exp() / sum_exp;
                            let target = if j == labels[i] { 1.0 } else { 0.0 };
                            self.nodes[logits].grad[i * classes + j] +=
                                upstream[0] * (p - target) / batch as f32;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Add `sign * upstream` into node `id`'s grad, reducing over rows when
    /// `id` is a broadcast row vector `[n]` and upstream is `[batch, n]`.
    fn accumulate_broadcast(&mut self, id: TensorId, upstream: &[f32], sign: f32) {
        let shape = self.nodes[id].shape.clone();
        if shape.len() == 1 && upstream.len() > shape[0] {
            let n = shape[0];
            let batch = upstream.len() / n;
            for i in 0..batch {
                for j in 0..n {
                    self.nodes[id].grad[j] += sign * upstream[i * n + j];
                }
            }
        } else {
            for i in 0..upstream.len() {
                self.nodes[id].grad[i] += sign * upstream[i];
            }
        }
    }
}

fn broadcast_add_sub(
    a: &[f32],
    a_shape: &[usize],
    b: &[f32],
    b_shape: &[usize],
    sign: f32,
) -> Result<(Vec<f32>, Vec<usize>)> {
    if a_shape == b_shape {
        let data = a.iter().zip(b).map(|(x, y)| x + sign * y).collect();
        return Ok((data, a_shape.to_vec()));
    }
    // [batch, n] +/- [n]
    if a_shape.len() == 2 && b_shape.len() == 1 && a_shape[1] == b_shape[0] {
        let (batch, n) = (a_shape[0], a_shape[1]);
        let mut data = vec![0.0f32; batch * n];
        for i in 0..batch {
            for j in 0..n {
                data[i * n + j] = a[i * n + j] + sign * b[j];
            }
        }
        return Ok((data, a_shape.to_vec()));
    }
    // [n] +/- [batch, n]  (only meaningful for add, but defined for sub too:
    // result[i][j] = a[j] + sign * b[i][j])
    if a_shape.len() == 1 && b_shape.len() == 2 && a_shape[0] == b_shape[1] {
        let (batch, n) = (b_shape[0], b_shape[1]);
        let mut data = vec![0.0f32; batch * n];
        for i in 0..batch {
            for j in 0..n {
                data[i * n + j] = a[j] + sign * b[i * n + j];
            }
        }
        return Ok((data, b_shape.to_vec()));
    }
    shape_err(format!(
        "add/sub shapes {a_shape:?} and {b_shape:?} are not broadcast-compatible"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_forward() {
        let mut t = Tape::new();
        let a = t.leaf(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let b = t.leaf(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]).unwrap();
        let c = t.matmul(a, b).unwrap();
        assert_eq!(t.data(c).unwrap(), &[19.0, 22.0, 43.0, 50.0]);
        assert_eq!(t.shape(c).unwrap(), &[2, 2]);
    }

    #[test]
    fn add_bias_broadcast_forward_and_grad() {
        let mut t = Tape::new();
        let x = t
            .leaf(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2])
            .unwrap();
        let bias = t.leaf(vec![10.0, 100.0], vec![2]).unwrap();
        let y = t.add(x, bias).unwrap();
        assert_eq!(t.data(y).unwrap(), &[11.0, 102.0, 13.0, 104.0, 15.0, 106.0]);
        let loss = t.sum(y).unwrap();
        t.backward(loss).unwrap();
        // d loss / d bias[j] = batch size = 3 for each j.
        assert_eq!(t.grad(bias).unwrap(), &[3.0, 3.0]);
        assert_eq!(t.grad(x).unwrap(), &[1.0; 6]);
    }

    #[test]
    fn reused_node_accumulates_grad() {
        // loss = sum(x * x)  =>  d loss / d x = 2x
        let mut t = Tape::new();
        let x = t.leaf(vec![3.0, -2.0], vec![2]).unwrap();
        let sq = t.mul(x, x).unwrap();
        let loss = t.sum(sq).unwrap();
        t.backward(loss).unwrap();
        assert_eq!(t.grad(x).unwrap(), &[6.0, -4.0]);
    }

    #[test]
    fn shape_errors_are_values_not_panics() {
        let mut t = Tape::new();
        let a = t.leaf(vec![1.0, 2.0], vec![2]).unwrap();
        let b = t.leaf(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
        assert!(t.add(a, b).is_err());
        assert!(t.mul(a, b).is_err());
        assert!(t.matmul(a, b).is_err()); // not 2D
        assert!(t.leaf(vec![1.0], vec![2, 2]).is_err()); // length mismatch
        assert!(t.data(999).is_err());
        let logits = t.leaf(vec![0.0; 6], vec![2, 3]).unwrap();
        assert!(t.softmax_cross_entropy(logits, &[0, 3]).is_err()); // label OOB
        assert!(t.softmax_cross_entropy(logits, &[0]).is_err()); // wrong count
    }

    #[test]
    fn cross_entropy_uniform_logits_is_ln_classes() {
        let mut t = Tape::new();
        let logits = t.leaf(vec![0.0; 8], vec![2, 4]).unwrap();
        let loss = t.softmax_cross_entropy(logits, &[1, 3]).unwrap();
        let v = t.scalar(loss).unwrap();
        assert!((v - 4.0f32.ln()).abs() < 1e-6, "{v}");
    }

    #[test]
    fn cross_entropy_is_numerically_stable_for_large_logits() {
        let mut t = Tape::new();
        let logits = t.leaf(vec![1000.0, 1001.0, 999.0], vec![1, 3]).unwrap();
        let loss = t.softmax_cross_entropy(logits, &[1]).unwrap();
        let v = t.scalar(loss).unwrap();
        assert!(v.is_finite() && v > 0.0, "{v}");
        t.backward(loss).unwrap();
        assert!(t.grad(logits).unwrap().iter().all(|g| g.is_finite()));
    }
}
