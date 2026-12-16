//! Gradient checks: analytic gradients from backpropagation vs numerical
//! gradients from central finite differences, for every core op.
//!
//! If an op's backward pass were wrong (sign, transpose, missing broadcast
//! reduction, ...), these tests would fail.

use mm_ai_train_engine::error::Result;
use mm_ai_train_engine::tape::{Tape, TensorId};

/// A scalar-loss function of several leaf tensors: given a tape and the leaf
/// ids (in the same order as the input data), build the graph and return the
/// scalar loss node.
type LossFn<'a> = &'a dyn Fn(&mut Tape, &[TensorId]) -> Result<TensorId>;

fn check(name: &str, inputs: &[(Vec<f32>, Vec<usize>)], loss_fn: LossFn) {
    // Analytic gradients.
    let mut tape = Tape::new();
    let mut ids = Vec::new();
    for (data, shape) in inputs {
        ids.push(tape.leaf(data.clone(), shape.clone()).unwrap());
    }
    let loss = loss_fn(&mut tape, &ids).unwrap();
    tape.backward(loss).unwrap();
    let analytic: Vec<Vec<f32>> = ids
        .iter()
        .map(|&id| tape.grad(id).unwrap().to_vec())
        .collect();

    // Numerical gradients (central difference).
    let eps = 1e-3f32;
    for (which, (data, shape)) in inputs.iter().enumerate() {
        for i in 0..data.len() {
            let eval = |delta: f32| -> f32 {
                let mut tape = Tape::new();
                let mut ids = Vec::new();
                for (j, (d, s)) in inputs.iter().enumerate() {
                    let mut d = d.clone();
                    if j == which {
                        d[i] += delta;
                    }
                    ids.push(tape.leaf(d, s.clone()).unwrap());
                }
                let loss = loss_fn(&mut tape, &ids).unwrap();
                tape.scalar(loss).unwrap()
            };
            let numeric = (eval(eps) - eval(-eps)) / (2.0 * eps);
            let exact = analytic[which][i];
            let tol = 1e-2 + 1e-2 * exact.abs();
            assert!(
                (numeric - exact).abs() <= tol,
                "{name}: input {which} element {i}: analytic {exact}, numeric {numeric}"
            );
            let _ = shape;
        }
    }
}

#[test]
fn gradcheck_matmul() {
    // loss = sum((A @ B) * C), grads wrt A and B (C fixed weight matrix).
    let a = (vec![0.5, -1.0, 2.0, 0.3, 1.5, -0.7], vec![2, 3]);
    let b = (vec![1.0, -0.5, 0.2, 2.0, -1.0, 0.4], vec![3, 2]);
    check("matmul", &[a, b], &|tape, ids| {
        let c = tape.leaf(vec![1.0, -2.0, 0.5, 3.0], vec![2, 2])?;
        let ab = tape.matmul(ids[0], ids[1])?;
        let weighted = tape.mul(ab, c)?;
        tape.sum(weighted)
    });
}

#[test]
fn gradcheck_add_bias_broadcast() {
    // loss = mean((X + bias) * W): bias grad must sum over batch rows.
    let x = (
        vec![
            1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.0, 1.5, -0.5, 2.5, -3.0, 1.0,
        ],
        vec![3, 4],
    );
    let bias = (vec![0.3, -0.7, 1.2, 0.1], vec![4]);
    check("add-broadcast", &[x, bias], &|tape, ids| {
        let w = tape.leaf(
            vec![
                1.0, 0.5, -1.0, 2.0, -0.5, 1.5, 0.0, 1.0, 2.0, -1.0, 0.5, -2.0,
            ],
            vec![3, 4],
        )?;
        let y = tape.add(ids[0], ids[1])?;
        let weighted = tape.mul(y, w)?;
        tape.mean(weighted)
    });
}

#[test]
fn gradcheck_sub_and_scale() {
    let a = (vec![1.0, -2.0, 3.0, 0.5], vec![2, 2]);
    let b = (vec![0.5, 1.0, -1.0, 2.0], vec![2, 2]);
    check("sub-scale", &[a, b], &|tape, ids| {
        let d = tape.sub(ids[0], ids[1])?;
        let s = tape.scale(d, -2.5)?;
        let sq = tape.mul(s, s)?;
        tape.sum(sq)
    });
}

#[test]
fn gradcheck_mul() {
    let a = (vec![1.5, -2.0, 0.3, 4.0], vec![2, 2]);
    let b = (vec![-0.5, 2.0, 3.0, -1.0], vec![2, 2]);
    check("mul", &[a, b], &|tape, ids| {
        let m = tape.mul(ids[0], ids[1])?;
        let w = tape.leaf(vec![1.0, -1.0, 2.0, 0.5], vec![2, 2])?;
        let weighted = tape.mul(m, w)?;
        tape.sum(weighted)
    });
}

#[test]
fn gradcheck_relu() {
    // Inputs kept away from 0 (relu kink) so finite differences are valid.
    let x = (vec![-1.5, 2.0, 0.7, -0.3, 3.0, -2.5], vec![2, 3]);
    check("relu", &[x], &|tape, ids| {
        let r = tape.relu(ids[0])?;
        let w = tape.leaf(vec![1.0, -2.0, 0.5, 3.0, -1.0, 2.0], vec![2, 3])?;
        let weighted = tape.mul(r, w)?;
        tape.sum(weighted)
    });
}

#[test]
fn gradcheck_tanh_sigmoid_transpose() {
    let x = (vec![0.5, -1.0, 2.0, -0.3, 1.0, 0.8], vec![2, 3]);
    check("tanh-sigmoid-transpose", &[x], &|tape, ids| {
        let t = tape.tanh(ids[0])?;
        let s = tape.sigmoid(ids[0])?;
        let m = tape.mul(t, s)?;
        let tr = tape.transpose(m)?; // [3, 2]
        let w = tape.leaf(vec![1.0, -1.0, 0.5, 2.0, -2.0, 1.0], vec![3, 2])?;
        let weighted = tape.mul(tr, w)?;
        tape.mean(weighted)
    });
}

#[test]
fn gradcheck_mse() {
    let pred = (vec![0.2, 1.5, -0.5, 2.0], vec![2, 2]);
    check("mse", &[pred], &|tape, ids| {
        tape.mse(ids[0], &[0.0, 1.0, 1.0, 0.0])
    });
}

#[test]
fn gradcheck_softmax_cross_entropy() {
    let logits = (
        vec![
            1.0, -0.5, 2.0, 0.3, //
            -1.0, 0.5, 0.0, 1.5, //
            2.5, -2.0, 1.0, -0.7,
        ],
        vec![3, 4],
    );
    check("cross-entropy", &[logits], &|tape, ids| {
        tape.softmax_cross_entropy(ids[0], &[2, 3, 0])
    });
}

#[test]
fn gradcheck_full_mlp_layer() {
    // One Linear + relu + Linear + cross-entropy, grads wrt all params.
    // This is the exact graph shape training uses.
    let x_data = vec![0.5, -1.0, 2.0, 0.0, -0.5, 1.5]; // [3, 2]
    let w1 = (vec![0.3, -0.8, 1.2, 0.5, -1.0, 0.7, 0.9, -0.4], vec![2, 4]);
    let b1 = (vec![0.1, -0.2, 0.0, 0.3], vec![4]);
    let w2 = (
        vec![
            0.6, -0.9, 0.2, 1.1, -0.5, 0.8, -1.3, 0.4, 0.7, -0.6, 1.0, -0.2,
        ],
        vec![4, 3],
    );
    let b2 = (vec![0.0, 0.1, -0.1], vec![3]);
    check("mlp", &[w1, b1, w2, b2], &move |tape, ids| {
        let x = tape.leaf(x_data.clone(), vec![3, 2])?;
        let h = tape.matmul(x, ids[0])?;
        let h = tape.add(h, ids[1])?;
        let h = tape.relu(h)?;
        let logits = tape.matmul(h, ids[2])?;
        let logits = tape.add(logits, ids[3])?;
        tape.softmax_cross_entropy(logits, &[0, 2, 1])
    });
}
