//! Training-loop helpers wiring the whole engine together:
//! forward -> loss -> backward -> collect grads -> optimizer step.

use crate::data::DataLoader;
use crate::error::Result;
use crate::nn::Mlp;
use crate::optim::Optimizer;
use crate::tape::Tape;

/// Train `model` for one epoch of classification (softmax cross-entropy).
/// Returns the sample-weighted mean loss over the epoch.
pub fn train_epoch_classification(
    model: &mut Mlp,
    loader: &mut DataLoader,
    optimizer: &mut dyn Optimizer,
) -> Result<f64> {
    let mut total_loss = 0.0f64;
    let mut total_samples = 0usize;
    for batch in loader.batches() {
        let mut tape = Tape::new();
        let x = tape.leaf(batch.x.clone(), vec![batch.batch, batch.input_dim])?;
        let (logits, leaf_ids) = model.forward(&mut tape, x)?;
        let loss = tape.softmax_cross_entropy(logits, &batch.labels)?;
        total_loss += tape.scalar(loss)? as f64 * batch.batch as f64;
        total_samples += batch.batch;

        tape.backward(loss)?;
        model.zero_grad();
        model.collect_grads(&tape, &leaf_ids)?;
        optimizer.step(model.params_mut());
    }
    Ok(total_loss / total_samples as f64)
}

/// Train `model` for one epoch of regression (MSE loss).
/// Returns the sample-weighted mean loss over the epoch.
pub fn train_epoch_regression(
    model: &mut Mlp,
    loader: &mut DataLoader,
    optimizer: &mut dyn Optimizer,
) -> Result<f64> {
    let mut total_loss = 0.0f64;
    let mut total_samples = 0usize;
    for batch in loader.batches() {
        let mut tape = Tape::new();
        let x = tape.leaf(batch.x.clone(), vec![batch.batch, batch.input_dim])?;
        let (pred, leaf_ids) = model.forward(&mut tape, x)?;
        let loss = tape.mse(pred, &batch.y)?;
        total_loss += tape.scalar(loss)? as f64 * batch.batch as f64;
        total_samples += batch.batch;

        tape.backward(loss)?;
        model.zero_grad();
        model.collect_grads(&tape, &leaf_ids)?;
        optimizer.step(model.params_mut());
    }
    Ok(total_loss / total_samples as f64)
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
