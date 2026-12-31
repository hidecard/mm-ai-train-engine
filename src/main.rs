//! Demo binary (`cargo run --release`):
//!
//! 1. Train an MLP on XOR (regression, MSE) until predictions are correct.
//! 2. Save a checkpoint, reload it into a fresh model, verify identical
//!    predictions.
//! 3. Train an MLP on a synthetic 3-class Gaussian-blob problem
//!    (classification, softmax cross-entropy) with shuffled mini-batches.
//!
//! Everything is seeded, so the output is reproducible.

use mm_ai_train_engine::checkpoint::{load_params, save_params};
use mm_ai_train_engine::data::{DataLoader, Dataset};
use mm_ai_train_engine::formats::classification_from_csv_str;
use mm_ai_train_engine::nn::{Activation, Mlp};
use mm_ai_train_engine::optim::AdamW;
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::train::{accuracy, train_epoch_classification, train_epoch_regression};

fn main() {
    println!(
        "=== mm-ai-train-engine v{} demo (std-only, from scratch) ===\n",
        env!("CARGO_PKG_VERSION")
    );
    xor_demo();
    println!();
    classification_demo();
    println!();
    csv_demo();
}

fn xor_demo() {
    println!("--- 1. XOR with MLP [2, 16, 1] (tanh, AdamW, MSE) ---");
    let inputs = vec![
        vec![0.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 0.0],
        vec![1.0, 1.0],
    ];
    let targets = vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]];
    let dataset = Dataset::regression(inputs, targets).unwrap();
    let mut loader = DataLoader::new(dataset, 4, false, 42).unwrap();
    let mut model = Mlp::new(&[2, 16, 1], Activation::Tanh, &mut Rng::new(42)).unwrap();
    println!("parameters: {}", model.param_count());
    let mut optimizer = AdamW::new(0.05);

    let epochs = 200;
    let mut first_loss = None;
    let mut last_loss = 0.0;
    for epoch in 1..=epochs {
        last_loss = train_epoch_regression(&mut model, &mut loader, &mut optimizer).unwrap();
        if first_loss.is_none() {
            first_loss = Some(last_loss);
        }
        if epoch == 1 || epoch % 25 == 0 {
            println!("epoch {epoch:4}  loss {last_loss:.3e}");
        }
    }
    println!("loss: {:.6} -> {:.3e}", first_loss.unwrap(), last_loss);

    let flat = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
    let expected = [0.0, 1.0, 1.0, 0.0];
    let preds = model.predict(&flat, 4).unwrap();
    let mut all_correct = true;
    for i in 0..4 {
        let class = if preds[i] > 0.5 { 1 } else { 0 };
        let ok = class == expected[i] as i32;
        all_correct &= ok;
        println!(
            "  input [{:.0}, {:.0}]  pred {:.6}  class {class}  expected {:.0}  {}",
            flat[2 * i],
            flat[2 * i + 1],
            preds[i],
            expected[i],
            if ok { "OK" } else { "WRONG" }
        );
    }
    assert!(all_correct, "XOR predictions must all be correct");
    assert!(
        last_loss < 0.01,
        "XOR final loss {last_loss} not low enough"
    );

    // Checkpoint round-trip into a differently-seeded fresh model.
    let path = std::env::temp_dir().join("mm-ai-train-engine-xor.ckpt");
    save_params(&path, model.params()).unwrap();
    let mut restored = Mlp::new(&[2, 16, 1], Activation::Tanh, &mut Rng::new(12345)).unwrap();
    load_params(&path, restored.params_mut()).unwrap();
    let restored_preds = restored.predict(&flat, 4).unwrap();
    assert_eq!(preds, restored_preds);
    println!(
        "checkpoint: saved to {}, reloaded, predictions identical: OK",
        path.display()
    );
    let _ = std::fs::remove_file(&path);
}

fn classification_demo() {
    println!("--- 2. Synthetic 3-class blobs, MLP [2, 32, 3] (relu, AdamW, cross-entropy) ---");
    // Three Gaussian blobs, generated with the engine's own seeded RNG.
    let centers = [(-2.0, -2.0), (2.0, -1.0), (0.0, 2.5)];
    let per_class = 100;
    let mut rng = Rng::new(2026);
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for (class, &(cx, cy)) in centers.iter().enumerate() {
        for _ in 0..per_class {
            inputs.push(vec![rng.normal_with(cx, 0.6), rng.normal_with(cy, 0.6)]);
            labels.push(class);
        }
    }
    let flat_inputs: Vec<f32> = inputs.iter().flatten().copied().collect();
    let dataset = Dataset::classification(inputs, labels.clone()).unwrap();
    let mut loader = DataLoader::new(dataset, 32, true, 7).unwrap();
    let mut model = Mlp::new(&[2, 32, 3], Activation::Relu, &mut Rng::new(7)).unwrap();
    println!(
        "samples: {}, parameters: {}",
        per_class * 3,
        model.param_count()
    );
    let mut optimizer = AdamW::new(0.01).with_weight_decay(1e-4);

    let epochs = 60;
    let mut first_loss = None;
    let mut last_loss = 0.0;
    for epoch in 1..=epochs {
        last_loss = train_epoch_classification(&mut model, &mut loader, &mut optimizer).unwrap();
        if first_loss.is_none() {
            first_loss = Some(last_loss);
        }
        if epoch == 1 || epoch % 10 == 0 {
            let acc = accuracy(&model, &flat_inputs, &labels).unwrap();
            println!(
                "epoch {epoch:3}  loss {last_loss:.6}  train accuracy {:.1}%",
                acc * 100.0
            );
        }
    }
    let acc = accuracy(&model, &flat_inputs, &labels).unwrap();
    println!(
        "loss: {:.6} -> {:.6}, final train accuracy {:.1}%",
        first_loss.unwrap(),
        last_loss,
        acc * 100.0
    );
    assert!(
        last_loss < first_loss.unwrap() / 5.0,
        "loss did not drop enough"
    );
    assert!(acc > 0.95, "accuracy {acc} too low");
}

fn csv_demo() {
    println!("--- 3. Train from CSV text (own parser, columns x1/x2 -> label) ---");
    // In a real project this text comes from a file:
    // formats::classification_from_csv("data.csv", &["x1", "x2"], "label")
    let mut rng = Rng::new(31);
    let mut csv = String::from("x1,x2,label\n");
    for (class, (cx, cy)) in [(-2.0f32, -2.0f32), (2.0, 2.0)].iter().enumerate() {
        for _ in 0..50 {
            csv.push_str(&format!(
                "{},{},{}\n",
                rng.normal_with(*cx, 0.5),
                rng.normal_with(*cy, 0.5),
                class
            ));
        }
    }
    let dataset = classification_from_csv_str(&csv, &["x1", "x2"], "label").unwrap();
    println!("loaded {} rows from CSV", dataset.len());
    let mut loader = DataLoader::new(dataset, 16, true, 3).unwrap();
    let mut model = Mlp::new(&[2, 16, 2], Activation::Relu, &mut Rng::new(3)).unwrap();
    let mut optimizer = AdamW::new(0.01);
    let mut first_loss = None;
    let mut last_loss = 0.0;
    for epoch in 1..=30 {
        last_loss = train_epoch_classification(&mut model, &mut loader, &mut optimizer).unwrap();
        if first_loss.is_none() {
            first_loss = Some(last_loss);
        }
        if epoch == 1 || epoch % 10 == 0 {
            println!("epoch {epoch:3}  loss {last_loss:.6}");
        }
    }
    println!(
        "csv training loss: {:.6} -> {:.6}",
        first_loss.unwrap(),
        last_loss
    );
    assert!(last_loss < first_loss.unwrap() / 5.0);
}
