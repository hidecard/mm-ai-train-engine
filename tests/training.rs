//! End-to-end training tests: the engine must actually learn.

use mm_ai_train_engine::checkpoint::{load_params, save_params};
use mm_ai_train_engine::data::{DataLoader, Dataset};
use mm_ai_train_engine::nn::{Activation, Mlp};
use mm_ai_train_engine::optim::{AdamW, Sgd};
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::train::{accuracy, train_epoch_classification, train_epoch_regression};

#[test]
fn learns_xor() {
    let dataset = Dataset::regression(
        vec![
            vec![0.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 0.0],
            vec![1.0, 1.0],
        ],
        vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]],
    )
    .unwrap();
    let mut loader = DataLoader::new(dataset, 4, false, 42).unwrap();
    let mut model = Mlp::new(&[2, 16, 1], Activation::Tanh, &mut Rng::new(42)).unwrap();
    let mut optimizer = AdamW::new(0.05);

    let first = train_epoch_regression(&mut model, &mut loader, &mut optimizer).unwrap();
    let mut last = first;
    for _ in 0..999 {
        last = train_epoch_regression(&mut model, &mut loader, &mut optimizer).unwrap();
    }
    assert!(last < first / 10.0, "loss {first} -> {last}");
    assert!(last < 0.01, "final XOR loss {last}");

    let preds = model
        .predict(&[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], 4)
        .unwrap();
    assert!(preds[0] < 0.5, "{preds:?}");
    assert!(preds[1] > 0.5, "{preds:?}");
    assert!(preds[2] > 0.5, "{preds:?}");
    assert!(preds[3] < 0.5, "{preds:?}");
}

#[test]
fn learns_xor_with_sgd_momentum_too() {
    let dataset = Dataset::regression(
        vec![
            vec![0.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 0.0],
            vec![1.0, 1.0],
        ],
        vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]],
    )
    .unwrap();
    let mut loader = DataLoader::new(dataset, 4, false, 42).unwrap();
    let mut model = Mlp::new(&[2, 16, 1], Activation::Tanh, &mut Rng::new(42)).unwrap();
    let mut optimizer = Sgd::new(0.1, 0.9);
    let mut last = f64::MAX;
    for _ in 0..3000 {
        last = train_epoch_regression(&mut model, &mut loader, &mut optimizer).unwrap();
    }
    assert!(last < 0.02, "SGD XOR final loss {last}");
}

#[test]
fn learns_synthetic_classification() {
    let centers = [(-2.0, -2.0), (2.0, -1.0), (0.0, 2.5)];
    let mut rng = Rng::new(2026);
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for (class, &(cx, cy)) in centers.iter().enumerate() {
        for _ in 0..100 {
            inputs.push(vec![rng.normal_with(cx, 0.6), rng.normal_with(cy, 0.6)]);
            labels.push(class);
        }
    }
    let flat: Vec<f32> = inputs.iter().flatten().copied().collect();
    let dataset = Dataset::classification(inputs, labels.clone()).unwrap();
    let mut loader = DataLoader::new(dataset, 32, true, 7).unwrap();
    let mut model = Mlp::new(&[2, 32, 3], Activation::Relu, &mut Rng::new(7)).unwrap();
    let mut optimizer = AdamW::new(0.01).with_weight_decay(1e-4);

    let first = train_epoch_classification(&mut model, &mut loader, &mut optimizer).unwrap();
    let mut last = first;
    for _ in 0..59 {
        last = train_epoch_classification(&mut model, &mut loader, &mut optimizer).unwrap();
    }
    assert!(last < first / 5.0, "loss {first} -> {last}");
    let acc = accuracy(&model, &flat, &labels).unwrap();
    assert!(acc > 0.95, "accuracy {acc}");
}

#[test]
fn checkpoint_round_trip_preserves_predictions() {
    let path = std::env::temp_dir().join(format!(
        "mm-ai-train-engine-training-test-{}.ckpt",
        std::process::id()
    ));
    let mut model = Mlp::new(&[2, 8, 1], Activation::Sigmoid, &mut Rng::new(5)).unwrap();
    // Train a little so weights are not just the init.
    let dataset = Dataset::regression(
        vec![vec![0.0, 1.0], vec![1.0, 0.0]],
        vec![vec![1.0], vec![1.0]],
    )
    .unwrap();
    let mut loader = DataLoader::new(dataset, 2, false, 5).unwrap();
    let mut optimizer = AdamW::new(0.05);
    for _ in 0..50 {
        train_epoch_regression(&mut model, &mut loader, &mut optimizer).unwrap();
    }

    save_params(&path, model.params()).unwrap();
    let mut restored = Mlp::new(&[2, 8, 1], Activation::Sigmoid, &mut Rng::new(777)).unwrap();
    load_params(&path, restored.params_mut()).unwrap();
    let inputs = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
    assert_eq!(
        model.predict(&inputs, 4).unwrap(),
        restored.predict(&inputs, 4).unwrap()
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn training_is_deterministic_for_same_seed() {
    let run = || {
        let dataset = Dataset::regression(
            vec![vec![0.0, 1.0], vec![1.0, 0.0], vec![1.0, 1.0]],
            vec![vec![1.0], vec![1.0], vec![0.0]],
        )
        .unwrap();
        let mut loader = DataLoader::new(dataset, 2, true, 13).unwrap();
        let mut model = Mlp::new(&[2, 8, 1], Activation::Tanh, &mut Rng::new(13)).unwrap();
        let mut optimizer = AdamW::new(0.05);
        let mut loss = 0.0;
        for _ in 0..100 {
            loss = train_epoch_regression(&mut model, &mut loader, &mut optimizer).unwrap();
        }
        (loss, model.params()[0].data.clone())
    };
    let (loss_a, weights_a) = run();
    let (loss_b, weights_b) = run();
    assert_eq!(loss_a, loss_b);
    assert_eq!(weights_a, weights_b);
}
