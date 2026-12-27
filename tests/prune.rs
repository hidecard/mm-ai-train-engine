//! Magnitude-pruning tests: exact achieved sparsity (global and
//! per-layer, pre-existing zeros counted), largest weights kept,
//! biases untouched, ensemble members each pruned to target,
//! fine-tune recovery with the mask held at exactly zero, report
//! numbers/text/JSON, file round-trips (GGUF + Q8_0, ensemble
//! bundle, same-family rule), and invalid sparsity / malformed
//! model / dataset mismatch rejection.

use std::path::PathBuf;

use mm_ai_train_engine::checkpoint::{load_model_any, save_model_any, ModelFile};
use mm_ai_train_engine::data::{DataLoader, Dataset};
use mm_ai_train_engine::ensemble::{load_ensemble_gguf, save_ensemble_gguf, EnsembleModel};
use mm_ai_train_engine::gguf::Quantization;
use mm_ai_train_engine::nn::{Activation, Mlp};
use mm_ai_train_engine::optim::AdamW;
use mm_ai_train_engine::prune::{
    prune_ensemble, prune_file, prune_mlp, prune_model_file, PruneConfig, PruneMetric, PruneScope,
    MAX_SPARSITY,
};
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::train::train_epoch_classification;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mmte-prune-test-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// MLP with fully known weights: eligible weights get distinct
/// magnitudes 1, 2, 3, … in parameter order (alternating signs),
/// biases get distinct non-zero values. Sizes [4, 10, 2] give
/// 40 + 20 = 60 eligible weights and 12 biases.
fn known_mlp() -> Mlp {
    let mut model = Mlp::new(&[4, 10, 2], Activation::Relu, &mut Rng::new(0)).unwrap();
    let mut magnitude = 1.0f32;
    for param in model.params_mut() {
        for value in param.data.iter_mut() {
            *value = if magnitude as i64 % 2 == 0 {
                -magnitude
            } else {
                magnitude
            };
            magnitude += 1.0;
        }
    }
    model
}

fn eligible_nonzero(model: &Mlp) -> usize {
    model
        .params()
        .iter()
        .filter(|p| p.shape.len() == 2)
        .flat_map(|p| p.data.iter())
        .filter(|&&v| v != 0.0)
        .count()
}

/// Classification ModelFile wrapping `mlp` with identity
/// standardization and `input_dim` named features.
fn model_file(mlp: &Mlp, input_dim: usize, output_dim: usize) -> ModelFile {
    ModelFile {
        sizes: mlp.sizes(),
        activation: mlp.activation(),
        classification: true,
        feature_names: (0..input_dim).map(|i| format!("f{i}")).collect(),
        label_name: "label".to_string(),
        class_names: (0..output_dim).map(|i| i.to_string()).collect(),
        output_names: Vec::new(),
        mean: vec![0.0; input_dim],
        std: vec![1.0; input_dim],
        target_mean: Vec::new(),
        target_std: Vec::new(),
        final_loss: 0.25,
        final_accuracy: Some(0.99),
        params: mlp.params().to_vec(),
    }
}

/// Label is `x0 > 0` with |x0| kept off the boundary; x1 is noise.
fn signal_dataset(rows: usize, seed: u64) -> Dataset {
    let mut rng = Rng::new(seed);
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for _ in 0..rows {
        let magnitude = rng.uniform(0.4, 2.0);
        let x0 = if rng.next_f32() < 0.5 {
            -magnitude
        } else {
            magnitude
        };
        inputs.push(vec![x0, rng.uniform(-2.0, 2.0)]);
        labels.push(usize::from(x0 > 0.0));
    }
    Dataset::classification(inputs, labels).unwrap()
}

/// Train a [2, 16, 2] classifier on the signal dataset to near
/// perfection, returned as a ModelFile with identity stats.
fn trained_signal_model(dataset: &Dataset) -> ModelFile {
    let mut loader = DataLoader::new(dataset.clone(), 32, true, 42).unwrap();
    let mut model = Mlp::new(&[2, 16, 2], Activation::Relu, &mut Rng::new(42)).unwrap();
    let mut optimizer = AdamW::new(0.05);
    for _ in 0..150 {
        train_epoch_classification(&mut model, &mut loader, &mut optimizer).unwrap();
    }
    model_file(&model, 2, 2)
}

#[test]
fn global_pruning_hits_exact_sparsity_and_keeps_largest_weights() {
    let model = known_mlp();
    let config = PruneConfig::default().with_sparsity(0.5);
    let (pruned, report) = prune_mlp(&model, None, &config).unwrap();

    assert_eq!(report.eligible_total, 60);
    assert_eq!(report.eligible_nonzero_before, 60);
    assert_eq!(report.eligible_nonzero_after, 30);
    assert_eq!(report.pruned_count, 30);
    assert_eq!(report.sparsity_before, 0.0);
    assert!((report.sparsity_after - 0.5).abs() < 1e-9);
    assert_eq!(eligible_nonzero(&pruned), 30);

    // The kept weights are exactly the 30 largest magnitudes.
    // Magnitudes were assigned 1..=72 across all params in order:
    // layer0.weight 1..=40, layer0.bias 41..=50, layer1.weight
    // 51..=70, layer1.bias 71..=72. Eligible magnitudes are
    // 1..=40 and 51..=70; the top 30 are 51..=70 plus 31..=40.
    let mut kept: Vec<f32> = pruned
        .params()
        .iter()
        .filter(|p| p.shape.len() == 2)
        .flat_map(|p| p.data.iter())
        .filter(|&&v| v != 0.0)
        .map(|v| v.abs())
        .collect();
    kept.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut expected: Vec<f32> = (31..=40).chain(51..=70).map(|v| v as f32).collect();
    expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(kept, expected);

    // Biases untouched, bit for bit.
    for (before, after) in model.params().iter().zip(pruned.params()) {
        if before.shape.len() == 1 {
            assert_eq!(before.data, after.data, "bias {}", before.name);
        }
    }
    // Overall sparsity counts biases: 72 total, 42 nonzero after.
    assert_eq!(report.overall_total, 72);
    assert_eq!(report.overall_nonzero_before, 72);
    assert_eq!(report.overall_nonzero_after, 42);
    assert!((report.overall_sparsity_after - 30.0 / 72.0).abs() < 1e-9);
    // No dataset: no metric.
    assert_eq!(report.metric, None);
    assert_eq!(report.metric_before, None);
    assert_eq!(report.eval_rows, None);
    assert_eq!(report.fine_tune_epochs, 0);
}

#[test]
fn per_layer_pruning_hits_target_in_every_tensor() {
    let model = known_mlp();
    let config = PruneConfig::default()
        .with_sparsity(0.5)
        .with_scope(PruneScope::PerLayer);
    let (pruned, report) = prune_mlp(&model, None, &config).unwrap();

    // layer0.weight 40 -> 20 nonzero, layer1.weight 20 -> 10.
    assert_eq!(
        pruned.params()[0]
            .data
            .iter()
            .filter(|&&v| v != 0.0)
            .count(),
        20
    );
    assert_eq!(
        pruned.params()[2]
            .data
            .iter()
            .filter(|&&v| v != 0.0)
            .count(),
        10
    );
    assert_eq!(report.eligible_nonzero_after, 30);
    for tensor in report.tensors.iter().filter(|t| t.prunable) {
        assert!(
            (tensor.sparsity_after() - 0.5).abs() < 1e-9,
            "{} sparsity {}",
            tensor.name,
            tensor.sparsity_after()
        );
        assert!(tensor.max_pruned_magnitude.is_some());
    }
    for tensor in report.tensors.iter().filter(|t| !t.prunable) {
        assert_eq!(tensor.pruned, 0);
        assert_eq!(tensor.nonzero_before, tensor.nonzero_after);
    }
}

#[test]
fn rounding_and_preexisting_zeros_are_exact() {
    // 60 eligible, sparsity 0.33 -> round(19.8) = 20 zeros.
    let model = known_mlp();
    let config = PruneConfig::default().with_sparsity(0.33);
    let (_, report) = prune_mlp(&model, None, &config).unwrap();
    assert_eq!(report.eligible_nonzero_after, 40);
    assert!((report.sparsity_after - 20.0 / 60.0).abs() < 1e-9);

    // Pre-zero the 10 smallest eligible weights: a 0.5 target then
    // needs only 20 newly pruned to reach exactly 30 zeros.
    let mut sparse = known_mlp();
    for value in sparse.params_mut()[0].data.iter_mut().take(10) {
        *value = 0.0;
    }
    let config = PruneConfig::default().with_sparsity(0.5);
    let (pruned, report) = prune_mlp(&sparse, None, &config).unwrap();
    assert_eq!(report.pruned_count, 20);
    assert_eq!(report.eligible_nonzero_before, 50);
    assert_eq!(report.eligible_nonzero_after, 30);
    assert_eq!(eligible_nonzero(&pruned), 30);

    // Already sparser than target: nothing pruned, sparsity stays.
    let config = PruneConfig::default().with_sparsity(0.1);
    let (_, report) = prune_mlp(&sparse, None, &config).unwrap();
    assert_eq!(report.pruned_count, 0);
    assert!((report.sparsity_after - 10.0 / 60.0).abs() < 1e-9);
    assert!(report.to_text().contains("already sparser"));
}

#[test]
fn invalid_sparsity_and_config_are_clear_errors() {
    let model = known_mlp();
    for bad in [-0.1, 0.96, 1.0, 50.0, f64::NAN, f64::INFINITY] {
        let err = prune_mlp(&model, None, &PruneConfig::default().with_sparsity(bad))
            .unwrap_err()
            .to_string();
        assert!(err.contains("sparsity"), "sparsity {bad}: {err}");
    }
    // Boundaries are accepted.
    assert!(prune_mlp(&model, None, &PruneConfig::default().with_sparsity(0.0)).is_ok());
    let (pruned, report) = prune_mlp(
        &model,
        None,
        &PruneConfig::default().with_sparsity(MAX_SPARSITY),
    )
    .unwrap();
    assert_eq!(report.eligible_nonzero_after, 3); // round(0.95*60)=57 zeros
    assert_eq!(eligible_nonzero(&pruned), 3);

    let err = prune_mlp(
        &model,
        None,
        &PruneConfig::default().with_fine_tune_epochs(1001),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("epochs"), "{err}");
    let err = prune_mlp(&model, None, &PruneConfig::default().with_lr(0.0))
        .unwrap_err()
        .to_string();
    assert!(err.contains("learning rate"), "{err}");
}

#[test]
fn fine_tune_recovers_accuracy_and_mask_stays_zero() {
    let dataset = signal_dataset(300, 11);
    let model = trained_signal_model(&dataset);

    // Prune-only cost first.
    let prune_only = PruneConfig::default().with_sparsity(0.5);
    let (_, report) = prune_model_file(&model, Some(&dataset), &prune_only).unwrap();
    assert_eq!(report.metric, Some(PruneMetric::Accuracy));
    assert_eq!(report.eval_rows, Some(300));
    let before = report.metric_before.unwrap();
    let after_prune = report.metric_after_prune.unwrap();
    assert!(before > 0.95, "baseline accuracy {before}");
    assert_eq!(report.metric_after, report.metric_after_prune);
    assert_eq!(report.fine_tune_epochs, 0);

    // With masked fine-tuning, accuracy recovers to near baseline
    // and the sparsity is preserved exactly.
    let config = PruneConfig::default()
        .with_sparsity(0.5)
        .with_fine_tune_epochs(60)
        .with_lr(0.02);
    let (pruned, report) = prune_model_file(&model, Some(&dataset), &config).unwrap();
    let after = report.metric_after.unwrap();
    assert_eq!(report.metric_before, Some(before));
    assert_eq!(report.metric_after_prune, Some(after_prune));
    assert!(
        after >= after_prune,
        "fine-tune should not hurt: prune {after_prune}, final {after}"
    );
    assert!(after > 0.9, "recovered accuracy {after}");
    assert!(after >= before - 0.05, "before {before}, after {after}");
    assert_eq!(report.fine_tune_epochs, 60);
    assert!(report.fine_tune_final_loss.is_some());

    // Exactly half the eligible weights are still zero — the mask
    // held through every optimizer step.
    let mlp = pruned.to_mlp().unwrap();
    assert_eq!(eligible_nonzero(&mlp), report.eligible_nonzero_after);
    assert_eq!(
        report.eligible_nonzero_after * 2,
        report.eligible_total,
        "50% sparsity preserved exactly"
    );
    // Stored accuracy now reflects the pruned model on this data.
    assert_eq!(pruned.final_accuracy, Some(after));
}

#[test]
fn regression_reports_rmse_before_and_after() {
    // y = 3*x0; a [2,1] regression model that already fits.
    let mut rng = Rng::new(3);
    let mut inputs = Vec::new();
    let mut targets = Vec::new();
    for _ in 0..100 {
        let x0 = rng.uniform(-2.0, 2.0);
        inputs.push(vec![x0, rng.uniform(-1.0, 1.0)]);
        targets.push(vec![3.0 * x0]);
    }
    let dataset = Dataset::regression(inputs, targets).unwrap();
    let mut mlp = Mlp::new(&[2, 1], Activation::Relu, &mut Rng::new(0)).unwrap();
    mlp.params_mut()[0].data.copy_from_slice(&[3.0, 0.01]);
    mlp.params_mut()[1].data.copy_from_slice(&[0.0]);
    let mut model = model_file(&mlp, 2, 1);
    model.classification = false;
    model.class_names = Vec::new();
    model.output_names = vec!["y".to_string()];
    model.final_accuracy = None;

    // 2 eligible weights, sparsity 0.5 prunes the 0.01 noise weight.
    let config = PruneConfig::default().with_sparsity(0.5);
    let (pruned, report) = prune_model_file(&model, Some(&dataset), &config).unwrap();
    assert_eq!(report.metric, Some(PruneMetric::Rmse));
    assert_eq!(pruned.params[0].data, vec![3.0, 0.0]);
    let before = report.metric_before.unwrap();
    let after = report.metric_after.unwrap();
    assert!(after < before, "rmse before {before}, after {after}");
    assert!(after < 1e-5, "exact fit after pruning noise: {after}");
}

#[test]
fn ensemble_members_each_pruned_to_target() {
    let dataset = signal_dataset(200, 5);
    let members: Vec<ModelFile> = (0..3)
        .map(|i| {
            let mut loader = DataLoader::new(dataset.clone(), 32, true, 100 + i).unwrap();
            let mut mlp = Mlp::new(&[2, 16, 2], Activation::Relu, &mut Rng::new(100 + i)).unwrap();
            let mut optimizer = AdamW::new(0.05);
            for _ in 0..100 {
                train_epoch_classification(&mut mlp, &mut loader, &mut optimizer).unwrap();
            }
            model_file(&mlp, 2, 2)
        })
        .collect();
    let ensemble = EnsembleModel::new(members).unwrap();

    let config = PruneConfig::default()
        .with_sparsity(0.5)
        .with_fine_tune_epochs(30)
        .with_lr(0.02);
    let (pruned, report) = prune_ensemble(&ensemble, Some(&dataset), &config).unwrap();
    assert_eq!(report.members, 3);
    assert_eq!(report.tensors.len(), 3 * 4);
    assert!(report.tensors[0].name.starts_with("member0."));
    assert!(report.tensors[8].name.starts_with("member2."));
    // Each member: 2*16 + 16*2 = 64 eligible, exactly 32 kept.
    for member in &pruned.members {
        assert_eq!(eligible_nonzero(&member.to_mlp().unwrap()), 32);
    }
    assert_eq!(report.eligible_total, 3 * 64);
    assert_eq!(report.eligible_nonzero_after, 3 * 32);
    let before = report.metric_before.unwrap();
    let after = report.metric_after.unwrap();
    assert!(before > 0.9, "ensemble baseline {before}");
    assert!(after > 0.9, "ensemble after prune+fine-tune {after}");
    // Biases of every member: fine-tuning may move them, but the
    // report must show they were never pruned.
    for tensor in report.tensors.iter().filter(|t| !t.prunable) {
        assert_eq!(tensor.pruned, 0);
    }
}

#[test]
fn report_text_and_json_carry_the_numbers_and_the_honest_notes() {
    let model = known_mlp();
    let config = PruneConfig::default().with_sparsity(0.5);
    let (_, report) = prune_mlp(&model, None, &config).unwrap();

    let text = report.to_text();
    assert!(text.contains("target sparsity 50.0%"), "{text}");
    assert!(
        text.contains("biases/norm parameters are not pruned"),
        "{text}"
    );
    assert!(text.contains("layer0.weight"), "{text}");
    assert!(
        text.contains("eligible weights: 60 total, nonzero 60 -> 30"),
        "{text}"
    );
    assert!(
        text.contains("all parameters (incl. biases): 72 total"),
        "{text}"
    );
    assert!(text.contains("storage stays dense"), "{text}");
    assert!(text.contains("does not shrink the file"), "{text}");

    let json = report.to_json();
    assert!(json.contains("\"target_sparsity\":0.5"), "{json}");
    assert!(json.contains("\"scope\":\"global\""), "{json}");
    assert!(json.contains("\"eligible_total\":60"), "{json}");
    assert!(json.contains("\"pruned_count\":30"), "{json}");
    assert!(json.contains("\"sparsity_after\":0.5"), "{json}");
    assert!(json.contains("\"metric\":null"), "{json}");
    assert!(json.contains("\"metric_before\":null"), "{json}");
    assert!(json.contains("\"input_bytes\":null"), "{json}");
    assert!(json.contains("\"biases_pruned\":false"), "{json}");
    assert!(json.contains("\"dense_storage\":true"), "{json}");
    assert!(json.contains("\"name\":\"layer0.weight\""), "{json}");
    assert!(json.contains("\"prunable\":true"), "{json}");
    assert!(json.contains("\"prunable\":false"), "{json}");
}

#[test]
fn malformed_model_and_dataset_mismatch_are_clear_errors() {
    let dataset = signal_dataset(50, 1);
    let model = trained_signal_model(&dataset);

    // Non-finite weight.
    let mut bad = model.clone();
    bad.params[0].data[0] = f32::NAN;
    let err = prune_model_file(&bad, None, &PruneConfig::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("non-finite"), "{err}");

    // Parameter shape does not match the architecture.
    let mut bad = model.clone();
    bad.params[0].data.pop();
    bad.params[0].grad.pop();
    assert!(prune_model_file(&bad, None, &PruneConfig::default()).is_err());

    // Dataset width mismatch.
    let wide = Dataset::classification(vec![vec![1.0, 2.0, 3.0], vec![-1.0, 0.0, 1.0]], vec![1, 0])
        .unwrap();
    let err = prune_model_file(&model, Some(&wide), &PruneConfig::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("expects 2 features"), "{err}");

    // Task mismatch: regression data for a classification model.
    let regression = Dataset::regression(
        vec![vec![1.0, 2.0], vec![-1.0, 0.0]],
        vec![vec![1.0], vec![0.0]],
    )
    .unwrap();
    let err = prune_model_file(&model, Some(&regression), &PruneConfig::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("classification"), "{err}");

    // Label outside the model's class count.
    let bad_labels =
        Dataset::classification(vec![vec![1.0, 2.0], vec![-1.0, 0.0]], vec![1, 7]).unwrap();
    assert!(prune_model_file(&model, Some(&bad_labels), &PruneConfig::default()).is_err());
}

#[test]
fn prune_file_gguf_round_trip_and_quantized_shrinks() {
    let dir = temp_dir("gguf");
    // [8, 8, 2]: layer0.weight 64 (Q8-eligible), layer1.weight 16.
    let mlp = Mlp::new(&[8, 8, 2], Activation::Relu, &mut Rng::new(9)).unwrap();
    let model = model_file(&mlp, 8, 2);
    let input = dir.join("model.gguf");
    let output = dir.join("model-pruned.gguf");
    save_model_any(&input, &model).unwrap();

    // Dense F32 prune: same size family, honest byte counts.
    let config = PruneConfig::default().with_sparsity(0.5);
    let report = prune_file(&input, &output, None, &config).unwrap();
    assert_eq!(
        report.input_bytes,
        Some(std::fs::metadata(&input).unwrap().len())
    );
    assert_eq!(
        report.output_bytes,
        Some(std::fs::metadata(&output).unwrap().len())
    );
    assert_eq!(report.quantized_tensors, None);
    let loaded = load_model_any(&output).unwrap();
    assert_eq!(eligible_nonzero(&loaded.to_mlp().unwrap()), 40); // 80/2
                                                                 // Stale stored accuracy cleared (no dataset to re-measure).
    assert_eq!(loaded.final_accuracy, None);

    // Q8_0 requantize: only the 64-element tensor qualifies, and
    // the file actually shrinks.
    let qoutput = dir.join("model-pruned-q8.gguf");
    let config = PruneConfig::default()
        .with_sparsity(0.5)
        .with_quantization(Quantization::Q8_0);
    let report = prune_file(&input, &qoutput, None, &config).unwrap();
    assert_eq!(report.quantized_tensors, Some(1));
    assert!(
        report.output_bytes.unwrap() < report.input_bytes.unwrap(),
        "q8 {} !< f32 {}",
        report.output_bytes.unwrap(),
        report.input_bytes.unwrap()
    );
    assert!(report.to_text().contains("1 of 4 tensors stored quantized"));
    let loaded = load_model_any(&qoutput).unwrap();
    // Dequantized zeros stay zero; small kept weights may round to
    // zero, so nonzero can only be at or below the pruned count.
    assert!(eligible_nonzero(&loaded.to_mlp().unwrap()) <= 40);

    // Same-family rule: GGUF in, .bin out is refused, nothing written.
    let wrong = dir.join("model-pruned.bin");
    let err = prune_file(&input, &wrong, None, &PruneConfig::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("same format family"), "{err}");
    assert!(!wrong.exists());

    // In-place overwrite refused.
    let err = prune_file(&input, &input, None, &PruneConfig::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("input model"), "{err}");
}

#[test]
fn prune_file_bin_and_json_and_quantize_needs_gguf() {
    let dir = temp_dir("families");
    let mlp = Mlp::new(&[4, 8, 2], Activation::Relu, &mut Rng::new(4)).unwrap();
    let model = model_file(&mlp, 4, 2);

    for name in ["model.bin", "model.json"] {
        let input = dir.join(name);
        let output = dir.join(format!("pruned-{name}"));
        save_model_any(&input, &model).unwrap();
        let report = prune_file(&input, &output, None, &PruneConfig::default()).unwrap();
        assert!(report.input_bytes.is_some() && report.output_bytes.is_some());
        let loaded = load_model_any(&output).unwrap();
        // 4*8 + 8*2 = 48 eligible, half kept.
        assert_eq!(eligible_nonzero(&loaded.to_mlp().unwrap()), 24);
    }

    // Quantization on a binary model: clear error pointing at GGUF.
    let input = dir.join("model.bin");
    let output = dir.join("pruned-q.bin");
    let config = PruneConfig::default().with_quantization(Quantization::Q4_0);
    let err = prune_file(&input, &output, None, &config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("GGUF"), "{err}");
    assert!(!output.exists());
}

#[test]
fn prune_file_ensemble_bundle_round_trip() {
    let dir = temp_dir("ensemble");
    let members: Vec<ModelFile> = (0..2)
        .map(|i| {
            let mlp = Mlp::new(&[2, 16, 2], Activation::Relu, &mut Rng::new(50 + i)).unwrap();
            model_file(&mlp, 2, 2)
        })
        .collect();
    let ensemble = EnsembleModel::new(members).unwrap();
    let input = dir.join("ensemble.gguf");
    let output = dir.join("ensemble-pruned.gguf");
    save_ensemble_gguf(&input, &ensemble).unwrap();

    let config = PruneConfig::default()
        .with_sparsity(0.5)
        .with_scope(PruneScope::PerLayer);
    let report = prune_file(&input, &output, None, &config).unwrap();
    assert_eq!(report.members, 2);
    assert_eq!(report.eligible_total, 2 * 64);
    assert_eq!(report.eligible_nonzero_after, 2 * 32);

    let loaded = load_ensemble_gguf(&output).unwrap();
    assert_eq!(loaded.len(), 2);
    for member in &loaded.members {
        assert_eq!(eligible_nonzero(&member.to_mlp().unwrap()), 32);
    }
}

#[test]
fn prune_file_malformed_input_is_a_clear_error() {
    let dir = temp_dir("malformed");
    let input = dir.join("garbage.gguf");
    let output = dir.join("out.gguf");
    std::fs::write(&input, b"not a model at all").unwrap();
    assert!(prune_file(&input, &output, None, &PruneConfig::default()).is_err());
    assert!(!output.exists());
}
