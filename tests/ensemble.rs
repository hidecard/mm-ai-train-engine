//! Ensemble (bagging) tests: training, averaging math, GGUF bundle
//! round-trip, bootstrap determinism, and invalid config/bundle
//! rejection.

use std::path::PathBuf;

use mm_ai_train_engine::checkpoint::ModelFile;
use mm_ai_train_engine::data::Dataset;
use mm_ai_train_engine::ensemble::{
    ensemble_gguf_bytes, is_ensemble_gguf, load_ensemble_gguf, load_ensemble_gguf_bytes,
    save_ensemble_gguf, train_ensemble, EnsembleConfig, EnsembleModel, EnsembleTemplate,
    ENSEMBLE_ARCHITECTURE, MAX_MEMBERS,
};
use mm_ai_train_engine::gguf::{
    architecture, parse_gguf_bytes, save_mlp_gguf, write_gguf_bytes, MetaValue,
};
use mm_ai_train_engine::nn::{Activation, Param};
use mm_ai_train_engine::rng::Rng;

/// Three well-separated 2-D blobs, 30 rows each, deterministic jitter.
fn separable_dataset() -> Dataset {
    let centers = [[-2.0f32, -2.0], [2.0, -2.0], [0.0, 2.5]];
    let mut rng = Rng::new(7);
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for (class, center) in centers.iter().enumerate() {
        for _ in 0..30 {
            inputs.push(vec![
                center[0] + rng.normal_with(0.0, 0.35),
                center[1] + rng.normal_with(0.0, 0.35),
            ]);
            labels.push(class);
        }
    }
    Dataset::classification(inputs, labels).unwrap()
}

fn classification_template() -> EnsembleTemplate {
    EnsembleTemplate {
        feature_names: vec!["x".into(), "y".into()],
        label_name: "blob".into(),
        class_names: vec!["a".into(), "b".into(), "c".into()],
        ..Default::default()
    }
}

fn small_config() -> EnsembleConfig {
    EnsembleConfig {
        members: 3,
        hidden: 16,
        lr: 0.05,
        epochs: 150,
        batch_size: 16,
        seed: 42,
        bootstrap: true,
        activation: Activation::Relu,
    }
}

#[test]
fn train_three_members_on_separable_data_is_accurate() {
    let dataset = separable_dataset();
    let ensemble = train_ensemble(&dataset, &small_config(), &classification_template()).unwrap();
    assert_eq!(ensemble.len(), 3);
    assert_eq!(ensemble.classification(), Some(true));
    assert_eq!(ensemble.input_dim(), Some(2));
    assert_eq!(ensemble.output_dim(), Some(3));
    for member in &ensemble.members {
        assert_eq!(member.sizes, vec![2, 16, 3]);
        assert_eq!(member.class_names, vec!["a", "b", "c"]);
        assert!(member.final_loss.is_finite());
        assert!(member.final_accuracy.unwrap() > 0.9);
    }
    // Members actually differ (different seeds + bootstrap resamples).
    assert_ne!(
        ensemble.members[0].params[0].data,
        ensemble.members[1].params[0].data
    );

    let mut correct = 0usize;
    for (row, &label) in dataset.inputs().iter().zip(dataset.labels()) {
        if ensemble.predict_class(row).unwrap() == label {
            correct += 1;
        }
        let probs = ensemble.predict_proba(row).unwrap();
        assert_eq!(probs.len(), 3);
        assert!(probs.iter().all(|p| (0.0..=1.0).contains(p)));
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        // predict() is the same averaged probabilities for classification.
        assert_eq!(ensemble.predict(row).unwrap(), probs);
    }
    let accuracy = correct as f64 / dataset.len() as f64;
    assert!(accuracy >= 0.95, "ensemble accuracy {accuracy}");
}

#[test]
fn train_regression_ensemble_predicts_mean_output() {
    // y = 2x + 1, no standardization (identity template defaults).
    let inputs: Vec<Vec<f32>> = (0..40).map(|i| vec![i as f32 / 10.0 - 2.0]).collect();
    let targets: Vec<Vec<f32>> = inputs.iter().map(|row| vec![2.0 * row[0] + 1.0]).collect();
    let dataset = Dataset::regression(inputs, targets).unwrap();
    let config = EnsembleConfig {
        members: 3,
        hidden: 16,
        lr: 0.02,
        epochs: 300,
        batch_size: 8,
        seed: 3,
        bootstrap: true,
        activation: Activation::Tanh,
    };
    let ensemble = train_ensemble(&dataset, &config, &EnsembleTemplate::default()).unwrap();
    assert_eq!(ensemble.classification(), Some(false));
    assert_eq!(ensemble.members[0].output_names, vec!["output"]);
    assert_eq!(ensemble.members[0].final_accuracy, None);
    for x in [-1.5f32, 0.0, 1.5] {
        let predicted = ensemble.predict(&[x]).unwrap();
        assert_eq!(predicted.len(), 1);
        assert!(
            (predicted[0] - (2.0 * x + 1.0)).abs() < 0.25,
            "x={x} predicted {} want {}",
            predicted[0],
            2.0 * x + 1.0
        );
    }
    // predict_proba / predict_class are classification-only.
    assert!(ensemble.predict_proba(&[0.0]).is_err());
    assert!(ensemble.predict_class(&[0.0]).is_err());
}

/// Hand-built classification member: sizes [2, 2], identity
/// standardization, given weight matrix (row-major [in, out]) + bias.
fn hand_member(weight: Vec<f32>, bias: Vec<f32>) -> ModelFile {
    ModelFile {
        sizes: vec![2, 2],
        activation: Activation::Relu,
        classification: true,
        feature_names: vec!["x".into(), "y".into()],
        label_name: "label".into(),
        class_names: vec!["a".into(), "b".into()],
        output_names: Vec::new(),
        mean: vec![0.0, 0.0],
        std: vec![1.0, 1.0],
        target_mean: Vec::new(),
        target_std: Vec::new(),
        final_loss: 0.25,
        final_accuracy: Some(0.9),
        params: vec![
            Param::new("layer0.weight", vec![2, 2], weight).unwrap(),
            Param::new("layer0.bias", vec![2], bias).unwrap(),
        ],
    }
}

#[test]
fn averaging_math_on_hand_built_members() {
    // Member A: identity -> logits [1, 0] for input [1, 0]
    //   softmax = [e/(e+1), 1/(e+1)] = [0.731059, 0.268941]
    // Member B: swapped x2 -> logits [0, 2]
    //   softmax = [1/(1+e^2), e^2/(1+e^2)] = [0.119203, 0.880797]
    // Mean = [0.425131, 0.574869].
    let ensemble = EnsembleModel::new(vec![
        hand_member(vec![1.0, 0.0, 0.0, 1.0], vec![0.0, 0.0]),
        hand_member(vec![0.0, 2.0, 2.0, 0.0], vec![0.0, 0.0]),
    ])
    .unwrap();
    let probs = ensemble.predict_proba(&[1.0, 0.0]).unwrap();
    assert!((probs[0] - 0.425_131).abs() < 1e-6, "probs {probs:?}");
    assert!((probs[1] - 0.574_869).abs() < 1e-6, "probs {probs:?}");
    assert_eq!(ensemble.predict_class(&[1.0, 0.0]).unwrap(), 1);
    // Batch form agrees row for row.
    let batch = ensemble
        .predict_proba_batch(&[vec![1.0, 0.0], vec![0.0, 0.0]])
        .unwrap();
    assert_eq!(batch[0], probs);
    assert!((batch[1][0] - 0.5).abs() < 1e-6 && (batch[1][1] - 0.5).abs() < 1e-6);
    // Wrong-width and non-finite rows are errors, not panics.
    assert!(ensemble.predict_proba(&[1.0]).is_err());
    assert!(ensemble.predict_proba(&[f32::NAN, 0.0]).is_err());
}

#[test]
fn regression_averaging_applies_each_members_target_stats() {
    let member = |weight: f32, bias: f32, target_mean: Vec<f32>, target_std: Vec<f32>| ModelFile {
        sizes: vec![1, 1],
        activation: Activation::Relu,
        classification: false,
        feature_names: vec!["x".into()],
        label_name: "y".into(),
        class_names: Vec::new(),
        output_names: vec!["y".into()],
        mean: vec![0.0],
        std: vec![1.0],
        target_mean,
        target_std,
        final_loss: 0.1,
        final_accuracy: None,
        params: vec![
            Param::new("layer0.weight", vec![1, 1], vec![weight]).unwrap(),
            Param::new("layer0.bias", vec![1], vec![bias]).unwrap(),
        ],
    };
    // Input 3: member A raw 2*3+1=7, un-standardized 7*2+10=24;
    // member B raw 4*3=12, no target stats. Mean = 18.
    let ensemble = EnsembleModel::new(vec![
        member(2.0, 1.0, vec![10.0], vec![2.0]),
        member(4.0, 0.0, Vec::new(), Vec::new()),
    ])
    .unwrap();
    assert_eq!(ensemble.predict(&[3.0]).unwrap(), vec![18.0]);
}

#[test]
fn gguf_round_trip_is_exact() {
    let dataset = separable_dataset();
    let ensemble = train_ensemble(&dataset, &small_config(), &classification_template()).unwrap();
    let bytes = ensemble_gguf_bytes(&ensemble).unwrap();
    assert!(is_ensemble_gguf(&bytes));

    // Bundle shape: architecture, count, prefixed tensor names.
    let parsed = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(architecture(&parsed), Some(ENSEMBLE_ARCHITECTURE));
    assert_eq!(parsed.metadata["mmte.ensemble_count"].as_u32(), Some(3));
    let names: Vec<&str> = parsed.tensors.iter().map(|t| t.name.as_str()).collect();
    assert!(names.contains(&"member0.layer0.weight"));
    assert!(names.contains(&"member2.layer1.bias"));
    assert_eq!(names.len(), 3 * 4);

    let loaded = load_ensemble_gguf_bytes(&bytes).unwrap();
    assert_eq!(loaded.len(), ensemble.len());
    for (want, got) in ensemble.members.iter().zip(&loaded.members) {
        assert_eq!(got.sizes, want.sizes);
        assert_eq!(got.activation, want.activation);
        assert_eq!(got.classification, want.classification);
        assert_eq!(got.feature_names, want.feature_names);
        assert_eq!(got.label_name, want.label_name);
        assert_eq!(got.class_names, want.class_names);
        assert_eq!(got.output_names, want.output_names);
        assert_eq!(got.mean, want.mean);
        assert_eq!(got.std, want.std);
        assert_eq!(got.target_mean, want.target_mean);
        assert_eq!(got.target_std, want.target_std);
        assert_eq!(got.final_loss, want.final_loss);
        assert_eq!(got.final_accuracy, want.final_accuracy);
        for (want_param, got_param) in want.params.iter().zip(&got.params) {
            assert_eq!(got_param.name, want_param.name);
            assert_eq!(got_param.shape, want_param.shape);
            // Bit-exact f32 round-trip.
            let want_bits: Vec<u32> = want_param.data.iter().map(|v| v.to_bits()).collect();
            let got_bits: Vec<u32> = got_param.data.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got_bits, want_bits);
        }
    }
    // Predictions identical, bit for bit.
    for row in dataset.inputs() {
        assert_eq!(
            loaded.predict_proba(row).unwrap(),
            ensemble.predict_proba(row).unwrap()
        );
    }

    // Path variant, including parent-dir creation.
    let dir = temp_dir("roundtrip");
    let path = dir.join("nested").join("ensemble.gguf");
    save_ensemble_gguf(&path, &ensemble).unwrap();
    let from_path = load_ensemble_gguf(&path).unwrap();
    assert_eq!(
        from_path.predict_proba(&[2.0, -2.0]).unwrap(),
        ensemble.predict_proba(&[2.0, -2.0]).unwrap()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gguf_round_trip_preserves_differing_member_shapes_and_stats() {
    // Members may differ in hidden width, activation, standardization,
    // and metrics; the bundle stores those per member.
    let mut a = hand_member(vec![1.0, 0.0, 0.0, 1.0], vec![0.5, -0.5]);
    a.mean = vec![1.0, -1.0];
    a.std = vec![2.0, 4.0];
    let mut b = hand_member(vec![1.0, 0.0, 0.0, 1.0], vec![0.0, 0.0]);
    b.sizes = vec![2, 4, 2];
    b.activation = Activation::Tanh;
    b.final_loss = 0.125;
    b.final_accuracy = None;
    b.params = vec![
        Param::new("layer0.weight", vec![2, 4], vec![0.1; 8]).unwrap(),
        Param::new("layer0.bias", vec![4], vec![0.0; 4]).unwrap(),
        Param::new("layer1.weight", vec![4, 2], vec![0.2; 8]).unwrap(),
        Param::new("layer1.bias", vec![2], vec![0.0; 2]).unwrap(),
    ];
    let ensemble = EnsembleModel::new(vec![a, b]).unwrap();
    let loaded = load_ensemble_gguf_bytes(&ensemble_gguf_bytes(&ensemble).unwrap()).unwrap();
    assert_eq!(loaded.members[0].mean, vec![1.0, -1.0]);
    assert_eq!(loaded.members[0].std, vec![2.0, 4.0]);
    assert_eq!(loaded.members[1].sizes, vec![2, 4, 2]);
    assert_eq!(loaded.members[1].activation, Activation::Tanh);
    assert_eq!(loaded.members[1].final_accuracy, None);
    assert_eq!(
        loaded.predict_proba(&[3.0, 1.0]).unwrap(),
        ensemble.predict_proba(&[3.0, 1.0]).unwrap()
    );
}

#[test]
fn bootstrap_training_is_deterministic() {
    let dataset = separable_dataset();
    let config = EnsembleConfig {
        epochs: 30,
        ..small_config()
    };
    let first = train_ensemble(&dataset, &config, &classification_template()).unwrap();
    let second = train_ensemble(&dataset, &config, &classification_template()).unwrap();
    for (a, b) in first.members.iter().zip(&second.members) {
        for (pa, pb) in a.params.iter().zip(&b.params) {
            assert_eq!(pa.data, pb.data);
        }
        assert_eq!(a.final_loss, b.final_loss);
    }
    // A different seed, and bootstrap off, both change the members.
    let other_seed = train_ensemble(
        &dataset,
        &EnsembleConfig { seed: 43, ..config },
        &classification_template(),
    )
    .unwrap();
    assert_ne!(
        first.members[0].params[0].data,
        other_seed.members[0].params[0].data
    );
    let no_bootstrap = train_ensemble(
        &dataset,
        &EnsembleConfig {
            bootstrap: false,
            ..config
        },
        &classification_template(),
    )
    .unwrap();
    assert_ne!(
        first.members[0].params[0].data,
        no_bootstrap.members[0].params[0].data
    );
    // Without bootstrap members still differ by seed init/shuffle.
    assert_ne!(
        no_bootstrap.members[0].params[0].data,
        no_bootstrap.members[1].params[0].data
    );
}

#[test]
fn invalid_configs_are_rejected() {
    let dataset = separable_dataset();
    let template = classification_template();
    let base = small_config();
    for config in [
        EnsembleConfig { members: 0, ..base },
        EnsembleConfig {
            members: MAX_MEMBERS + 1,
            ..base
        },
        EnsembleConfig { hidden: 0, ..base },
        EnsembleConfig {
            hidden: 100_000,
            ..base
        },
        EnsembleConfig { lr: 0.0, ..base },
        EnsembleConfig { lr: -0.1, ..base },
        EnsembleConfig {
            lr: f32::NAN,
            ..base
        },
        EnsembleConfig { lr: 2.0, ..base },
        EnsembleConfig { epochs: 0, ..base },
        EnsembleConfig {
            epochs: 100_000,
            ..base
        },
        EnsembleConfig {
            batch_size: 0,
            ..base
        },
        EnsembleConfig {
            batch_size: 100_000,
            ..base
        },
    ] {
        assert!(
            train_ensemble(&dataset, &config, &template).is_err(),
            "config {config:?} should be rejected"
        );
    }
    // Template mismatches: wrong class count, wrong feature count,
    // regression fields on a classification task.
    let bad_template = EnsembleTemplate {
        class_names: vec!["only".into()],
        ..classification_template()
    };
    assert!(train_ensemble(&dataset, &base, &bad_template).is_err());
    let bad_template = EnsembleTemplate {
        feature_names: vec!["x".into()],
        ..classification_template()
    };
    assert!(train_ensemble(&dataset, &base, &bad_template).is_err());
    let bad_template = EnsembleTemplate {
        output_names: vec!["y".into()],
        ..classification_template()
    };
    assert!(train_ensemble(&dataset, &base, &bad_template).is_err());
}

#[test]
fn invalid_ensembles_are_rejected() {
    // Empty and over-cap member lists.
    assert!(EnsembleModel::new(Vec::new()).is_err());
    let many = vec![hand_member(vec![1.0, 0.0, 0.0, 1.0], vec![0.0, 0.0]); MAX_MEMBERS + 1];
    assert!(EnsembleModel::new(many).is_err());

    // Mismatched class names / feature names / task across members.
    let mut other = hand_member(vec![1.0, 0.0, 0.0, 1.0], vec![0.0, 0.0]);
    other.class_names = vec!["a".into(), "z".into()];
    assert!(EnsembleModel::new(vec![
        hand_member(vec![1.0, 0.0, 0.0, 1.0], vec![0.0, 0.0]),
        other
    ])
    .is_err());
    let mut other = hand_member(vec![1.0, 0.0, 0.0, 1.0], vec![0.0, 0.0]);
    other.feature_names = vec!["x".into(), "z".into()];
    assert!(EnsembleModel::new(vec![
        hand_member(vec![1.0, 0.0, 0.0, 1.0], vec![0.0, 0.0]),
        other
    ])
    .is_err());

    // Non-finite weights and zero std.
    let mut bad = hand_member(vec![f32::NAN, 0.0, 0.0, 1.0], vec![0.0, 0.0]);
    assert!(EnsembleModel::new(vec![bad.clone()]).is_err());
    bad.params[0].data[0] = 1.0;
    bad.std = vec![1.0, 0.0];
    assert!(EnsembleModel::new(vec![bad]).is_err());

    // A hand-assembled (unvalidated) ensemble still fails at predict.
    let broken = EnsembleModel {
        members: Vec::new(),
    };
    assert!(broken.predict(&[1.0, 2.0]).is_err());
    assert!(ensemble_gguf_bytes(&broken).is_err());
}

#[test]
fn invalid_bundles_are_rejected() {
    let ensemble = EnsembleModel::new(vec![
        hand_member(vec![1.0, 0.0, 0.0, 1.0], vec![0.0, 0.0]),
        hand_member(vec![0.0, 2.0, 2.0, 0.0], vec![0.0, 0.0]),
    ])
    .unwrap();
    let bytes = ensemble_gguf_bytes(&ensemble).unwrap();

    // Not GGUF at all, and truncated GGUF.
    assert!(!is_ensemble_gguf(b"not a model"));
    assert!(!is_ensemble_gguf(&[]));
    assert!(load_ensemble_gguf_bytes(b"not a model").is_err());
    assert!(load_ensemble_gguf_bytes(&bytes[..bytes.len() / 2]).is_err());

    // A single-model mmte-mlp GGUF is not an ensemble bundle.
    let dir = temp_dir("mlp");
    let mlp_path = dir.join("single.gguf");
    save_mlp_gguf(&mlp_path, &ensemble.members[0]).unwrap();
    let mlp_bytes = std::fs::read(&mlp_path).unwrap();
    assert!(!is_ensemble_gguf(&mlp_bytes));
    let err = load_ensemble_gguf_bytes(&mlp_bytes).unwrap_err();
    assert!(err.to_string().contains("mmte-mlp"), "error: {err}");
    let _ = std::fs::remove_dir_all(&dir);

    // Count metadata disagreeing with the tensors present: claim 3
    // members but ship member 0/1 metadata and tensors only.
    let parsed = parse_gguf_bytes(&bytes).unwrap();
    let mut metadata: Vec<(String, MetaValue)> = parsed
        .metadata
        .iter()
        .filter(|(key, _)| key.as_str() != "general.alignment")
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    for (key, value) in &mut metadata {
        if key == "mmte.ensemble_count" {
            *value = MetaValue::U32(3);
        }
    }
    let lying = write_gguf_bytes(&metadata, &parsed.tensors).unwrap();
    assert!(is_ensemble_gguf(&lying));
    assert!(load_ensemble_gguf_bytes(&lying).is_err());

    // Over-cap count.
    for (key, value) in &mut metadata {
        if key == "mmte.ensemble_count" {
            *value = MetaValue::U32((MAX_MEMBERS + 1) as u32);
        }
    }
    let over_cap = write_gguf_bytes(&metadata, &parsed.tensors).unwrap();
    assert!(load_ensemble_gguf_bytes(&over_cap).is_err());

    // Extra tensor the members do not imply.
    let mut tensors = parsed.tensors.clone();
    tensors.push(Param::new("member0.layer9.weight", vec![1], vec![1.0]).unwrap());
    let metadata: Vec<(String, MetaValue)> = parsed
        .metadata
        .iter()
        .filter(|(key, _)| key.as_str() != "general.alignment")
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let extra = write_gguf_bytes(&metadata, &tensors).unwrap();
    let err = load_ensemble_gguf_bytes(&extra).unwrap_err();
    assert!(err.to_string().contains("unexpected"), "error: {err}");

    // Missing tensor.
    let missing = write_gguf_bytes(&metadata, &parsed.tensors[..parsed.tensors.len() - 1]).unwrap();
    assert!(load_ensemble_gguf_bytes(&missing).is_err());

    // Wrong tensor shape for the declared sizes.
    let mut tensors = parsed.tensors.clone();
    tensors[0] = Param::new(tensors[0].name.clone(), vec![4], tensors[0].data.clone()).unwrap();
    let wrong_shape = write_gguf_bytes(&metadata, &tensors).unwrap();
    assert!(load_ensemble_gguf_bytes(&wrong_shape).is_err());
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mm-ai-train-ensemble-test-{}-{tag}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}
