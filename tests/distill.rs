//! Distillation tests: ensemble teacher -> single student MLP
//! (accuracy/agreement close to the teacher, held-out too),
//! unlabeled transfer rows, single-MLP teacher, determinism,
//! temperature/alpha validation, and the file path
//! (ensemble GGUF + CSV -> student GGUF/bin/json).

use std::path::PathBuf;

use mm_ai_train_engine::checkpoint::{load_model_any, ModelFile};
use mm_ai_train_engine::data::Dataset;
use mm_ai_train_engine::distill::{
    distill_ensemble, distill_file, distill_single, load_distill_csv_str, load_teacher,
    DistillConfig, DistillTeacher, MAX_TEMPERATURE,
};
use mm_ai_train_engine::ensemble::{
    save_ensemble_gguf, train_ensemble, EnsembleConfig, EnsembleModel, EnsembleTemplate,
};
use mm_ai_train_engine::nn::Activation;
use mm_ai_train_engine::rng::Rng;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mmte-distill-test-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Three well-separated 2-D blobs, `per_class` rows each.
fn blobs(seed: u64, per_class: usize) -> (Vec<Vec<f32>>, Vec<usize>) {
    let centers = [[-2.0f32, -2.0], [2.0, -2.0], [0.0, 2.5]];
    let mut rng = Rng::new(seed);
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for (class, center) in centers.iter().enumerate() {
        for _ in 0..per_class {
            inputs.push(vec![
                center[0] + rng.normal_with(0.0, 0.35),
                center[1] + rng.normal_with(0.0, 0.35),
            ]);
            labels.push(class);
        }
    }
    (inputs, labels)
}

fn template() -> EnsembleTemplate {
    EnsembleTemplate {
        feature_names: vec!["x".into(), "y".into()],
        label_name: "blob".into(),
        class_names: vec!["a".into(), "b".into(), "c".into()],
        ..Default::default()
    }
}

fn train_teacher() -> (EnsembleModel, Vec<Vec<f32>>, Vec<usize>) {
    let (inputs, labels) = blobs(7, 30);
    let dataset = Dataset::classification(inputs.clone(), labels.clone()).unwrap();
    let config = EnsembleConfig {
        members: 3,
        hidden: 16,
        lr: 0.05,
        epochs: 150,
        batch_size: 16,
        seed: 42,
        bootstrap: true,
        activation: Activation::Relu,
    };
    let ensemble = train_ensemble(&dataset, &config, &template()).unwrap();
    (ensemble, inputs, labels)
}

fn student_config() -> DistillConfig {
    DistillConfig {
        temperature: 2.0,
        alpha: 0.7,
        hidden: 8,
        epochs: 200,
        lr: 0.05,
        batch_size: 32,
        seed: 123,
        activation: Activation::Relu,
    }
}

/// Accuracy of a student model file on raw rows, through the
/// usual standardize -> MLP -> argmax predict path.
fn student_accuracy(student: &ModelFile, rows: &[Vec<f32>], labels: &[usize]) -> f64 {
    let mlp = student.to_mlp().unwrap();
    let mut correct = 0usize;
    for (row, &label) in rows.iter().zip(labels) {
        let standardized = student.standardize(row).unwrap();
        let logits = mlp.predict(&standardized, 1).unwrap();
        let predicted = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        if predicted == label {
            correct += 1;
        }
    }
    correct as f64 / rows.len() as f64
}

fn teacher_accuracy(ensemble: &EnsembleModel, rows: &[Vec<f32>], labels: &[usize]) -> f64 {
    let correct = rows
        .iter()
        .zip(labels)
        .filter(|(row, &label)| ensemble.predict_class(row).unwrap() == label)
        .count();
    correct as f64 / rows.len() as f64
}

#[test]
fn ensemble_teacher_distills_to_accurate_single_student() {
    let (ensemble, inputs, labels) = train_teacher();
    let (held_inputs, held_labels) = blobs(99, 30);
    let teacher_held = teacher_accuracy(&ensemble, &held_inputs, &held_labels);
    assert!(
        teacher_held >= 0.90,
        "teacher held-out accuracy {teacher_held}"
    );

    let (student, report) =
        distill_ensemble(&ensemble, &inputs, Some(&labels), &student_config()).unwrap();

    // One small MLP carrying the teacher's names, own standardization.
    assert_eq!(student.sizes, vec![2, 8, 3]);
    assert!(student.classification);
    assert_eq!(student.feature_names, vec!["x", "y"]);
    assert_eq!(student.label_name, "blob");
    assert_eq!(student.class_names, vec!["a", "b", "c"]);
    assert_eq!(student.mean.len(), 2);
    assert!(student.std.iter().all(|s| *s > 0.0));
    assert!(student.param_count() < ensemble.param_count());

    assert_eq!(report.teacher_kind, "ensemble");
    assert_eq!(report.teacher_members, 3);
    assert_eq!(report.rows, inputs.len());
    assert!(report.labels_used);
    assert_eq!(report.alpha_effective, 0.7);
    assert!(report.final_loss.is_finite());
    assert!(report.agreement >= 0.90, "agreement {}", report.agreement);
    assert!(report.mean_kl < 0.5, "mean KL {}", report.mean_kl);
    let teacher_acc = report.teacher_accuracy.unwrap();
    let student_acc = report.student_accuracy.unwrap();
    assert!(teacher_acc >= 0.95, "teacher accuracy {teacher_acc}");
    assert!(
        student_acc >= teacher_acc - 0.05,
        "student {student_acc} vs teacher {teacher_acc} on distill rows"
    );

    // Held-out: the student stays close to the teacher.
    let student_held = student_accuracy(&student, &held_inputs, &held_labels);
    assert!(
        student_held >= teacher_held - 0.06 && student_held >= 0.88,
        "student held-out {student_held} vs teacher {teacher_held}"
    );

    // Report renders for humans and JSON consumers.
    assert!(report.to_text().contains("distill report"));
    let json = report.to_json();
    assert!(json.contains("\"teacher_kind\":\"ensemble\""), "{json}");
    assert!(json.contains("\"agreement\":"), "{json}");
}

#[test]
fn unlabeled_rows_distill_on_soft_targets_only() {
    let (ensemble, inputs, _labels) = train_teacher();
    // Default alpha 0.7, but no labels: effective alpha must be
    // reported as 1.0, not silently assumed.
    let (student, report) = distill_ensemble(&ensemble, &inputs, None, &student_config()).unwrap();
    assert!(!report.labels_used);
    assert_eq!(report.alpha, 0.7);
    assert_eq!(report.alpha_effective, 1.0);
    assert_eq!(report.teacher_accuracy, None);
    assert_eq!(report.student_accuracy, None);
    assert_eq!(report.hard_cross_entropy, None);
    assert_eq!(student.final_accuracy, None);
    assert!(report.agreement >= 0.90, "agreement {}", report.agreement);
    let (held_inputs, held_labels) = blobs(99, 30);
    let student_held = student_accuracy(&student, &held_inputs, &held_labels);
    assert!(student_held >= 0.88, "student held-out {student_held}");
}

#[test]
fn single_mlp_teacher_distills() {
    let (ensemble, inputs, labels) = train_teacher();
    let member = ensemble.members[0].clone();
    let (student, report) =
        distill_single(&member, &inputs, Some(&labels), &student_config()).unwrap();
    assert_eq!(report.teacher_kind, "single");
    assert_eq!(report.teacher_members, 1);
    assert_eq!(student.sizes, vec![2, 8, 3]);
    assert!(report.agreement >= 0.90, "agreement {}", report.agreement);
    let (held_inputs, held_labels) = blobs(99, 30);
    assert!(student_accuracy(&student, &held_inputs, &held_labels) >= 0.88);
}

#[test]
fn pure_soft_and_pure_hard_extremes_train() {
    let (ensemble, inputs, labels) = train_teacher();
    let soft_only = DistillConfig {
        alpha: 1.0,
        temperature: 0.5,
        epochs: 120,
        ..student_config()
    };
    let (_, report) = distill_ensemble(&ensemble, &inputs, Some(&labels), &soft_only).unwrap();
    assert!(report.agreement >= 0.85, "agreement {}", report.agreement);

    let hard_only = DistillConfig {
        alpha: 0.0,
        epochs: 120,
        ..student_config()
    };
    let (student, report) =
        distill_ensemble(&ensemble, &inputs, Some(&labels), &hard_only).unwrap();
    assert_eq!(report.alpha_effective, 0.0);
    assert!(student_accuracy(&student, &inputs, &labels) >= 0.90);
}

#[test]
fn distillation_is_deterministic_for_a_seed() {
    let (ensemble, inputs, labels) = train_teacher();
    let config = DistillConfig {
        epochs: 40,
        ..student_config()
    };
    let (a, report_a) = distill_ensemble(&ensemble, &inputs, Some(&labels), &config).unwrap();
    let (b, report_b) = distill_ensemble(&ensemble, &inputs, Some(&labels), &config).unwrap();
    assert_eq!(report_a.final_loss, report_b.final_loss);
    for (pa, pb) in a.params.iter().zip(&b.params) {
        assert_eq!(pa.data, pb.data);
    }
    // A different seed gives a different student.
    let other = DistillConfig {
        seed: 999,
        ..config
    };
    let (c, _) = distill_ensemble(&ensemble, &inputs, Some(&labels), &other).unwrap();
    assert_ne!(a.params[0].data, c.params[0].data);
}

#[test]
fn invalid_temperature_alpha_and_config_are_errors() {
    for temperature in [0.0, -1.0, f32::NAN, f32::INFINITY, MAX_TEMPERATURE + 1.0] {
        let config = DistillConfig::default().with_temperature(temperature);
        let err = config.validate().unwrap_err().to_string();
        assert!(err.contains("temperature"), "T={temperature}: {err}");
    }
    for alpha in [-0.1, 1.1, f32::NAN, f32::INFINITY] {
        let config = DistillConfig::default().with_alpha(alpha);
        let err = config.validate().unwrap_err().to_string();
        assert!(err.contains("alpha"), "alpha={alpha}: {err}");
    }
    assert!(DistillConfig::default().with_hidden(0).validate().is_err());
    assert!(DistillConfig::default().with_epochs(0).validate().is_err());
    assert!(DistillConfig::default().with_lr(0.0).validate().is_err());
    assert!(DistillConfig::default()
        .with_batch_size(0)
        .validate()
        .is_err());
    // Boundary values are accepted.
    assert!(DistillConfig::default()
        .with_temperature(MAX_TEMPERATURE)
        .with_alpha(0.0)
        .validate()
        .is_ok());
    assert!(DistillConfig::default().with_alpha(1.0).validate().is_ok());
}

#[test]
fn invalid_data_and_teacher_are_errors() {
    let (ensemble, inputs, labels) = train_teacher();
    let config = student_config();

    // alpha = 0 needs labels.
    let err = distill_ensemble(
        &ensemble,
        &inputs,
        None,
        &DistillConfig {
            alpha: 0.0,
            ..config
        },
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("alpha"), "{err}");

    // Empty / ragged / non-finite rows, wrong label count/range.
    assert!(distill_ensemble(&ensemble, &[], None, &config).is_err());
    assert!(distill_ensemble(&ensemble, &[vec![1.0]], None, &config).is_err());
    assert!(distill_ensemble(&ensemble, &[vec![f32::NAN, 0.0]], None, &config).is_err());
    assert!(distill_ensemble(&ensemble, &inputs, Some(&labels[..3]), &config).is_err());
    let mut bad_labels = labels.clone();
    bad_labels[0] = 3;
    let err = distill_ensemble(&ensemble, &inputs, Some(&bad_labels), &config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("out of range"), "{err}");

    // Regression teacher (single): clear classification-only error.
    let mut regression = ensemble.members[0].clone();
    regression.classification = false;
    let err = distill_single(&regression, &inputs, Some(&labels), &config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("regression"), "{err}");
}

#[test]
fn csv_loading_maps_class_names_and_detects_unlabeled() {
    let (ensemble, _, _) = train_teacher();
    let teacher = DistillTeacher::Ensemble(ensemble);

    // Class names appear in c, a, b order (not teacher order) and
    // an extra column is ignored; ids must follow the teacher.
    let csv = "junk,x,blob,y\n0,0.0,c,2.5\n0,-2.0,a,-2.0\n0,2.0,b,-2.0\n0,0.1,c,2.4\n";
    let (rows, labels) = load_distill_csv_str(csv, &teacher).unwrap();
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0], vec![0.0, 2.5]);
    assert_eq!(labels.unwrap(), vec![2, 0, 1, 2]);

    // Numeric ids also work.
    let csv = "x,y,blob\n0.0,2.5,2\n-2.0,-2.0,0\n2.0,-2.0,1\n";
    let (_, labels) = load_distill_csv_str(csv, &teacher).unwrap();
    assert_eq!(labels.unwrap(), vec![2, 0, 1]);

    // No label column: unlabeled transfer rows.
    let csv = "x,y\n0.0,2.5\n-2.0,-2.0\n";
    let (rows, labels) = load_distill_csv_str(csv, &teacher).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(labels, None);

    // Unknown class and missing feature column are clear errors.
    let csv = "x,y,blob\n0.0,2.5,dog\n-2.0,-2.0,a\n";
    let err = load_distill_csv_str(csv, &teacher).unwrap_err().to_string();
    assert!(err.contains("dog"), "{err}");
    let csv = "x,blob\n0.0,c\n-2.0,a\n";
    let err = load_distill_csv_str(csv, &teacher).unwrap_err().to_string();
    assert!(err.contains("\"y\""), "{err}");
}

#[test]
fn distill_file_ensemble_gguf_plus_csv_to_student_files() {
    let (ensemble, inputs, labels) = train_teacher();
    let dir = temp_dir("file");
    let teacher_path = dir.join("teacher.gguf");
    save_ensemble_gguf(&teacher_path, &ensemble).unwrap();

    // Labeled CSV with class names, teacher label column name.
    let mut csv = String::from("x,y,blob\n");
    let names = ["a", "b", "c"];
    for (row, &label) in inputs.iter().zip(&labels) {
        csv.push_str(&format!("{},{},{}\n", row[0], row[1], names[label]));
    }
    let data_path = dir.join("data.csv");
    std::fs::write(&data_path, &csv).unwrap();

    let config = DistillConfig {
        epochs: 150,
        ..student_config()
    };
    for out_name in ["student.gguf", "student.bin", "student.json"] {
        let out_path = dir.join(out_name);
        let report = distill_file(&teacher_path, &data_path, &out_path, &config).unwrap();
        assert_eq!(report.teacher_kind, "ensemble");
        assert!(report.labels_used);
        assert!(report.teacher_bytes.unwrap() > 0);
        assert!(report.output_bytes.unwrap() > 0);
        assert!(
            report.agreement >= 0.90,
            "{out_name} agreement {}",
            report.agreement
        );
        // The student loads back as one ordinary MLP model file.
        let student = load_model_any(&out_path).unwrap();
        assert_eq!(student.sizes, vec![2, 8, 3], "{out_name}");
        assert_eq!(student.class_names, vec!["a", "b", "c"], "{out_name}");
        let (held_inputs, held_labels) = blobs(99, 30);
        assert!(
            student_accuracy(&student, &held_inputs, &held_labels) >= 0.88,
            "{out_name}"
        );
    }

    // Unlabeled CSV through the file path.
    let mut csv = String::from("x,y\n");
    for row in &inputs {
        csv.push_str(&format!("{},{}\n", row[0], row[1]));
    }
    let unlabeled_path = dir.join("unlabeled.csv");
    std::fs::write(&unlabeled_path, &csv).unwrap();
    let report = distill_file(
        &teacher_path,
        &unlabeled_path,
        dir.join("student-unlabeled.gguf"),
        &config,
    )
    .unwrap();
    assert!(!report.labels_used);
    assert_eq!(report.alpha_effective, 1.0);

    // Refuses to overwrite the teacher or the data.
    assert!(distill_file(&teacher_path, &data_path, &teacher_path, &config).is_err());
    assert!(distill_file(&teacher_path, &data_path, &data_path, &config).is_err());

    // load_teacher dispatches ensemble vs single by content.
    let teacher = load_teacher(&teacher_path).unwrap();
    assert_eq!(teacher.kind(), "ensemble");
    assert_eq!(teacher.members(), 3);
    let single = load_teacher(dir.join("student.gguf")).unwrap();
    assert_eq!(single.kind(), "single");
    assert_eq!(single.members(), 1);
    assert_eq!(single.input_dim(), 2);
    assert_eq!(single.output_dim(), 3);

    let _ = std::fs::remove_dir_all(&dir);
}
