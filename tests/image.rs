//! Image-model tests: CNN learns synthetic shapes (held-out accuracy),
//! folder-per-class loading, checkpoint round-trip, and the CLI
//! train-image -> inspect -> predict-image flow.

use std::path::PathBuf;
use std::process::Command;

use mm_ai_train_engine::checkpoint::{
    load_any_model, load_image_model_any, save_image_model_any, AnyModelFile, ImageModelFile,
};
use mm_ai_train_engine::cnn::{Cnn, CnnConfig};
use mm_ai_train_engine::image::{self, GrayImage};
use mm_ai_train_engine::rng::Rng;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mm-ai-train-image-test-{}-{tag}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(args: &[&str]) -> (bool, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_mm-ai-train"))
        .args(args)
        .output()
        .unwrap();
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    (output.status.success(), text)
}

#[test]
fn cnn_learns_shapes_held_out_accuracy() {
    // Different generator seeds: test shapes are truly unseen.
    let train = image::synthetic_shapes(16, 50, 42);
    let test = image::synthetic_shapes(16, 30, 777);
    let config = CnnConfig {
        input_size: 16,
        channels1: 8,
        channels2: 16,
        num_classes: 3,
    };
    let mut model = Cnn::new(config, &mut Rng::new(42)).unwrap();
    let mut losses = Vec::new();
    let (loss, train_acc) = model
        .train(&train, 18, 32, 0.005, 42, |_, loss, _| losses.push(loss))
        .unwrap();
    let test_acc = model.accuracy(&test).unwrap();
    assert!(loss < losses[0] * 0.2, "loss {} -> {loss}", losses[0]);
    assert!(train_acc >= 0.95, "train accuracy {train_acc}");
    assert!(test_acc >= 0.90, "held-out accuracy {test_acc}");
}

#[test]
fn image_checkpoint_round_trip_bin_and_json() {
    let dir = temp_dir("checkpoint");
    let train = image::synthetic_shapes(12, 15, 3);
    let config = CnnConfig {
        input_size: 12,
        channels1: 4,
        channels2: 8,
        num_classes: 3,
    };
    let mut model = Cnn::new(config, &mut Rng::new(3)).unwrap();
    let (loss, acc) = model.train(&train, 5, 15, 0.005, 3, |_, _, _| {}).unwrap();
    let file = ImageModelFile {
        config,
        class_names: train.class_names.clone(),
        final_loss: loss,
        final_accuracy: Some(acc),
        train_images: train.len(),
        params: model.params().to_vec(),
    };
    let probe = &train.images[0];
    let expected = model.predict_proba(probe).unwrap();

    for name in ["shapes.bin", "shapes.json"] {
        let path = dir.join(name);
        save_image_model_any(&path, &file).unwrap();
        let loaded = load_image_model_any(&path).unwrap();
        assert_eq!(loaded.class_names, file.class_names);
        assert_eq!(loaded.config, config);
        let restored = loaded.to_cnn().unwrap();
        assert_eq!(restored.predict_proba(probe).unwrap(), expected);
        // load_any_model sniffs the image kind in both formats.
        match load_any_model(&path).unwrap() {
            AnyModelFile::Image(_) => {}
            _ => panic!("{name} not sniffed as image model"),
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Write a folder-per-class dataset of synthetic shapes as PGM files.
fn write_shape_folders(root: &std::path::Path, per_class: usize, seed: u64) {
    let dataset = image::synthetic_shapes(16, per_class, seed);
    for (i, pixels) in dataset.images.iter().enumerate() {
        let class = &dataset.class_names[dataset.labels[i]];
        let path = root.join(class).join(format!("img{i:03}.pgm"));
        let img = GrayImage::new(16, 16, pixels.clone()).unwrap();
        image::save_pgm(&path, &img).unwrap();
    }
}

#[test]
fn folder_dataset_loading() {
    let dir = temp_dir("folders");
    write_shape_folders(&dir, 4, 9);
    // A non-image file in a class folder is ignored.
    std::fs::write(dir.join("circle").join("notes.txt"), "hello").unwrap();
    let dataset = image::load_folder_dataset(&dir, 16).unwrap();
    assert_eq!(dataset.class_names, vec!["circle", "square", "triangle"]);
    assert_eq!(dataset.class_counts(), vec![4, 4, 4]);
    assert!(dataset.images.iter().all(|img| img.len() == 16 * 16));
    // Resize on load.
    let small = image::load_folder_dataset(&dir, 8).unwrap();
    assert!(small.images.iter().all(|img| img.len() == 64));
    // Errors: not a directory, too few classes.
    assert!(image::load_folder_dataset(dir.join("circle"), 16).is_err());
    assert!(image::load_folder_dataset(dir.join("nope"), 16).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_train_image_inspect_predict_image_round_trip() {
    let dir = temp_dir("cli");
    let data = dir.join("data");
    write_shape_folders(&data, 30, 42);
    let model = dir.join("shapes.bin");
    let (ok, out) = run(&[
        "train-image",
        "--data",
        data.to_str().unwrap(),
        "--epochs",
        "20",
        "--classes",
        "round,box,pointy",
        "--out",
        model.to_str().unwrap(),
    ]);
    assert!(ok, "train-image failed:\n{out}");
    assert!(out.contains("90 images, 3 classes"), "{out}");
    assert!(out.contains("validation accuracy:"), "{out}");
    assert!(out.contains("saved model to"), "{out}");

    let (ok, out) = run(&["inspect", "--model", model.to_str().unwrap()]);
    assert!(ok, "inspect failed:\n{out}");
    assert!(out.contains("image-classification (small CNN)"), "{out}");
    assert!(out.contains("classes: round, box, pointy"), "{out}");

    // Predict a fresh circle (held-out generator seed).
    let probe_set = image::synthetic_shapes(16, 1, 12345);
    let probe = dir.join("probe.pgm");
    image::save_pgm(
        &probe,
        &GrayImage::new(16, 16, probe_set.images[0].clone()).unwrap(),
    )
    .unwrap();
    let (ok, out) = run(&[
        "predict-image",
        "--model",
        model.to_str().unwrap(),
        "--input",
        probe.to_str().unwrap(),
    ]);
    assert!(ok, "predict-image failed:\n{out}");
    assert!(out.contains("prediction: round"), "{out}");
    assert!(out.contains("probabilities:"), "{out}");

    // Export bin -> json, predict from JSON gives the same class.
    let exported = dir.join("shapes.json");
    let (ok, out) = run(&[
        "export",
        "--model",
        model.to_str().unwrap(),
        "--out",
        exported.to_str().unwrap(),
    ]);
    assert!(ok, "export failed:\n{out}");
    assert!(out.contains("CNN config + class names"), "{out}");
    let (ok, out) = run(&[
        "predict-image",
        "--model",
        exported.to_str().unwrap(),
        "--input",
        probe.to_str().unwrap(),
    ]);
    assert!(ok, "predict-image (json) failed:\n{out}");
    assert!(out.contains("prediction: round"), "{out}");

    // Wrong-kind pointers.
    let (ok, out) = run(&[
        "predict",
        "--model",
        model.to_str().unwrap(),
        "--input",
        "1,2",
    ]);
    assert!(!ok && out.contains("use `predict-image`"), "{out}");
    let (ok, out) = run(&["chat", "--model", model.to_str().unwrap()]);
    assert!(!ok && out.contains("use `predict-image`"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_demo_image_reports_held_out_accuracy() {
    let (ok, out) = run(&["demo-image", "--epochs", "12"]);
    assert!(ok, "demo-image failed:\n{out}");
    assert!(out.contains("held-out test accuracy:"), "{out}");
    // Parse the percentage and require it to be high.
    let line = out
        .lines()
        .find(|l| l.contains("held-out test accuracy:"))
        .unwrap();
    let pct: f64 = line
        .split(':')
        .nth(1)
        .unwrap()
        .trim()
        .trim_end_matches(|c: char| c == '%' || c.is_whitespace() || c == ')')
        .split('%')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(pct >= 90.0, "demo held-out accuracy {pct}%:\n{out}");
}
