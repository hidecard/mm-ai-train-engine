//! CSV / JSONL loader tests, including training a model from a real file.

use mm_ai_train_engine::data::DataLoader;
use mm_ai_train_engine::formats::{
    classification_from_csv, classification_from_csv_str, classification_from_csv_str_labeled,
    classification_from_jsonl_str, csv_columns, csv_feature_rows, regression_from_csv_str,
    regression_from_jsonl_str,
};
use mm_ai_train_engine::nn::{Activation, Mlp};
use mm_ai_train_engine::optim::AdamW;
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::train::{accuracy, train_epoch_classification};

#[test]
fn csv_classification_parses_and_selects_columns() {
    // Extra non-numeric column must be ignorable; quoted field with comma.
    let csv = "name,x1,x2,label\n\
               \"a,b\",0.0,0.0,0\n\
               c,0.0,1.0,1\n\
               d,1.0,0.0,1\n\
               e,1.0,1.0,0\n";
    let ds = classification_from_csv_str(csv, &["x1", "x2"], "label").unwrap();
    assert_eq!(ds.len(), 4);
    assert_eq!(ds.input_dim(), 2);
    assert!(ds.is_classification());
}

#[test]
fn csv_preserves_commas_in_quoted_labels() {
    let csv = "x,label\n1,\"red, green\"\n2,blue\n3,\"red, green\"\n";
    let (ds, names) = classification_from_csv_str_labeled(csv, &["x"], "label").unwrap();
    assert_eq!(names, ["red, green", "blue"]);
    assert_eq!(ds.labels(), &[0, 1, 0]);
}

#[test]
fn csv_skips_trailing_empty_rows() {
    let rows = csv_feature_rows("x,y\n1,2\n\n\n", &["x", "y"]).unwrap();
    assert_eq!(rows, [vec![1.0, 2.0]]);
}

#[test]
fn csv_trims_unquoted_fields_but_keeps_quoted_spaces() {
    let csv = " x ,\" y \"\n 1 , 2 \n";
    assert_eq!(csv_columns(csv).unwrap(), ["x", " y "]);
    assert_eq!(
        csv_feature_rows(csv, &["x", " y "]).unwrap(),
        [vec![1.0, 2.0]]
    );
}

#[test]
fn csv_header_only_has_columns_but_no_training_rows() {
    let csv = "x1,label\n";
    assert_eq!(csv_columns(csv).unwrap(), ["x1", "label"]);
    let err = classification_from_csv_str(csv, &["x1"], "label")
        .unwrap_err()
        .to_string();
    assert!(err.contains("at least one data row"), "{err}");
}

#[test]
fn csv_regression_parses() {
    let csv = "x,y\n1.0,2.0\n2.0,4.0\n3.0,6.0\n";
    let ds = regression_from_csv_str(csv, &["x"], &["y"]).unwrap();
    assert_eq!(ds.len(), 3);
    assert_eq!(ds.target_dim(), 1);
}

#[test]
fn csv_errors_are_clear() {
    let csv = "x1,x2,label\n0.0,1.0,1\n";
    // Missing column names the header.
    let err = classification_from_csv_str(csv, &["nope"], "label")
        .unwrap_err()
        .to_string();
    assert!(err.contains("nope") && err.contains("x1"), "{err}");
    // Bad number names the line and column.
    let bad = "x1,label\nabc,1\n";
    let err = classification_from_csv_str(bad, &["x1"], "label")
        .unwrap_err()
        .to_string();
    assert!(err.contains("line 2") && err.contains("x1"), "{err}");
    // Ragged row.
    let ragged = "x1,x2,label\n1.0,2.0\n";
    assert!(classification_from_csv_str(ragged, &["x1", "x2"], "label").is_err());
    // Non-integer label.
    let bad_label = "x1,label\n1.0,cat\n";
    assert!(classification_from_csv_str(bad_label, &["x1"], "label").is_err());
    // NaN feature rejected.
    let nan = "x1,label\nNaN,1\n";
    assert!(classification_from_csv_str(nan, &["x1"], "label").is_err());
}

#[test]
fn train_tiny_model_from_csv_file() {
    // Generate a 2-class CSV on disk, load it, and actually train.
    let mut rng = Rng::new(31);
    let mut csv = String::from("x1,x2,label\n");
    let mut flat = Vec::new();
    let mut labels = Vec::new();
    for (class, (cx, cy)) in [(-2.0f32, -2.0f32), (2.0, 2.0)].iter().enumerate() {
        for _ in 0..50 {
            let x = rng.normal_with(*cx, 0.5);
            let y = rng.normal_with(*cy, 0.5);
            csv.push_str(&format!("{x},{y},{class}\n"));
            flat.push(x);
            flat.push(y);
            labels.push(class);
        }
    }
    let path = std::env::temp_dir().join(format!(
        "mm-ai-train-engine-formats-test-{}.csv",
        std::process::id()
    ));
    std::fs::write(&path, &csv).unwrap();
    let dataset = classification_from_csv(&path, &["x1", "x2"], "label").unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(dataset.len(), 100);

    let mut loader = DataLoader::new(dataset, 16, true, 3).unwrap();
    let mut model = Mlp::new(&[2, 16, 2], Activation::Relu, &mut Rng::new(3)).unwrap();
    let mut optimizer = AdamW::new(0.01);
    let first = train_epoch_classification(&mut model, &mut loader, &mut optimizer).unwrap();
    let mut last = first;
    for _ in 0..29 {
        last = train_epoch_classification(&mut model, &mut loader, &mut optimizer).unwrap();
    }
    assert!(last < first / 5.0, "csv training loss {first} -> {last}");
    let acc = accuracy(&model, &flat, &labels).unwrap();
    assert!(acc > 0.95, "csv training accuracy {acc}");
}

#[test]
fn jsonl_classification_and_regression_parse() {
    let text = "{\"features\": [0.0, 0.0], \"label\": 0}\n\
                {\"features\": [0.0, 1.0], \"label\": 1}\n\
                \n\
                {\"features\": [1.0, 1.0], \"label\": 0}\n";
    let ds = classification_from_jsonl_str(text).unwrap();
    assert_eq!(ds.len(), 3);
    assert_eq!(ds.input_dim(), 2);

    let reg = "{\"features\": [1.0], \"target\": 2.0}\n\
               {\"features\": [2.0], \"target\": [4.0]}\n";
    let ds = regression_from_jsonl_str(reg).unwrap();
    assert_eq!(ds.len(), 2);
    assert_eq!(ds.target_dim(), 1);
}

#[test]
fn jsonl_errors_are_clear() {
    // Malformed JSON names the line.
    let err = classification_from_jsonl_str("{\"features\": [1.0], \"label\": 0}\nnot json\n")
        .unwrap_err()
        .to_string();
    assert!(err.contains("line 2"), "{err}");
    // Missing label.
    assert!(classification_from_jsonl_str("{\"features\": [1.0]}\n").is_err());
    // Non-integer label.
    assert!(classification_from_jsonl_str("{\"features\": [1.0], \"label\": 1.5}\n").is_err());
    // Ragged feature widths.
    assert!(classification_from_jsonl_str(
        "{\"features\": [1.0, 2.0], \"label\": 0}\n{\"features\": [1.0], \"label\": 1}\n"
    )
    .is_err());
    // Text records point at the train-text command.
    let err = classification_from_jsonl_str("{\"text\": \"hello\"}\n")
        .unwrap_err()
        .to_string();
    assert!(err.contains("train-text"), "{err}");
    let err = classification_from_jsonl_str("{\"question\": \"q\", \"answer\": \"a\"}\n")
        .unwrap_err()
        .to_string();
    assert!(err.contains("train-text"), "{err}");
}

#[test]
fn train_tiny_model_from_jsonl() {
    let mut rng = Rng::new(77);
    let mut text = String::new();
    for (class, (cx, cy)) in [(-2.0f32, 0.0f32), (2.0, 0.0)].iter().enumerate() {
        for _ in 0..40 {
            let x = rng.normal_with(*cx, 0.5);
            let y = rng.normal_with(*cy, 0.5);
            text.push_str(&format!(
                "{{\"features\": [{x}, {y}], \"label\": {class}}}\n"
            ));
        }
    }
    let dataset = classification_from_jsonl_str(&text).unwrap();
    let mut loader = DataLoader::new(dataset, 16, true, 9).unwrap();
    let mut model = Mlp::new(&[2, 16, 2], Activation::Relu, &mut Rng::new(9)).unwrap();
    let mut optimizer = AdamW::new(0.01);
    let first = train_epoch_classification(&mut model, &mut loader, &mut optimizer).unwrap();
    let mut last = first;
    for _ in 0..29 {
        last = train_epoch_classification(&mut model, &mut loader, &mut optimizer).unwrap();
    }
    assert!(last < first / 5.0, "jsonl training loss {first} -> {last}");
}

#[test]
fn csv_crlf_preserves_rows_and_labels() {
    let csv = "x1,x2,label\r\n0.0,0.0,0\r\n0.0,1.0,1\r\n1.0,1.0,0\r\n";
    let ds = classification_from_csv_str(csv, &["x1", "x2"], "label").unwrap();
    assert_eq!(
        ds.inputs(),
        &[vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]]
    );
    assert_eq!(ds.labels(), &[0, 1, 0]);
}

#[test]
fn jsonl_crlf_files_parse() {
    let jsonl = "{\"features\": [0.0], \"label\": 0}\r\n{\"features\": [1.0], \"label\": 1}\r\n";
    let ds = classification_from_jsonl_str(jsonl).unwrap();
    assert_eq!(ds.len(), 2);
}
