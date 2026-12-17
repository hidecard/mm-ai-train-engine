//! ONNX export end-to-end: export an MLP, parse the protobuf back with
//! the crate's own reader, and check structure, exact weight round-trip,
//! and that a hand-run forward pass over the parsed graph reproduces
//! `Mlp::predict` (raw logits and softmax probabilities).

use mm_ai_train_engine::nn::{Activation, Mlp};
use mm_ai_train_engine::onnx::{
    export_mlp_onnx, parse_onnx_model, OnnxDim, OnnxModel, ONNX_DOMAIN, ONNX_IR_VERSION,
    ONNX_OPSET_VERSION,
};
use mm_ai_train_engine::rng::Rng;

/// Deterministic model with non-zero biases (init biases are zero, which
/// would hide a dropped/mis-wired bias initializer).
fn sample_model(sizes: &[usize], activation: Activation) -> Mlp {
    let mut model = Mlp::new(sizes, activation, &mut Rng::new(42)).unwrap();
    for (i, param) in model.params_mut().iter_mut().enumerate() {
        if param.name.ends_with(".bias") {
            for (j, v) in param.data.iter_mut().enumerate() {
                *v = 0.05 * (i as f32 + 1.0) - 0.01 * j as f32;
            }
        }
    }
    model
}

fn ops(model: &OnnxModel) -> Vec<&str> {
    model
        .graph
        .nodes
        .iter()
        .map(|n| n.op_type.as_str())
        .collect()
}

/// Hand-run the parsed graph for one input row: Gemm (transB), the
/// activation op, optional Softmax. This is the semantic check that the
/// exported graph computes what `Mlp::predict` computes.
fn run_parsed_graph(model: &OnnxModel, input: &[f32]) -> Vec<f32> {
    let init = |name: &str| {
        model
            .graph
            .initializers
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing initializer {name}"))
    };
    let mut tensors: Vec<(String, Vec<f32>)> = vec![("input".to_string(), input.to_vec())];
    let get = |tensors: &Vec<(String, Vec<f32>)>, name: &str| -> Vec<f32> {
        tensors
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("missing tensor {name}"))
            .1
            .clone()
    };
    for node in &model.graph.nodes {
        let out = match node.op_type.as_str() {
            "Gemm" => {
                assert_eq!(node.attr_int("transB"), Some(1));
                let x = get(&tensors, &node.inputs[0]);
                let w = init(&node.inputs[1]); // [out, in]
                let b = init(&node.inputs[2]);
                let (out_dim, in_dim) = (w.dims[0] as usize, w.dims[1] as usize);
                assert_eq!(x.len(), in_dim);
                (0..out_dim)
                    .map(|c| {
                        b.values[c]
                            + (0..in_dim)
                                .map(|r| x[r] * w.values[c * in_dim + r])
                                .sum::<f32>()
                    })
                    .collect()
            }
            "Relu" => get(&tensors, &node.inputs[0])
                .iter()
                .map(|v| v.max(0.0))
                .collect(),
            "Tanh" => get(&tensors, &node.inputs[0])
                .iter()
                .map(|v| v.tanh())
                .collect(),
            "Sigmoid" => get(&tensors, &node.inputs[0])
                .iter()
                .map(|v| 1.0 / (1.0 + (-v).exp()))
                .collect(),
            "Softmax" => {
                assert_eq!(node.attr_int("axis"), Some(1));
                let x = get(&tensors, &node.inputs[0]);
                let max = x.iter().copied().fold(f32::MIN, f32::max);
                let exps: Vec<f32> = x.iter().map(|v| (v - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                exps.iter().map(|v| v / sum).collect()
            }
            other => panic!("unexpected op {other}"),
        };
        tensors.push((node.outputs[0].clone(), out));
    }
    get(&tensors, "output")
}

#[test]
fn xor_mlp_export_structure_and_io_dims() {
    let model = sample_model(&[2, 16, 1], Activation::Tanh);
    let bytes = export_mlp_onnx(&model, false).unwrap();
    println!("xor [2,16,1] onnx size: {} bytes", bytes.len());
    let parsed = parse_onnx_model(&bytes).unwrap();

    assert_eq!(parsed.ir_version, ONNX_IR_VERSION);
    assert_eq!(parsed.ir_version, 7);
    assert_eq!(parsed.producer_name, "mm-ai-train-engine");
    assert_eq!(parsed.producer_version, env!("CARGO_PKG_VERSION"));
    assert_eq!(parsed.opsets.len(), 1);
    assert_eq!(parsed.opsets[0].domain, ONNX_DOMAIN);
    assert_eq!(parsed.opsets[0].domain, "ai.onnx");
    assert_eq!(parsed.opsets[0].version, ONNX_OPSET_VERSION);
    assert_eq!(parsed.opsets[0].version, 13);
    assert!(parsed
        .metadata
        .contains(&("mmte.sizes".to_string(), "2x16x1".to_string())));
    assert!(parsed
        .metadata
        .contains(&("mmte.activation".to_string(), "tanh".to_string())));
    assert!(parsed
        .metadata
        .contains(&("mmte.softmax".to_string(), "false".to_string())));

    assert_eq!(parsed.graph.name, "mmte_mlp");
    assert_eq!(ops(&parsed), ["Gemm", "Tanh", "Gemm"]);
    let names: Vec<&str> = parsed.graph.nodes.iter().map(|n| n.name.as_str()).collect();
    assert_eq!(names, ["layer0_gemm", "layer0_tanh", "layer1_gemm"]);
    // Wiring: input -> gemm -> tanh -> gemm -> output.
    assert_eq!(
        parsed.graph.nodes[0].inputs,
        ["input", "layer0.weight", "layer0.bias"]
    );
    assert_eq!(parsed.graph.nodes[0].outputs, ["layer0_pre_activation"]);
    assert_eq!(parsed.graph.nodes[1].inputs, ["layer0_pre_activation"]);
    assert_eq!(parsed.graph.nodes[1].outputs, ["layer0_hidden"]);
    assert_eq!(
        parsed.graph.nodes[2].inputs,
        ["layer0_hidden", "layer1.weight", "layer1.bias"]
    );
    assert_eq!(parsed.graph.nodes[2].outputs, ["output"]);
    for node in [&parsed.graph.nodes[0], &parsed.graph.nodes[2]] {
        assert_eq!(node.attr_int("transB"), Some(1));
        assert_eq!(node.attributes.len(), 1);
    }
    assert!(parsed.graph.nodes[1].attributes.is_empty());

    // Only the true input is a graph input (initializers are not).
    assert_eq!(parsed.graph.inputs.len(), 1);
    let input = &parsed.graph.inputs[0];
    assert_eq!(input.name, "input");
    assert_eq!(input.elem_type, Some(1)); // float32
    assert_eq!(
        input.dims,
        [OnnxDim::Param("batch".to_string()), OnnxDim::Value(2)]
    );
    assert_eq!(parsed.graph.outputs.len(), 1);
    let output = &parsed.graph.outputs[0];
    assert_eq!(output.name, "output");
    assert_eq!(output.elem_type, Some(1));
    assert_eq!(
        output.dims,
        [OnnxDim::Param("batch".to_string()), OnnxDim::Value(1)]
    );

    // Initializers: [out, in] weights + [out] biases, float32.
    let inits = &parsed.graph.initializers;
    assert_eq!(inits.len(), 4);
    assert_eq!(inits[0].name, "layer0.weight");
    assert_eq!(inits[0].dims, [16, 2]);
    assert_eq!(inits[1].name, "layer0.bias");
    assert_eq!(inits[1].dims, [16]);
    assert_eq!(inits[2].name, "layer1.weight");
    assert_eq!(inits[2].dims, [1, 16]);
    assert_eq!(inits[3].name, "layer1.bias");
    assert_eq!(inits[3].dims, [1]);
    assert!(inits.iter().all(|t| t.data_type == 1));
}

#[test]
fn weights_round_trip_exactly_transposed() {
    let model = sample_model(&[3, 5, 4, 2], Activation::Relu);
    let parsed = parse_onnx_model(&export_mlp_onnx(&model, false).unwrap()).unwrap();
    for (i, layer) in model.layers().iter().enumerate() {
        let (inn, out) = (layer.in_features, layer.out_features);
        let weight = &model.params()[layer.weight_idx];
        let bias = &model.params()[layer.bias_idx];
        let w_init = &parsed.graph.initializers[2 * i];
        let b_init = &parsed.graph.initializers[2 * i + 1];
        assert_eq!(w_init.dims, [out as i64, inn as i64]);
        assert_eq!(w_init.values.len(), inn * out);
        for r in 0..inn {
            for c in 0..out {
                // Bit-exact: exported[c, r] == internal[r, c].
                assert_eq!(
                    w_init.values[c * inn + r].to_bits(),
                    weight.data[r * out + c].to_bits(),
                    "layer{i} weight[{r},{c}]"
                );
            }
        }
        assert_eq!(b_init.dims, [out as i64]);
        for (got, want) in b_init.values.iter().zip(&bias.data) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }
}

#[test]
fn parsed_graph_reproduces_predict_for_each_activation() {
    for (activation, op) in [
        (Activation::Relu, "Relu"),
        (Activation::Tanh, "Tanh"),
        (Activation::Sigmoid, "Sigmoid"),
    ] {
        let model = sample_model(&[3, 6, 5, 2], activation);
        let parsed = parse_onnx_model(&export_mlp_onnx(&model, false).unwrap()).unwrap();
        assert_eq!(ops(&parsed), ["Gemm", op, "Gemm", op, "Gemm"]);
        let inputs = [0.5f32, -1.25, 2.0, 0.0, 0.75, -0.5];
        let expected = model.predict(&inputs, 2).unwrap();
        for row in 0..2 {
            let got = run_parsed_graph(&parsed, &inputs[row * 3..row * 3 + 3]);
            for (g, e) in got.iter().zip(&expected[row * 2..row * 2 + 2]) {
                assert!(
                    (g - e).abs() < 1e-5,
                    "{activation:?} row {row}: graph {g} vs predict {e}"
                );
            }
        }
    }
}

#[test]
fn single_layer_model_has_no_activation_node() {
    let model = sample_model(&[4, 3], Activation::Relu);
    let parsed = parse_onnx_model(&export_mlp_onnx(&model, false).unwrap()).unwrap();
    assert_eq!(ops(&parsed), ["Gemm"]);
    assert_eq!(parsed.graph.nodes[0].outputs, ["output"]);
    let expected = model.predict(&[1.0, 0.0, -1.0, 0.5], 1).unwrap();
    let got = run_parsed_graph(&parsed, &[1.0, 0.0, -1.0, 0.5]);
    for (g, e) in got.iter().zip(&expected) {
        assert!((g - e).abs() < 1e-5);
    }
}

#[test]
fn softmax_flag_adds_final_softmax_node() {
    let model = sample_model(&[2, 8, 3], Activation::Relu);
    let raw = parse_onnx_model(&export_mlp_onnx(&model, false).unwrap()).unwrap();
    let prob_bytes = export_mlp_onnx(&model, true).unwrap();
    println!(
        "classifier [2,8,3] softmax onnx size: {} bytes",
        prob_bytes.len()
    );
    let prob = parse_onnx_model(&prob_bytes).unwrap();

    assert_eq!(ops(&raw), ["Gemm", "Relu", "Gemm"]);
    assert_eq!(ops(&prob), ["Gemm", "Relu", "Gemm", "Softmax"]);
    assert_eq!(prob.graph.nodes.len(), raw.graph.nodes.len() + 1);
    let softmax = prob.graph.nodes.last().unwrap();
    assert_eq!(softmax.name, "softmax");
    assert_eq!(softmax.inputs, ["logits"]);
    assert_eq!(softmax.outputs, ["output"]);
    assert_eq!(softmax.attr_int("axis"), Some(1));
    // The last Gemm feeds "logits" instead of "output" when softmax is on.
    assert_eq!(prob.graph.nodes[2].outputs, ["logits"]);
    assert!(prob
        .metadata
        .contains(&("mmte.softmax".to_string(), "true".to_string())));

    // Probabilities: sum to 1 and match softmax(predict logits).
    let input = [0.25f32, -0.75];
    let logits = model.predict(&input, 1).unwrap();
    let max = logits.iter().copied().fold(f32::MIN, f32::max);
    let exps: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let got = run_parsed_graph(&prob, &input);
    assert!((got.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    for (g, e) in got.iter().zip(exps.iter().map(|v| v / sum)) {
        assert!((g - e).abs() < 1e-5, "prob {g} vs {e}");
    }
    // Raw export gives the logits themselves.
    let got_raw = run_parsed_graph(&raw, &input);
    for (g, e) in got_raw.iter().zip(&logits) {
        assert!((g - e).abs() < 1e-5);
    }
}

#[test]
fn export_is_deterministic() {
    let model = sample_model(&[2, 8, 3], Activation::Sigmoid);
    assert_eq!(
        export_mlp_onnx(&model, true).unwrap(),
        export_mlp_onnx(&model, true).unwrap()
    );
}

#[test]
fn export_rejects_softmax_single_output_and_non_finite() {
    let xor = sample_model(&[2, 16, 1], Activation::Tanh);
    let err = export_mlp_onnx(&xor, true).unwrap_err();
    assert!(err.to_string().contains("softmax"), "{err}");
    // Raw-logit export of the same model is fine.
    assert!(export_mlp_onnx(&xor, false).is_ok());

    let mut broken = sample_model(&[2, 4, 2], Activation::Relu);
    broken.params_mut()[0].data[0] = f32::NAN;
    let err = export_mlp_onnx(&broken, false).unwrap_err();
    assert!(err.to_string().contains("non-finite"), "{err}");

    let mut broken = sample_model(&[2, 4, 2], Activation::Relu);
    broken.params_mut()[1].data[0] = f32::INFINITY; // bias
    assert!(export_mlp_onnx(&broken, false).is_err());
}

#[test]
fn export_rejects_mutated_param_shape() {
    let mut model = sample_model(&[2, 4, 2], Activation::Relu);
    model.params_mut()[0].shape = vec![4, 2]; // transposed shape, same len
    let err = export_mlp_onnx(&model, false).unwrap_err();
    assert!(err.to_string().contains("layer0 weight"), "{err}");

    let mut model = sample_model(&[2, 4, 2], Activation::Relu);
    model.params_mut()[0].data.pop();
    assert!(export_mlp_onnx(&model, false).is_err());
}

#[test]
fn parse_rejects_garbage_and_truncation() {
    assert!(parse_onnx_model(&[]).is_err()); // no graph
    assert!(parse_onnx_model(&[0xff, 0xff, 0xff]).is_err());
    assert!(parse_onnx_model(b"not a protobuf at all").is_err());

    let model = sample_model(&[2, 8, 3], Activation::Relu);
    let bytes = export_mlp_onnx(&model, true).unwrap();
    for cut in [1, bytes.len() / 2, bytes.len() - 1] {
        assert!(
            parse_onnx_model(&bytes[..cut]).is_err(),
            "truncated at {cut} must error"
        );
    }
    // Trailing garbage after a valid model is also an error.
    let mut with_garbage = bytes.clone();
    with_garbage.push(0xff);
    assert!(parse_onnx_model(&with_garbage).is_err());
}
