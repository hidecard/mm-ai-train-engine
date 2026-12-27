//! ONNX export for [`Mlp`] (own std-only protobuf writer + reader).
//!
//! Emits a real ONNX `ModelProto` (protobuf wire format, written by hand —
//! zero crates) that standard ONNX runtimes can load:
//!
//! ```text
//! ir_version = 7, opset_import = { domain: "ai.onnx", version: 13 }
//! producer_name = "mm-ai-train-engine", producer_version = crate version
//! graph "mmte_mlp":
//!   input  "input"  : float32 [batch, input_dim]    (dim_param "batch")
//!   output "output" : float32 [batch, output_dim]   (dim_param "batch")
//!   per layer i:  Gemm(input, layer{i}.weight, layer{i}.bias, transB=1)
//!                 + Relu/Tanh/Sigmoid after every hidden layer
//!   optional final Softmax(axis=1) when `softmax` is requested
//!   initializers: layer{i}.weight float32 [out, in] (raw_data),
//!                 layer{i}.bias   float32 [out]     (raw_data)
//! ```
//!
//! Weight layout: internally [`crate::nn::Linear`] stores `W` as
//! `[in, out]` and computes `y = x @ W + b`. The exported initializer is
//! the transpose, `[out, in]` (the usual `Linear` weight shape), and the
//! `Gemm` node sets `transB=1`, so the graph computes
//! `Y = X @ W_exported^T + b` — identical math, identical values.
//!
//! Output semantics: by default the graph outputs **raw logits** (or
//! regression values), exactly like [`Mlp::predict`]. Pass
//! `softmax = true` for a classification model to append
//! `Softmax(axis=1)` so the output is class probabilities instead. That
//! requires `output_dim >= 2`; a single-output binary model would need a
//! sigmoid head, which this exporter deliberately does not guess at.
//!
//! Ensembles: ONNX export of an [`crate::ensemble::EnsembleModel`]
//! is **first member only** ([`export_ensemble_onnx_first_member`]).
//! There is no averaged-ensemble ONNX graph in this engine, and the
//! export never pretends otherwise: the returned
//! [`EnsembleOnnxExport::warning`], the model `doc_string`, and
//! `mmte.ensemble_*` metadata all state how many members were
//! omitted. Use the GGUF bundle for real ensemble prediction.
//!
//! Honest limits: MLP only (no GPT/CNN), float32 only, opset 13 only,
//! static feature/output dims with a dynamic batch dim. All three
//! [`Activation`] variants map to a same-named ONNX op
//! (`Relu`/`Tanh`/`Sigmoid`); the match is exhaustive, so adding a new
//! activation variant is a compile error here until its ONNX mapping (or
//! an explicit export error) is decided — an unmappable activation can
//! never be silently exported as something else.
//!
//! [`parse_onnx_model`] is a minimal protobuf reader for the subset of
//! ONNX this module writes (plus `float_data` tensors and unknown-field
//! skipping). It exists so exports can be validated by parsing them back;
//! it is not a general ONNX importer and does not execute graphs.
//!
//! # Example
//!
//! ```rust
//! use mm_ai_train_engine::nn::{Activation, Mlp};
//! use mm_ai_train_engine::onnx::{export_mlp_onnx, parse_onnx_model};
//! use mm_ai_train_engine::rng::Rng;
//!
//! let model = Mlp::new(&[2, 8, 3], Activation::Relu, &mut Rng::new(1)).unwrap();
//! let bytes = export_mlp_onnx(&model, true).unwrap(); // softmax head
//! let parsed = parse_onnx_model(&bytes).unwrap();
//! assert_eq!(parsed.ir_version, 7);
//! assert_eq!(parsed.opsets[0].version, 13);
//! let ops: Vec<&str> = parsed.graph.nodes.iter().map(|n| n.op_type.as_str()).collect();
//! assert_eq!(ops, ["Gemm", "Relu", "Gemm", "Softmax"]);
//! ```

use crate::ensemble::EnsembleModel;
use crate::error::{shape_err, Error, Result};
use crate::nn::{Activation, Mlp};

/// ONNX IR version written by this exporter (broad runtime support,
/// pairs with opset 13).
pub const ONNX_IR_VERSION: i64 = 7;
/// `ai.onnx` opset version written by this exporter.
pub const ONNX_OPSET_VERSION: i64 = 13;
/// Operator-set domain written in `opset_import`.
pub const ONNX_DOMAIN: &str = "ai.onnx";
/// Graph input tensor name.
pub const INPUT_NAME: &str = "input";
/// Graph output tensor name.
pub const OUTPUT_NAME: &str = "output";
/// Graph name.
pub const GRAPH_NAME: &str = "mmte_mlp";

// ONNX TensorProto.DataType: FLOAT = 1.
const DATA_TYPE_FLOAT: i64 = 1;
// ONNX AttributeProto.AttributeType: INT = 2.
const ATTR_TYPE_INT: i64 = 2;

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

/// Export an [`Mlp`] as ONNX `ModelProto` bytes (see module docs).
///
/// `softmax = false` exports raw logits / regression values (same numbers
/// as [`Mlp::predict`]); `softmax = true` appends `Softmax(axis=1)` so
/// the output is class probabilities and requires `output_dim >= 2`.
///
/// Errors (never panics) on an internally inconsistent model — layer
/// chain / param shape / data-length mismatches, which can only arise if
/// the public param fields were mutated after construction — on
/// non-finite weights, and on `softmax` with a single output.
pub fn export_mlp_onnx(model: &Mlp, softmax: bool) -> Result<Vec<u8>> {
    export_mlp_onnx_with(model, softmax, None, &[])
}

/// A first-member-only ONNX export of an ensemble (see
/// [`export_ensemble_onnx_first_member`]).
#[derive(Debug, Clone)]
pub struct EnsembleOnnxExport {
    pub bytes: Vec<u8>,
    /// Always 0: the member actually exported.
    pub exported_member: usize,
    /// Members in the source ensemble.
    pub total_members: usize,
    /// Members NOT in the ONNX graph (`total_members - 1`).
    pub omitted_members: usize,
    /// Human-readable honesty warning for CLI/app display. The same
    /// text is embedded in the ONNX `doc_string` and in the
    /// `mmte.ensemble_warning` metadata entry.
    pub warning: String,
}

/// Export an ensemble to ONNX as **member 0 only** — explicitly not
/// an averaged ensemble graph (this engine does not emit one; the
/// GGUF bundle is the ensemble artifact).
///
/// The warning is returned in [`EnsembleOnnxExport::warning`] and
/// embedded in the file (`doc_string` +
/// `mmte.ensemble_members` / `mmte.ensemble_exported_member` /
/// `mmte.ensemble_omitted_members` / `mmte.ensemble_warning`
/// metadata, plus member 0's `mmte.standardization.mean` / `.std`
/// as comma-separated floats), so it survives the file being copied
/// away from the export log. A single-member ensemble omits nothing
/// and the warning says so.
///
/// Input/output semantics match [`export_mlp_onnx`] for member 0
/// alone: the graph takes already-standardized features (member 0's
/// mean/std, in metadata) and outputs member 0's raw logits /
/// regression values — regression outputs are not un-standardized
/// and classification probabilities are not ensemble-averaged.
/// `softmax = true` appends the Softmax head and is classification
/// only; asking for it on a regression ensemble is an error rather
/// than a silently wrong graph.
pub fn export_ensemble_onnx_first_member(
    model: &EnsembleModel,
    softmax: bool,
) -> Result<EnsembleOnnxExport> {
    model.validate()?;
    let first = &model.members[0];
    if softmax && !first.classification {
        return shape_err(
            "onnx export: softmax head is for classification ensembles;              this is a regression ensemble (export raw outputs instead)",
        );
    }
    let total_members = model.members.len();
    let omitted_members = total_members - 1;
    let warning = if omitted_members == 0 {
        "ONNX export contains the ensemble's only member (member 0 of 1); \
         nothing was omitted. Input must be standardized with member 0's \
         mean/std (mmte.standardization.* metadata)."
            .to_string()
    } else {
        format!(
            "WARNING: ONNX export contains ONLY member 0 of {total_members} ensemble \
             members ({omitted_members} omitted). It is NOT the averaged ensemble \
             prediction and will differ from the GGUF bundle. Input must be \
             standardized with member 0's mean/std (mmte.standardization.* metadata)."
        )
    };
    let join_f32 = |values: &[f32]| {
        values
            .iter()
            .map(|v| format!("{v:?}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    let extra_metadata: Vec<(String, String)> = vec![
        ("mmte.ensemble".into(), "true".into()),
        ("mmte.ensemble_members".into(), total_members.to_string()),
        ("mmte.ensemble_exported_member".into(), "0".into()),
        (
            "mmte.ensemble_omitted_members".into(),
            omitted_members.to_string(),
        ),
        ("mmte.ensemble_warning".into(), warning.clone()),
        ("mmte.standardization.mean".into(), join_f32(&first.mean)),
        ("mmte.standardization.std".into(), join_f32(&first.std)),
    ];
    let mlp = first.to_mlp()?;
    let bytes = export_mlp_onnx_with(&mlp, softmax, Some(&warning), &extra_metadata)?;
    Ok(EnsembleOnnxExport {
        bytes,
        exported_member: 0,
        total_members,
        omitted_members,
        warning,
    })
}

fn export_mlp_onnx_with(
    model: &Mlp,
    softmax: bool,
    doc_override: Option<&str>,
    extra_metadata: &[(String, String)],
) -> Result<Vec<u8>> {
    let layers = model.layers();
    if layers.is_empty() {
        return shape_err("onnx export: model has no layers");
    }
    if softmax && model.output_dim() < 2 {
        return shape_err(format!(
            "onnx export: softmax head needs output_dim >= 2, got {} \
             (a single-output binary model needs a sigmoid head; export raw logits instead)",
            model.output_dim()
        ));
    }
    if layers[0].in_features != model.input_dim()
        || layers[layers.len() - 1].out_features != model.output_dim()
    {
        return shape_err(format!(
            "onnx export: layer chain {}..{} does not match input_dim {} / output_dim {}",
            layers[0].in_features,
            layers[layers.len() - 1].out_features,
            model.input_dim(),
            model.output_dim()
        ));
    }

    // Validate every layer and collect transposed weights + biases.
    let params = model.params();
    let mut initializers: Vec<Vec<u8>> = Vec::with_capacity(layers.len() * 2);
    for (i, layer) in layers.iter().enumerate() {
        if layer.in_features == 0 || layer.out_features == 0 {
            return shape_err(format!(
                "onnx export: layer{i} has a zero dimension ({} -> {})",
                layer.in_features, layer.out_features
            ));
        }
        if i > 0 && layers[i - 1].out_features != layer.in_features {
            return shape_err(format!(
                "onnx export: layer{} outputs {} but layer{i} expects {} inputs",
                i - 1,
                layers[i - 1].out_features,
                layer.in_features
            ));
        }
        let weight = params.get(layer.weight_idx).ok_or_else(|| {
            Error::ShapeMismatch(format!(
                "onnx export: layer{i} weight_idx {} out of range ({} params)",
                layer.weight_idx,
                params.len()
            ))
        })?;
        let bias = params.get(layer.bias_idx).ok_or_else(|| {
            Error::ShapeMismatch(format!(
                "onnx export: layer{i} bias_idx {} out of range ({} params)",
                layer.bias_idx,
                params.len()
            ))
        })?;
        if weight.shape != [layer.in_features, layer.out_features]
            || weight.data.len() != layer.in_features * layer.out_features
        {
            return shape_err(format!(
                "onnx export: layer{i} weight shape {:?} / {} values, expected [{}, {}]",
                weight.shape,
                weight.data.len(),
                layer.in_features,
                layer.out_features
            ));
        }
        if bias.shape != [layer.out_features] || bias.data.len() != layer.out_features {
            return shape_err(format!(
                "onnx export: layer{i} bias shape {:?} / {} values, expected [{}]",
                bias.shape,
                bias.data.len(),
                layer.out_features
            ));
        }
        for (kind, data) in [("weight", &weight.data), ("bias", &bias.data)] {
            if let Some(bad) = data.iter().find(|v| !v.is_finite()) {
                return shape_err(format!(
                    "onnx export: layer{i} {kind} contains a non-finite value ({bad}); \
                     refusing to export a broken model"
                ));
            }
        }
        // Transpose [in, out] -> [out, in] for Gemm with transB=1.
        let (inn, out) = (layer.in_features, layer.out_features);
        let mut transposed = vec![0.0f32; inn * out];
        for r in 0..inn {
            for c in 0..out {
                transposed[c * inn + r] = weight.data[r * out + c];
            }
        }
        initializers.push(tensor_proto(
            &format!("layer{i}.weight"),
            &[out as i64, inn as i64],
            &transposed,
        ));
        initializers.push(tensor_proto(
            &format!("layer{i}.bias"),
            &[out as i64],
            &bias.data,
        ));
    }

    // Nodes: Gemm (+ activation on hidden layers), optional Softmax.
    let act_op = activation_op(model.activation());
    let mut nodes: Vec<Vec<u8>> = Vec::new();
    let mut prev = INPUT_NAME.to_string();
    let last = layers.len() - 1;
    for i in 0..layers.len() {
        let gemm_out = if i == last {
            if softmax {
                "logits".to_string()
            } else {
                OUTPUT_NAME.to_string()
            }
        } else {
            format!("layer{i}_pre_activation")
        };
        nodes.push(node_proto(
            "Gemm",
            &format!("layer{i}_gemm"),
            &[
                &prev,
                &format!("layer{i}.weight"),
                &format!("layer{i}.bias"),
            ],
            &[&gemm_out],
            &[attribute_int("transB", 1)],
        ));
        if i != last {
            let act_out = format!("layer{i}_hidden");
            nodes.push(node_proto(
                act_op,
                &format!("layer{i}_{}", model.activation().name()),
                &[&gemm_out],
                &[&act_out],
                &[],
            ));
            prev = act_out;
        }
    }
    if softmax {
        nodes.push(node_proto(
            "Softmax",
            "softmax",
            &["logits"],
            &[OUTPUT_NAME],
            &[attribute_int("axis", 1)],
        ));
    }

    // GraphProto: node=1, name=2, initializer=5, input=11, output=12.
    // (Initializers are intentionally not repeated in graph input: with
    // ir_version >= 4 they are not graph inputs.)
    let mut graph = PbWriter::new();
    for node in &nodes {
        graph.bytes_field(1, node);
    }
    graph.string_field(2, GRAPH_NAME);
    for init in &initializers {
        graph.bytes_field(5, init);
    }
    graph.bytes_field(11, &value_info_proto(INPUT_NAME, model.input_dim()));
    graph.bytes_field(12, &value_info_proto(OUTPUT_NAME, model.output_dim()));

    // OperatorSetIdProto: domain=1, version=2.
    let mut opset = PbWriter::new();
    opset.string_field(1, ONNX_DOMAIN);
    opset.varint_field(2, ONNX_OPSET_VERSION as u64);

    let sizes = model
        .sizes()
        .iter()
        .map(|n| n.to_string())
        .collect::<Vec<_>>()
        .join("x");
    let doc = match doc_override {
        Some(doc) => doc,
        None if softmax => "Mm AI Train Engine MLP export. Output is softmax class probabilities.",
        None => "Mm AI Train Engine MLP export. Output is raw logits / regression values.",
    };

    // ModelProto: ir_version=1, producer_name=2, producer_version=3,
    // doc_string=6, graph=7, opset_import=8, metadata_props=14.
    let mut model_proto = PbWriter::new();
    model_proto.varint_field(1, ONNX_IR_VERSION as u64);
    model_proto.string_field(2, "mm-ai-train-engine");
    model_proto.string_field(3, env!("CARGO_PKG_VERSION"));
    model_proto.string_field(6, doc);
    model_proto.bytes_field(7, &graph.buf);
    model_proto.bytes_field(8, &opset.buf);
    for (key, value) in [
        ("mmte.sizes", sizes),
        ("mmte.activation", model.activation().name().to_string()),
        ("mmte.softmax", softmax.to_string()),
    ] {
        model_proto.bytes_field(14, &string_string_entry(&key, &value));
    }
    for (key, value) in extra_metadata {
        model_proto.bytes_field(14, &string_string_entry(key, value));
    }
    Ok(model_proto.buf)
}

/// ONNX op name for a hidden-layer activation. Exhaustive on purpose:
/// every current variant has an exact ONNX equivalent.
fn activation_op(activation: Activation) -> &'static str {
    match activation {
        Activation::Relu => "Relu",
        Activation::Tanh => "Tanh",
        Activation::Sigmoid => "Sigmoid",
    }
}

// ---------------------------------------------------------------------------
// Protobuf wire writer (varint / length-delimited / fixed32)
// ---------------------------------------------------------------------------

struct PbWriter {
    buf: Vec<u8>,
}

impl PbWriter {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn varint(&mut self, mut value: u64) {
        loop {
            let byte = (value & 0x7f) as u8;
            value >>= 7;
            if value == 0 {
                self.buf.push(byte);
                return;
            }
            self.buf.push(byte | 0x80);
        }
    }

    fn tag(&mut self, field: u32, wire_type: u32) {
        self.varint(((field as u64) << 3) | wire_type as u64);
    }

    /// Varint field (wire type 0). Signed values pass through `as u64`
    /// (two's complement), matching protobuf int64 encoding.
    fn varint_field(&mut self, field: u32, value: u64) {
        self.tag(field, 0);
        self.varint(value);
    }

    /// Length-delimited field (wire type 2): strings, bytes, embedded
    /// messages and packed repeated fields all use this.
    fn bytes_field(&mut self, field: u32, bytes: &[u8]) {
        self.tag(field, 2);
        self.varint(bytes.len() as u64);
        self.buf.extend_from_slice(bytes);
    }

    fn string_field(&mut self, field: u32, s: &str) {
        self.bytes_field(field, s.as_bytes());
    }

    /// Packed repeated int64 field.
    fn packed_i64_field(&mut self, field: u32, values: &[i64]) {
        let mut packed = PbWriter::new();
        for &v in values {
            packed.varint(v as u64);
        }
        self.bytes_field(field, &packed.buf);
    }

    /// Fixed32 value (wire type 5 payload): little-endian 4 bytes. Used
    /// to build the `raw_data` payload of float32 tensors.
    fn fixed32(&mut self, value: f32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }
}

/// TensorProto: dims=1 (packed int64), data_type=2, name=8, raw_data=9.
fn tensor_proto(name: &str, dims: &[i64], values: &[f32]) -> Vec<u8> {
    let mut raw = PbWriter::new();
    for &v in values {
        raw.fixed32(v);
    }
    let mut w = PbWriter::new();
    w.packed_i64_field(1, dims);
    w.varint_field(2, DATA_TYPE_FLOAT as u64);
    w.string_field(8, name);
    w.bytes_field(9, &raw.buf);
    w.buf
}

/// AttributeProto (int): name=1, i=3, type=20.
fn attribute_int(name: &str, value: i64) -> Vec<u8> {
    let mut w = PbWriter::new();
    w.string_field(1, name);
    w.varint_field(3, value as u64);
    w.varint_field(20, ATTR_TYPE_INT as u64);
    w.buf
}

/// NodeProto: input=1, output=2, name=3, op_type=4, attribute=5.
fn node_proto(
    op_type: &str,
    name: &str,
    inputs: &[&str],
    outputs: &[&str],
    attributes: &[Vec<u8>],
) -> Vec<u8> {
    let mut w = PbWriter::new();
    for input in inputs {
        w.string_field(1, input);
    }
    for output in outputs {
        w.string_field(2, output);
    }
    w.string_field(3, name);
    w.string_field(4, op_type);
    for attr in attributes {
        w.bytes_field(5, attr);
    }
    w.buf
}

/// ValueInfoProto for a float32 `[batch, dim]` tensor:
/// name=1, type=2 (TypeProto.tensor_type=1 -> elem_type=1, shape=2 ->
/// TensorShapeProto.dim=1 -> Dimension dim_value=1 / dim_param=2).
fn value_info_proto(name: &str, dim: usize) -> Vec<u8> {
    let mut batch = PbWriter::new();
    batch.string_field(2, "batch");
    let mut feature = PbWriter::new();
    feature.varint_field(1, dim as u64);
    let mut shape = PbWriter::new();
    shape.bytes_field(1, &batch.buf);
    shape.bytes_field(1, &feature.buf);
    let mut tensor_type = PbWriter::new();
    tensor_type.varint_field(1, DATA_TYPE_FLOAT as u64);
    tensor_type.bytes_field(2, &shape.buf);
    let mut type_proto = PbWriter::new();
    type_proto.bytes_field(1, &tensor_type.buf);
    let mut w = PbWriter::new();
    w.string_field(1, name);
    w.bytes_field(2, &type_proto.buf);
    w.buf
}

/// StringStringEntryProto: key=1, value=2.
fn string_string_entry(key: &str, value: &str) -> Vec<u8> {
    let mut w = PbWriter::new();
    w.string_field(1, key);
    w.string_field(2, value);
    w.buf
}

// ---------------------------------------------------------------------------
// Minimal protobuf reader (validation / parse-back)
// ---------------------------------------------------------------------------

/// One `opset_import` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxOpset {
    pub domain: String,
    pub version: i64,
}

/// One node attribute (int/float scalars and lists; other kinds are
/// skipped by the reader).
#[derive(Debug, Clone, PartialEq)]
pub struct OnnxAttribute {
    pub name: String,
    pub i: Option<i64>,
    pub f: Option<f32>,
    pub ints: Vec<i64>,
    pub floats: Vec<f32>,
}

/// One graph node.
#[derive(Debug, Clone, PartialEq)]
pub struct OnnxNode {
    pub op_type: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attributes: Vec<OnnxAttribute>,
}

impl OnnxNode {
    /// Integer attribute by name, if present.
    pub fn attr_int(&self, name: &str) -> Option<i64> {
        self.attributes
            .iter()
            .find(|a| a.name == name)
            .and_then(|a| a.i)
    }
}

/// One initializer tensor, values decoded from `raw_data` (float32) or
/// `float_data`.
#[derive(Debug, Clone, PartialEq)]
pub struct OnnxTensor {
    pub name: String,
    pub dims: Vec<i64>,
    pub data_type: i32,
    pub values: Vec<f32>,
}

/// One dimension of a [`OnnxValueInfo`] shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OnnxDim {
    /// Fixed size (`dim_value`).
    Value(i64),
    /// Symbolic size (`dim_param`, e.g. `"batch"`).
    Param(String),
    /// Dimension present but neither value nor param set.
    Unknown,
}

/// Graph input/output declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxValueInfo {
    pub name: String,
    /// Tensor element type (1 = float32), if declared.
    pub elem_type: Option<i32>,
    pub dims: Vec<OnnxDim>,
}

/// The parsed graph.
#[derive(Debug, Clone, PartialEq)]
pub struct OnnxGraph {
    pub name: String,
    pub nodes: Vec<OnnxNode>,
    pub initializers: Vec<OnnxTensor>,
    pub inputs: Vec<OnnxValueInfo>,
    pub outputs: Vec<OnnxValueInfo>,
}

/// A parsed ONNX `ModelProto` (subset; see module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct OnnxModel {
    pub ir_version: i64,
    pub producer_name: String,
    pub producer_version: String,
    pub domain: String,
    pub model_version: i64,
    pub doc_string: String,
    pub opsets: Vec<OnnxOpset>,
    pub metadata: Vec<(String, String)>,
    pub graph: OnnxGraph,
}

fn onnx_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Checkpoint(format!("onnx: {}", msg.into())))
}

/// Cap on repeated-message counts (nodes, initializers, ...). Each
/// entry can be 2 bytes on the wire but ~100 bytes parsed, so an
/// uncapped count amplifies a small file ~50x in memory. This
/// engine exports tiny MLP graphs; 1M entries is far beyond that.
const MAX_ITEMS: usize = 1_000_000;

fn check_items<T>(items: &[T], what: &str) -> Result<()> {
    if items.len() >= MAX_ITEMS {
        return onnx_err(format!("too many {what} (limit {MAX_ITEMS})"));
    }
    Ok(())
}

struct PbReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> PbReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn varint(&mut self) -> Result<u64> {
        let mut value: u64 = 0;
        for i in 0..10 {
            let byte = *self
                .buf
                .get(self.pos)
                .ok_or_else(|| Error::Checkpoint("onnx: truncated varint".into()))?;
            self.pos += 1;
            if i == 9 && byte > 1 {
                return onnx_err("varint overflows 64 bits");
            }
            value |= ((byte & 0x7f) as u64) << (7 * i);
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        onnx_err("varint is longer than 10 bytes")
    }

    /// Next `(field_number, wire_type)`.
    fn tag(&mut self) -> Result<(u32, u32)> {
        let raw = self.varint()?;
        let field = raw >> 3;
        if field == 0 || field > (1 << 29) - 1 {
            return onnx_err(format!("invalid field number {field}"));
        }
        Ok((field as u32, (raw & 0x7) as u32))
    }

    fn bytes(&mut self) -> Result<&'a [u8]> {
        let len = self.varint()?;
        let len = usize::try_from(len)
            .map_err(|_| Error::Checkpoint("onnx: length does not fit usize".into()))?;
        if len > self.remaining() {
            return onnx_err(format!(
                "length-delimited field of {len} bytes exceeds {} remaining",
                self.remaining()
            ));
        }
        let out = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(out)
    }

    fn string(&mut self) -> Result<String> {
        let bytes = self.bytes()?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|_| Error::Checkpoint("onnx: string field is not valid UTF-8".into()))
    }

    fn fixed32(&mut self) -> Result<f32> {
        if self.remaining() < 4 {
            return onnx_err("truncated fixed32");
        }
        let v = f32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }

    /// Skip one field payload of the given wire type. Groups (3/4) and
    /// reserved types (6/7) are rejected.
    fn skip(&mut self, wire_type: u32) -> Result<()> {
        match wire_type {
            0 => {
                self.varint()?;
            }
            1 => {
                if self.remaining() < 8 {
                    return onnx_err("truncated fixed64");
                }
                self.pos += 8;
            }
            2 => {
                self.bytes()?;
            }
            5 => {
                self.fixed32()?;
            }
            other => return onnx_err(format!("unsupported wire type {other}")),
        }
        Ok(())
    }

    /// Read a packed (wire 2) or single (wire 0) repeated int64 field,
    /// appending to `out`.
    fn packed_or_single_i64(&mut self, wire_type: u32, out: &mut Vec<i64>) -> Result<()> {
        match wire_type {
            0 => out.push(self.varint()? as i64),
            2 => {
                let bytes = self.bytes()?;
                let mut sub = PbReader::new(bytes);
                while sub.remaining() > 0 {
                    // Cap during the loop, not after: packed varints
                    // are 1 byte each but i64s in memory (8x).
                    if out.len() >= MAX_ITEMS {
                        return onnx_err(format!("packed int64 field exceeds {MAX_ITEMS} values"));
                    }
                    out.push(sub.varint()? as i64);
                }
            }
            other => return onnx_err(format!("int64 field with wire type {other}")),
        }
        Ok(())
    }

    /// Read a packed (wire 2) or single (wire 5) repeated float field,
    /// appending to `out`.
    fn packed_or_single_f32(&mut self, wire_type: u32, out: &mut Vec<f32>) -> Result<()> {
        match wire_type {
            5 => out.push(self.fixed32()?),
            2 => {
                let bytes = self.bytes()?;
                if bytes.len() % 4 != 0 {
                    return onnx_err("packed float field length is not a multiple of 4");
                }
                if out.len() + bytes.len() / 4 > MAX_ITEMS {
                    return onnx_err(format!("packed float field exceeds {MAX_ITEMS} values"));
                }
                for chunk in bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                }
            }
            other => return onnx_err(format!("float field with wire type {other}")),
        }
        Ok(())
    }
}

/// Parse ONNX `ModelProto` bytes (subset; see module docs). Unknown
/// fields are skipped; malformed wire data is an error, never a panic.
pub fn parse_onnx_model(bytes: &[u8]) -> Result<OnnxModel> {
    let mut r = PbReader::new(bytes);
    let mut model = OnnxModel {
        ir_version: 0,
        producer_name: String::new(),
        producer_version: String::new(),
        domain: String::new(),
        model_version: 0,
        doc_string: String::new(),
        opsets: Vec::new(),
        metadata: Vec::new(),
        graph: OnnxGraph {
            name: String::new(),
            nodes: Vec::new(),
            initializers: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        },
    };
    let mut have_graph = false;
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 0) => model.ir_version = r.varint()? as i64,
            (2, 2) => model.producer_name = r.string()?,
            (3, 2) => model.producer_version = r.string()?,
            (4, 2) => model.domain = r.string()?,
            (5, 0) => model.model_version = r.varint()? as i64,
            (6, 2) => model.doc_string = r.string()?,
            (7, 2) => {
                if have_graph {
                    return onnx_err("model has more than one graph");
                }
                have_graph = true;
                model.graph = parse_graph(r.bytes()?)?;
            }
            (8, 2) => {
                check_items(&model.opsets, "opsets")?;
                model.opsets.push(parse_opset(r.bytes()?)?);
            }
            (14, 2) => {
                check_items(&model.metadata, "metadata entries")?;
                model.metadata.push(parse_string_string_entry(r.bytes()?)?);
            }
            _ => r.skip(wire)?,
        }
    }
    if !have_graph {
        return onnx_err("model has no graph");
    }
    Ok(model)
}

fn parse_opset(bytes: &[u8]) -> Result<OnnxOpset> {
    let mut r = PbReader::new(bytes);
    let mut opset = OnnxOpset {
        domain: String::new(),
        version: 0,
    };
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => opset.domain = r.string()?,
            (2, 0) => opset.version = r.varint()? as i64,
            _ => r.skip(wire)?,
        }
    }
    Ok(opset)
}

fn parse_string_string_entry(bytes: &[u8]) -> Result<(String, String)> {
    let mut r = PbReader::new(bytes);
    let (mut key, mut value) = (String::new(), String::new());
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => key = r.string()?,
            (2, 2) => value = r.string()?,
            _ => r.skip(wire)?,
        }
    }
    Ok((key, value))
}

fn parse_graph(bytes: &[u8]) -> Result<OnnxGraph> {
    let mut r = PbReader::new(bytes);
    let mut graph = OnnxGraph {
        name: String::new(),
        nodes: Vec::new(),
        initializers: Vec::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
    };
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => {
                check_items(&graph.nodes, "graph nodes")?;
                graph.nodes.push(parse_node(r.bytes()?)?);
            }
            (2, 2) => graph.name = r.string()?,
            (5, 2) => {
                check_items(&graph.initializers, "initializers")?;
                graph.initializers.push(parse_tensor(r.bytes()?)?);
            }
            (11, 2) => {
                check_items(&graph.inputs, "graph inputs")?;
                graph.inputs.push(parse_value_info(r.bytes()?)?);
            }
            (12, 2) => {
                check_items(&graph.outputs, "graph outputs")?;
                graph.outputs.push(parse_value_info(r.bytes()?)?);
            }
            _ => r.skip(wire)?,
        }
    }
    Ok(graph)
}

fn parse_node(bytes: &[u8]) -> Result<OnnxNode> {
    let mut r = PbReader::new(bytes);
    let mut node = OnnxNode {
        op_type: String::new(),
        name: String::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        attributes: Vec::new(),
    };
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => {
                check_items(&node.inputs, "node inputs")?;
                node.inputs.push(r.string()?);
            }
            (2, 2) => {
                check_items(&node.outputs, "node outputs")?;
                node.outputs.push(r.string()?);
            }
            (3, 2) => node.name = r.string()?,
            (4, 2) => node.op_type = r.string()?,
            (5, 2) => {
                check_items(&node.attributes, "node attributes")?;
                node.attributes.push(parse_attribute(r.bytes()?)?);
            }
            _ => r.skip(wire)?,
        }
    }
    Ok(node)
}

fn parse_attribute(bytes: &[u8]) -> Result<OnnxAttribute> {
    let mut r = PbReader::new(bytes);
    let mut attr = OnnxAttribute {
        name: String::new(),
        i: None,
        f: None,
        ints: Vec::new(),
        floats: Vec::new(),
    };
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => attr.name = r.string()?,
            (2, 5) => attr.f = Some(r.fixed32()?),
            (3, 0) => attr.i = Some(r.varint()? as i64),
            (7, _) => r.packed_or_single_f32(wire, &mut attr.floats)?,
            (8, _) => r.packed_or_single_i64(wire, &mut attr.ints)?,
            _ => r.skip(wire)?,
        }
    }
    if attr.ints.len() > MAX_ITEMS || attr.floats.len() > MAX_ITEMS {
        return onnx_err(format!(
            "attribute {:?} has too many values (limit {MAX_ITEMS})",
            attr.name
        ));
    }
    Ok(attr)
}

fn parse_tensor(bytes: &[u8]) -> Result<OnnxTensor> {
    let mut r = PbReader::new(bytes);
    let mut tensor = OnnxTensor {
        name: String::new(),
        dims: Vec::new(),
        data_type: 0,
        values: Vec::new(),
    };
    let mut raw_values: Vec<f32> = Vec::new();
    let mut float_values: Vec<f32> = Vec::new();
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, _) => r.packed_or_single_i64(wire, &mut tensor.dims)?,
            (2, 0) => tensor.data_type = r.varint()? as i32,
            (4, _) => r.packed_or_single_f32(wire, &mut float_values)?,
            (8, 2) => tensor.name = r.string()?,
            (9, 2) => {
                let raw = r.bytes()?;
                if raw.len() % 4 != 0 {
                    return onnx_err(format!(
                        "tensor {:?} raw_data length {} is not a multiple of 4",
                        tensor.name,
                        raw.len()
                    ));
                }
                for chunk in raw.chunks_exact(4) {
                    raw_values.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                }
            }
            _ => r.skip(wire)?,
        }
    }
    if tensor.dims.len() > 128 {
        return onnx_err(format!(
            "tensor {:?} has {} dims (limit 128)",
            tensor.name,
            tensor.dims.len()
        ));
    }
    if !raw_values.is_empty() && !float_values.is_empty() {
        return onnx_err(format!(
            "tensor {:?} has both raw_data and float_data",
            tensor.name
        ));
    }
    tensor.values = if raw_values.is_empty() {
        float_values
    } else {
        raw_values
    };
    Ok(tensor)
}

fn parse_value_info(bytes: &[u8]) -> Result<OnnxValueInfo> {
    let mut r = PbReader::new(bytes);
    let mut info = OnnxValueInfo {
        name: String::new(),
        elem_type: None,
        dims: Vec::new(),
    };
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => info.name = r.string()?,
            (2, 2) => parse_type_proto(r.bytes()?, &mut info)?,
            _ => r.skip(wire)?,
        }
    }
    Ok(info)
}

/// TypeProto: tensor_type=1 -> elem_type=1, shape=2 -> dim=1 repeated.
fn parse_type_proto(bytes: &[u8], info: &mut OnnxValueInfo) -> Result<()> {
    let mut r = PbReader::new(bytes);
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => {
                let mut t = PbReader::new(r.bytes()?);
                while t.remaining() > 0 {
                    let (f, w) = t.tag()?;
                    match (f, w) {
                        (1, 0) => info.elem_type = Some(t.varint()? as i32),
                        (2, 2) => {
                            let mut shape = PbReader::new(t.bytes()?);
                            while shape.remaining() > 0 {
                                let (f, w) = shape.tag()?;
                                match (f, w) {
                                    (1, 2) => {
                                        if info.dims.len() >= 128 {
                                            return onnx_err(
                                                "value info shape has too many dims (limit 128)",
                                            );
                                        }
                                        info.dims.push(parse_dimension(shape.bytes()?)?);
                                    }
                                    _ => shape.skip(w)?,
                                }
                            }
                        }
                        _ => t.skip(w)?,
                    }
                }
            }
            _ => r.skip(wire)?,
        }
    }
    Ok(())
}

/// TensorShapeProto.Dimension: dim_value=1, dim_param=2.
fn parse_dimension(bytes: &[u8]) -> Result<OnnxDim> {
    let mut r = PbReader::new(bytes);
    let mut dim = OnnxDim::Unknown;
    while r.remaining() > 0 {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 0) => dim = OnnxDim::Value(r.varint()? as i64),
            (2, 2) => dim = OnnxDim::Param(r.string()?),
            _ => r.skip(wire)?,
        }
    }
    Ok(dim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varint_round_trip_including_negative_i64() {
        for value in [0u64, 1, 127, 128, 300, 1 << 32, u64::MAX, -1i64 as u64] {
            let mut w = PbWriter::new();
            w.varint(value);
            let mut r = PbReader::new(&w.buf);
            assert_eq!(r.varint().unwrap(), value);
            assert_eq!(r.remaining(), 0);
        }
        // -1 as int64 is the canonical 10-byte two's-complement varint.
        let mut w = PbWriter::new();
        w.varint_field(3, -1i64 as u64);
        assert_eq!(w.buf.len(), 11);
    }

    #[test]
    fn reader_rejects_truncated_and_overlong_varints() {
        assert!(PbReader::new(&[0x80]).varint().is_err());
        assert!(PbReader::new(&[0xff; 11]).varint().is_err());
        assert!(PbReader::new(&[]).varint().is_err());
    }

    #[test]
    fn reader_skips_unknown_fields_of_every_wire_type() {
        // Model with unknown fields (varint, fixed64, bytes, fixed32)
        // around a minimal graph; groups/reserved wire types error.
        let mut graph = PbWriter::new();
        graph.string_field(2, "g");
        let mut w = PbWriter::new();
        w.varint_field(99, 12345);
        w.tag(98, 1);
        w.buf.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        w.bytes_field(97, b"skip me");
        w.tag(96, 5);
        w.fixed32(2.5);
        w.bytes_field(7, &graph.buf);
        let model = parse_onnx_model(&w.buf).unwrap();
        assert_eq!(model.graph.name, "g");

        let mut bad = PbWriter::new();
        bad.tag(99, 6); // reserved wire type
        assert!(parse_onnx_model(&bad.buf).is_err());
    }

    #[test]
    fn tensor_reader_accepts_float_data_and_unpacked_dims() {
        // Hand-built TensorProto: dims unpacked, float_data packed.
        let mut w = PbWriter::new();
        w.varint_field(1, 2);
        w.varint_field(1, 1);
        w.varint_field(2, DATA_TYPE_FLOAT as u64);
        let mut packed = PbWriter::new();
        packed.fixed32(1.5);
        packed.fixed32(-2.25);
        w.bytes_field(4, &packed.buf);
        w.string_field(8, "t");
        let tensor = parse_tensor(&w.buf).unwrap();
        assert_eq!(tensor.dims, [2, 1]);
        assert_eq!(tensor.data_type, 1);
        assert_eq!(tensor.values, [1.5, -2.25]);
    }

    #[test]
    fn activation_mapping_is_exact() {
        assert_eq!(activation_op(Activation::Relu), "Relu");
        assert_eq!(activation_op(Activation::Tanh), "Tanh");
        assert_eq!(activation_op(Activation::Sigmoid), "Sigmoid");
    }
}
