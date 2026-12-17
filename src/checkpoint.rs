//! Checkpoint save/load in this engine's own binary format.
//!
//! Format v1 (all integers little-endian):
//!
//! ```text
//! magic        4 bytes   "MMP1"
//! version      u32       = 1
//! num_params   u32
//! per parameter:
//!   name_len   u32
//!   name       name_len bytes (UTF-8)
//!   ndim       u32
//!   dims       ndim * u32
//!   numel      u32       (must equal product of dims)
//!   data       numel * f32 (little-endian)
//! ```
//!
//! Loading validates the magic, version, every parameter name and shape
//! against the destination model, and rejects trailing bytes — a checkpoint
//! for a different architecture fails loudly instead of silently corrupting
//! weights.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use crate::error::{Error, Result};
use crate::nn::{Activation, Mlp, Param};
use crate::rng::Rng;

const MAGIC: &[u8; 4] = b"MMP1";
const VERSION: u32 = 1;

/// Save all parameters to `path`.
pub fn save_params(path: impl AsRef<Path>, params: &[Param]) -> Result<()> {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&VERSION.to_le_bytes());
    buf.extend_from_slice(&(params.len() as u32).to_le_bytes());
    for param in params {
        let name = param.name.as_bytes();
        buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
        buf.extend_from_slice(name);
        buf.extend_from_slice(&(param.shape.len() as u32).to_le_bytes());
        for &dim in &param.shape {
            buf.extend_from_slice(&(dim as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(param.data.len() as u32).to_le_bytes());
        for &v in &param.data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    create_parent_dirs(path.as_ref())?;
    let mut file = File::create(path)?;
    file.write_all(&buf)?;
    Ok(())
}

pub(crate) fn create_parent_dirs(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

/// Load parameters from `path` into `params`, which must already have the
/// same names and shapes (e.g. a freshly built model of the same
/// architecture). Gradients are zeroed on load.
pub fn load_params(path: impl AsRef<Path>, params: &mut [Param]) -> Result<()> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    let mut cursor = Cursor {
        bytes: &bytes,
        pos: 0,
    };

    let magic = cursor.take(4)?;
    if magic != MAGIC {
        return Err(Error::Checkpoint(format!(
            "bad magic {magic:?}, expected MMP1"
        )));
    }
    let version = cursor.u32()?;
    if version != VERSION {
        return Err(Error::Checkpoint(format!(
            "unsupported checkpoint version {version}"
        )));
    }
    let num_params = cursor.u32()? as usize;
    if num_params != params.len() {
        return Err(Error::Checkpoint(format!(
            "checkpoint has {num_params} params, model has {}",
            params.len()
        )));
    }
    for param in params.iter_mut() {
        let name_len = cursor.u32()? as usize;
        let name_bytes = cursor.take(name_len)?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| Error::Checkpoint("param name is not valid UTF-8".into()))?
            .to_owned();
        if name != param.name {
            return Err(Error::Checkpoint(format!(
                "param name mismatch: checkpoint has {name:?}, model expects {:?}",
                param.name
            )));
        }
        let ndim = cursor.u32()? as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(cursor.u32()? as usize);
        }
        if shape != param.shape {
            return Err(Error::Checkpoint(format!(
                "param {name} shape mismatch: checkpoint {shape:?}, model {:?}",
                param.shape
            )));
        }
        let numel = cursor.u32()? as usize;
        if numel != param.data.len() {
            return Err(Error::Checkpoint(format!(
                "param {name} numel mismatch: checkpoint {numel}, model {}",
                param.data.len()
            )));
        }
        for slot in param.data.iter_mut() {
            *slot = cursor.f32()?;
        }
        param.zero_grad();
    }
    if cursor.pos != bytes.len() {
        return Err(Error::Checkpoint(format!(
            "{} trailing bytes after checkpoint",
            bytes.len() - cursor.pos
        )));
    }
    Ok(())
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        if self.pos + n > self.bytes.len() {
            return Err(Error::Checkpoint(
                "unexpected end of checkpoint file".into(),
            ));
        }
        let slice = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn f64(&mut self) -> Result<f64> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_owned())
            .map_err(|_| Error::Checkpoint("invalid UTF-8 string in model file".into()))
    }

    fn string_list(&mut self) -> Result<Vec<String>> {
        let count = self.u32()? as usize;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.string()?);
        }
        Ok(out)
    }

    fn f32_list(&mut self) -> Result<Vec<f32>> {
        let count = self.u32()? as usize;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.f32()?);
        }
        Ok(out)
    }

    fn f32(&mut self) -> Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::{Activation, Mlp};
    use crate::rng::Rng;

    fn temp_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "mm-ai-train-engine-test-{}-{tag}.ckpt",
            std::process::id()
        ))
    }

    #[test]
    fn checkpoint_round_trip_restores_weights_exactly() {
        let path = temp_path("roundtrip");
        let original = Mlp::new(&[3, 8, 2], Activation::Relu, &mut Rng::new(17)).unwrap();
        save_params(&path, original.params()).unwrap();

        // Different seed => different weights, then load overwrites them.
        let mut restored = Mlp::new(&[3, 8, 2], Activation::Relu, &mut Rng::new(999)).unwrap();
        assert_ne!(original.params()[0].data, restored.params()[0].data);
        load_params(&path, restored.params_mut()).unwrap();
        for (a, b) in original.params().iter().zip(restored.params()) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.shape, b.shape);
            assert_eq!(a.data, b.data);
        }
        let inputs = [0.1, -0.2, 0.3, 1.0, 0.0, -1.0];
        assert_eq!(
            original.predict(&inputs, 2).unwrap(),
            restored.predict(&inputs, 2).unwrap()
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn checkpoint_rejects_wrong_architecture_and_garbage() {
        let path = temp_path("mismatch");
        let model = Mlp::new(&[3, 8, 2], Activation::Relu, &mut Rng::new(17)).unwrap();
        save_params(&path, model.params()).unwrap();
        let mut other = Mlp::new(&[3, 4, 2], Activation::Relu, &mut Rng::new(17)).unwrap();
        assert!(load_params(&path, other.params_mut()).is_err());
        let _ = std::fs::remove_file(&path);

        let garbage = temp_path("garbage");
        std::fs::write(&garbage, b"not a checkpoint").unwrap();
        let mut model2 = Mlp::new(&[3, 8, 2], Activation::Relu, &mut Rng::new(17)).unwrap();
        assert!(load_params(&garbage, model2.params_mut()).is_err());
        let _ = std::fs::remove_file(&garbage);
    }
}

// ---------------------------------------------------------- model file (CLI)
//
// The `mm-ai-train` tool saves a richer "model file" (magic "MMT1") that wraps
// the parameters with everything predict/inspect need: architecture,
// activation, task, feature names, label name, class names, feature
// standardization (mean/std), and final training metrics. Layout (LE):
//   magic "MMT1", version u32, classification u8, activation u8 (0/1/2),
//   sizes: u32 count + u32 each, feature_names: string list,
//   label_name: string, class_names: string list, output_names: string list,
//   mean: f32 list, std: f32 list, final_loss f64,
//   has_accuracy u8, final_accuracy f64 (0 if absent),
//   params: u32 count, then per param as in the MMP1 format above.

const MODEL_MAGIC: &[u8; 4] = b"MMT1";
const MODEL_VERSION: u32 = 1;

/// A trained model plus its metadata, as saved by the `mm-ai-train` CLI.
#[derive(Debug, Clone)]
pub struct ModelFile {
    pub sizes: Vec<usize>,
    pub activation: Activation,
    pub classification: bool,
    pub feature_names: Vec<String>,
    pub label_name: String,
    pub class_names: Vec<String>,
    /// User-defined regression output names (e.g. ["price"]); empty for
    /// classification, where `class_names` is the output specification.
    pub output_names: Vec<String>,
    /// Per-feature standardization mean (applied before the network).
    pub mean: Vec<f32>,
    /// Per-feature standardization std (never zero; 1.0 for constant features).
    pub std: Vec<f32>,
    /// Regression target standardization (empty for classification);
    /// predictions are un-standardized with these before display.
    pub target_mean: Vec<f32>,
    pub target_std: Vec<f32>,
    pub final_loss: f64,
    pub final_accuracy: Option<f64>,
    pub params: Vec<Param>,
}

impl ModelFile {
    pub fn param_count(&self) -> usize {
        self.params.iter().map(|p| p.numel()).sum()
    }

    /// Rebuild the MLP with these weights.
    pub fn to_mlp(&self) -> Result<Mlp> {
        let mut model = Mlp::new(&self.sizes, self.activation, &mut Rng::new(0))?;
        if model.params().len() != self.params.len() {
            return Err(Error::Checkpoint(format!(
                "model file has {} params, architecture {:?} needs {}",
                self.params.len(),
                self.sizes,
                model.params().len()
            )));
        }
        for (dst, src) in model.params_mut().iter_mut().zip(&self.params) {
            if dst.name != src.name || dst.shape != src.shape {
                return Err(Error::Checkpoint(format!(
                    "param mismatch: file has {} {:?}, architecture expects {} {:?}",
                    src.name, src.shape, dst.name, dst.shape
                )));
            }
            dst.data.copy_from_slice(&src.data);
            dst.zero_grad();
        }
        Ok(model)
    }

    /// Convert raw network outputs to display values: for regression,
    /// undo target standardization; classification logits pass through.
    pub fn display_outputs(&self, outputs: &[f32]) -> Vec<f32> {
        if self.classification || self.target_mean.len() != outputs.len() {
            return outputs.to_vec();
        }
        outputs
            .iter()
            .zip(&self.target_mean)
            .zip(&self.target_std)
            .map(|((v, m), s)| v * s + m)
            .collect()
    }

    /// Standardize one raw feature row with the stored mean/std.
    pub fn standardize(&self, row: &[f32]) -> Result<Vec<f32>> {
        if row.len() != self.mean.len() {
            return Err(Error::ShapeMismatch(format!(
                "expected {} features {:?}, got {} values",
                self.mean.len(),
                self.feature_names,
                row.len()
            )));
        }
        Ok(row
            .iter()
            .zip(&self.mean)
            .zip(&self.std)
            .map(|((x, m), s)| (x - m) / s)
            .collect())
    }
}

fn write_string(buf: &mut Vec<u8>, value: &str) {
    buf.extend_from_slice(&(value.len() as u32).to_le_bytes());
    buf.extend_from_slice(value.as_bytes());
}

fn write_string_list(buf: &mut Vec<u8>, values: &[String]) {
    buf.extend_from_slice(&(values.len() as u32).to_le_bytes());
    for value in values {
        write_string(buf, value);
    }
}

fn write_f32_list(buf: &mut Vec<u8>, values: &[f32]) {
    buf.extend_from_slice(&(values.len() as u32).to_le_bytes());
    for value in values {
        buf.extend_from_slice(&value.to_le_bytes());
    }
}

/// Save a [`ModelFile`] to `path`.
pub fn save_model(path: impl AsRef<Path>, model: &ModelFile) -> Result<()> {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(MODEL_MAGIC);
    buf.extend_from_slice(&MODEL_VERSION.to_le_bytes());
    buf.push(model.classification as u8);
    buf.push(match model.activation {
        Activation::Relu => 0,
        Activation::Tanh => 1,
        Activation::Sigmoid => 2,
    });
    buf.extend_from_slice(&(model.sizes.len() as u32).to_le_bytes());
    for &size in &model.sizes {
        buf.extend_from_slice(&(size as u32).to_le_bytes());
    }
    write_string_list(&mut buf, &model.feature_names);
    write_string(&mut buf, &model.label_name);
    write_string_list(&mut buf, &model.class_names);
    write_string_list(&mut buf, &model.output_names);
    write_f32_list(&mut buf, &model.mean);
    write_f32_list(&mut buf, &model.std);
    write_f32_list(&mut buf, &model.target_mean);
    write_f32_list(&mut buf, &model.target_std);
    buf.extend_from_slice(&model.final_loss.to_le_bytes());
    buf.push(model.final_accuracy.is_some() as u8);
    buf.extend_from_slice(&model.final_accuracy.unwrap_or(0.0).to_le_bytes());
    buf.extend_from_slice(&(model.params.len() as u32).to_le_bytes());
    for param in &model.params {
        write_string(&mut buf, &param.name);
        buf.extend_from_slice(&(param.shape.len() as u32).to_le_bytes());
        for &dim in &param.shape {
            buf.extend_from_slice(&(dim as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(param.data.len() as u32).to_le_bytes());
        for &v in &param.data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    create_parent_dirs(path.as_ref())?;
    let mut file = File::create(path)?;
    file.write_all(&buf)?;
    Ok(())
}

/// Load a [`ModelFile`] saved by [`save_model`].
pub fn load_model(path: impl AsRef<Path>) -> Result<ModelFile> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    let mut cursor = Cursor {
        bytes: &bytes,
        pos: 0,
    };
    let magic = cursor.take(4)?;
    if magic != MODEL_MAGIC {
        return Err(Error::Checkpoint(format!(
            "bad magic {magic:?}, expected MMT1 model file"
        )));
    }
    let version = cursor.u32()?;
    if version != MODEL_VERSION {
        return Err(Error::Checkpoint(format!(
            "unsupported model file version {version}"
        )));
    }
    let classification = cursor.u8()? != 0;
    let activation = match cursor.u8()? {
        0 => Activation::Relu,
        1 => Activation::Tanh,
        2 => Activation::Sigmoid,
        other => {
            return Err(Error::Checkpoint(format!(
                "unknown activation code {other}"
            )))
        }
    };
    let num_sizes = cursor.u32()? as usize;
    let mut sizes = Vec::with_capacity(num_sizes);
    for _ in 0..num_sizes {
        sizes.push(cursor.u32()? as usize);
    }
    let feature_names = cursor.string_list()?;
    let label_name = cursor.string()?;
    let class_names = cursor.string_list()?;
    let output_names = cursor.string_list()?;
    let mean = cursor.f32_list()?;
    let std = cursor.f32_list()?;
    let target_mean = cursor.f32_list()?;
    let target_std = cursor.f32_list()?;
    let final_loss = cursor.f64()?;
    let has_accuracy = cursor.u8()? != 0;
    let accuracy_value = cursor.f64()?;
    let final_accuracy = if has_accuracy {
        Some(accuracy_value)
    } else {
        None
    };
    let num_params = cursor.u32()? as usize;
    let mut params = Vec::with_capacity(num_params);
    for _ in 0..num_params {
        let name = cursor.string()?;
        let ndim = cursor.u32()? as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(cursor.u32()? as usize);
        }
        let numel = cursor.u32()? as usize;
        let mut data = Vec::with_capacity(numel);
        for _ in 0..numel {
            data.push(cursor.f32()?);
        }
        params.push(Param::new(name, shape, data)?);
    }
    if cursor.pos != bytes.len() {
        return Err(Error::Checkpoint(format!(
            "{} trailing bytes after model file",
            bytes.len() - cursor.pos
        )));
    }
    if mean.len() != feature_names.len() || std.len() != feature_names.len() {
        return Err(Error::Checkpoint(
            "standardization stats do not match feature names".into(),
        ));
    }
    Ok(ModelFile {
        sizes,
        activation,
        classification,
        feature_names,
        label_name,
        class_names,
        output_names,
        mean,
        std,
        target_mean,
        target_std,
        final_loss,
        final_accuracy,
        params,
    })
}

// ------------------------------------------------------- JSON model format
//
// The same ModelFile as human-readable JSON (weights + metadata), so a
// trained model can be inspected/edited/shared as text. `save_model_any` /
// `load_model_any` pick binary vs JSON by file extension (`.json` = JSON,
// anything else = binary MMT1); loading also sniffs a leading `{`.

use crate::formats::{object_field, parse_json_document, Json};

fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_string_list(values: &[String]) -> String {
    let items: Vec<String> = values.iter().map(|v| json_escape(v)).collect();
    format!("[{}]", items.join(", "))
}

fn json_f32_list(values: &[f32]) -> String {
    let items: Vec<String> = values.iter().map(|v| format!("{v:?}")).collect();
    format!("[{}]", items.join(", "))
}

/// Save a [`ModelFile`] as human-readable JSON.
pub fn save_model_json(path: impl AsRef<Path>, model: &ModelFile) -> Result<()> {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"format\": \"mm-ai-train-engine-model\",\n");
    out.push_str("  \"version\": 1,\n");
    out.push_str(&format!(
        "  \"task\": {},\n",
        json_escape(if model.classification {
            "classification"
        } else {
            "regression"
        })
    ));
    out.push_str(&format!(
        "  \"activation\": {},\n",
        json_escape(model.activation.name())
    ));
    out.push_str(&format!(
        "  \"sizes\": [{}],\n",
        model
            .sizes
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    out.push_str(&format!(
        "  \"feature_names\": {},\n",
        json_string_list(&model.feature_names)
    ));
    out.push_str(&format!(
        "  \"label_name\": {},\n",
        json_escape(&model.label_name)
    ));
    out.push_str(&format!(
        "  \"class_names\": {},\n",
        json_string_list(&model.class_names)
    ));
    out.push_str(&format!(
        "  \"output_names\": {},\n",
        json_string_list(&model.output_names)
    ));
    out.push_str(&format!(
        "  \"standardization\": {{\"mean\": {}, \"std\": {}}},\n",
        json_f32_list(&model.mean),
        json_f32_list(&model.std)
    ));
    out.push_str(&format!(
        "  \"target_standardization\": {{\"mean\": {}, \"std\": {}}},\n",
        json_f32_list(&model.target_mean),
        json_f32_list(&model.target_std)
    ));
    out.push_str(&format!("  \"final_loss\": {:?},\n", model.final_loss));
    match model.final_accuracy {
        Some(acc) => out.push_str(&format!("  \"final_accuracy\": {acc:?},\n")),
        None => out.push_str("  \"final_accuracy\": null,\n"),
    }
    out.push_str("  \"params\": [\n");
    for (i, param) in model.params.iter().enumerate() {
        out.push_str(&format!(
            "    {{\"name\": {}, \"shape\": [{}], \"data\": {}}}{}\n",
            json_escape(&param.name),
            param
                .shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", "),
            json_f32_list(&param.data),
            if i + 1 < model.params.len() { "," } else { "" }
        ));
    }
    out.push_str("  ]\n}\n");
    create_parent_dirs(path.as_ref())?;
    std::fs::write(path, out)?;
    Ok(())
}

fn json_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Checkpoint(msg.into()))
}

fn json_get<'a>(obj: &'a [(String, Json)], name: &str) -> Result<&'a Json> {
    object_field(obj, name)
        .ok_or_else(|| Error::Checkpoint(format!("model json: missing field {name:?}")))
}

fn json_as_str(value: &Json, field: &str) -> Result<String> {
    match value {
        Json::Str(s) => Ok(s.clone()),
        _ => json_err(format!("model json: field {field:?} must be a string")),
    }
}

fn json_as_string_list(value: &Json, field: &str) -> Result<Vec<String>> {
    match value {
        Json::Arr(items) => items.iter().map(|v| json_as_str(v, field)).collect(),
        _ => json_err(format!(
            "model json: field {field:?} must be an array of strings"
        )),
    }
}

fn json_as_f32_list(value: &Json, field: &str) -> Result<Vec<f32>> {
    match value {
        Json::Arr(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Json::Num(n) => out.push(*n as f32),
                    _ => {
                        return json_err(format!(
                            "model json: field {field:?} must contain only numbers"
                        ))
                    }
                }
            }
            Ok(out)
        }
        _ => json_err(format!(
            "model json: field {field:?} must be an array of numbers"
        )),
    }
}

fn json_as_usize_list(value: &Json, field: &str) -> Result<Vec<usize>> {
    match value {
        Json::Arr(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Json::Num(n) if *n >= 0.0 && n.fract() == 0.0 => out.push(*n as usize),
                    _ => {
                        return json_err(format!(
                            "model json: field {field:?} must contain non-negative integers"
                        ))
                    }
                }
            }
            Ok(out)
        }
        _ => json_err(format!(
            "model json: field {field:?} must be an array of integers"
        )),
    }
}

/// Load a [`ModelFile`] from JSON written by [`save_model_json`].
pub fn load_model_json(path: impl AsRef<Path>) -> Result<ModelFile> {
    let text = std::fs::read_to_string(path)?;
    parse_model_json(&text)
}

/// Parse a [`ModelFile`] from a JSON string (same format as
/// [`save_model_json`]). Used by the FFI layer, where the model arrives
/// as a string rather than a file.
pub fn parse_model_json(text: &str) -> Result<ModelFile> {
    let value = parse_json_document(text)?;
    let obj = match &value {
        Json::Obj(entries) => entries,
        _ => return json_err("model json: top level must be an object"),
    };
    let format = json_as_str(json_get(obj, "format")?, "format")?;
    if format != "mm-ai-train-engine-model" {
        return json_err(format!("model json: unknown format {format:?}"));
    }
    let task = json_as_str(json_get(obj, "task")?, "task")?;
    let classification = match task.as_str() {
        "classification" => true,
        "regression" => false,
        other => return json_err(format!("model json: unknown task {other:?}")),
    };
    let activation_name = json_as_str(json_get(obj, "activation")?, "activation")?;
    let activation = Activation::from_name(&activation_name).ok_or_else(|| {
        Error::Checkpoint(format!(
            "model json: unknown activation {activation_name:?}"
        ))
    })?;
    let sizes = json_as_usize_list(json_get(obj, "sizes")?, "sizes")?;
    let feature_names = json_as_string_list(json_get(obj, "feature_names")?, "feature_names")?;
    let label_name = json_as_str(json_get(obj, "label_name")?, "label_name")?;
    let class_names = json_as_string_list(json_get(obj, "class_names")?, "class_names")?;
    let output_names = json_as_string_list(json_get(obj, "output_names")?, "output_names")?;
    let standardization = match json_get(obj, "standardization")? {
        Json::Obj(entries) => entries,
        _ => return json_err("model json: standardization must be an object"),
    };
    let mean = json_as_f32_list(json_get(standardization, "mean")?, "mean")?;
    let std = json_as_f32_list(json_get(standardization, "std")?, "std")?;
    let target_standardization = match json_get(obj, "target_standardization")? {
        Json::Obj(entries) => entries,
        _ => return json_err("model json: target_standardization must be an object"),
    };
    let target_mean = json_as_f32_list(json_get(target_standardization, "mean")?, "mean")?;
    let target_std = json_as_f32_list(json_get(target_standardization, "std")?, "std")?;
    let final_loss = match json_get(obj, "final_loss")? {
        Json::Num(n) => *n,
        _ => return json_err("model json: final_loss must be a number"),
    };
    let final_accuracy = match json_get(obj, "final_accuracy")? {
        Json::Num(n) => Some(*n),
        Json::Null => None,
        _ => return json_err("model json: final_accuracy must be a number or null"),
    };
    let param_items = match json_get(obj, "params")? {
        Json::Arr(items) => items,
        _ => return json_err("model json: params must be an array"),
    };
    let mut params = Vec::with_capacity(param_items.len());
    for item in param_items {
        let entry = match item {
            Json::Obj(entries) => entries,
            _ => return json_err("model json: each param must be an object"),
        };
        let name = json_as_str(json_get(entry, "name")?, "name")?;
        let shape = json_as_usize_list(json_get(entry, "shape")?, "shape")?;
        let data = json_as_f32_list(json_get(entry, "data")?, "data")?;
        params.push(Param::new(name, shape, data)?);
    }
    if mean.len() != feature_names.len() || std.len() != feature_names.len() {
        return json_err("model json: standardization stats do not match feature names");
    }
    Ok(ModelFile {
        sizes,
        activation,
        classification,
        feature_names,
        label_name,
        class_names,
        output_names,
        mean,
        std,
        target_mean,
        target_std,
        final_loss,
        final_accuracy,
        params,
    })
}

fn has_extension(path: &Path, ext: &str) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

/// Save a model choosing format by extension: `.json` writes human-readable
/// JSON, `.gguf` writes a GGUF v3 container, anything else writes the
/// binary MMT1 format. Parent directories are created if needed.
pub fn save_model_any(path: impl AsRef<Path>, model: &ModelFile) -> Result<()> {
    let path = path.as_ref();
    if has_extension(path, "gguf") {
        crate::gguf::save_mlp_gguf(path, model)
    } else if has_extension(path, "json") {
        save_model_json(path, model)
    } else {
        save_model(path, model)
    }
}

/// Load a model saved by [`save_model_any`]: JSON if the extension is
/// `.json` or the content starts with `{`, binary otherwise.
pub fn load_model_any(path: impl AsRef<Path>) -> Result<ModelFile> {
    let path = path.as_ref();
    let is_json_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if is_json_ext {
        return load_model_json(path);
    }
    let bytes = std::fs::read(path)?;
    if crate::gguf::is_gguf(&bytes) {
        return crate::gguf::mlp_from_gguf(&crate::gguf::parse_gguf_bytes(&bytes)?);
    }
    if bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        return load_model_json(path);
    }
    load_model(path)
}

// ------------------------------------------------------- text model file
//
// Tiny GPT + its byte-BPE tokenizer in one self-contained file.
// Binary magic "MMG1", version 1 (little-endian):
//   config: vocab_size, context, d_model, n_layer, n_head (u32 each)
//   merges: u32 count, then (u32, u32) pairs in rank order
//   final_loss f64, train_tokens u32
//   params: u32 count, then per param as in the MMT1 format above.
// JSON twin: {"format": "mm-ai-train-engine-text-model", ...} with the
// same fields; `.json` extension selects JSON, anything else binary.

use crate::gpt::{Gpt, GptConfig};
use crate::tokenizer::Tokenizer;

const TEXT_MODEL_MAGIC: &[u8; 4] = b"MMG1";
const TEXT_MODEL_VERSION: u32 = 1;

/// A trained tiny GPT plus its tokenizer and training metadata.
#[derive(Debug, Clone)]
pub struct TextModelFile {
    pub config: GptConfig,
    /// Byte-BPE merges in rank order (the whole tokenizer).
    pub merges: Vec<(usize, usize)>,
    pub final_loss: f64,
    /// Number of training tokens the model was trained on.
    pub train_tokens: usize,
    pub params: Vec<Param>,
}

impl TextModelFile {
    pub fn param_count(&self) -> usize {
        self.params.iter().map(|p| p.numel()).sum()
    }

    pub fn tokenizer(&self) -> Result<Tokenizer> {
        let tok = Tokenizer::from_merges(self.merges.clone())?;
        if tok.vocab_size() != self.config.vocab_size {
            return Err(Error::Checkpoint(format!(
                "tokenizer vocab {} does not match model vocab {}",
                tok.vocab_size(),
                self.config.vocab_size
            )));
        }
        Ok(tok)
    }

    pub fn to_gpt(&self) -> Result<Gpt> {
        Gpt::from_params(self.config, self.params.clone())
    }
}

fn write_params(buf: &mut Vec<u8>, params: &[Param]) {
    buf.extend_from_slice(&(params.len() as u32).to_le_bytes());
    for param in params {
        write_string(buf, &param.name);
        buf.extend_from_slice(&(param.shape.len() as u32).to_le_bytes());
        for &dim in &param.shape {
            buf.extend_from_slice(&(dim as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(param.data.len() as u32).to_le_bytes());
        for &v in &param.data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
}

fn read_params(cursor: &mut Cursor) -> Result<Vec<Param>> {
    let num_params = cursor.u32()? as usize;
    let mut params = Vec::with_capacity(num_params);
    for _ in 0..num_params {
        let name = cursor.string()?;
        let ndim = cursor.u32()? as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(cursor.u32()? as usize);
        }
        let numel = cursor.u32()? as usize;
        let mut data = Vec::with_capacity(numel);
        for _ in 0..numel {
            data.push(cursor.f32()?);
        }
        params.push(Param::new(name, shape, data)?);
    }
    Ok(params)
}

/// Save a [`TextModelFile`] in the binary MMG1 format.
pub fn save_text_model(path: impl AsRef<Path>, model: &TextModelFile) -> Result<()> {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(TEXT_MODEL_MAGIC);
    buf.extend_from_slice(&TEXT_MODEL_VERSION.to_le_bytes());
    for value in [
        model.config.vocab_size,
        model.config.context,
        model.config.d_model,
        model.config.n_layer,
        model.config.n_head,
    ] {
        buf.extend_from_slice(&(value as u32).to_le_bytes());
    }
    buf.extend_from_slice(&(model.merges.len() as u32).to_le_bytes());
    for &(a, b) in &model.merges {
        buf.extend_from_slice(&(a as u32).to_le_bytes());
        buf.extend_from_slice(&(b as u32).to_le_bytes());
    }
    buf.extend_from_slice(&model.final_loss.to_le_bytes());
    buf.extend_from_slice(&(model.train_tokens as u32).to_le_bytes());
    write_params(&mut buf, &model.params);
    create_parent_dirs(path.as_ref())?;
    let mut file = File::create(path)?;
    file.write_all(&buf)?;
    Ok(())
}

/// Load a [`TextModelFile`] saved by [`save_text_model`].
pub fn load_text_model(path: impl AsRef<Path>) -> Result<TextModelFile> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    let mut cursor = Cursor {
        bytes: &bytes,
        pos: 0,
    };
    let magic = cursor.take(4)?;
    if magic != TEXT_MODEL_MAGIC {
        return Err(Error::Checkpoint(format!(
            "bad magic {magic:?}, expected MMG1 text model file"
        )));
    }
    let version = cursor.u32()?;
    if version != TEXT_MODEL_VERSION {
        return Err(Error::Checkpoint(format!(
            "unsupported text model file version {version}"
        )));
    }
    let config = GptConfig {
        vocab_size: cursor.u32()? as usize,
        context: cursor.u32()? as usize,
        d_model: cursor.u32()? as usize,
        n_layer: cursor.u32()? as usize,
        n_head: cursor.u32()? as usize,
    };
    config.validate()?;
    let num_merges = cursor.u32()? as usize;
    let mut merges = Vec::with_capacity(num_merges);
    for _ in 0..num_merges {
        merges.push((cursor.u32()? as usize, cursor.u32()? as usize));
    }
    let final_loss = cursor.f64()?;
    let train_tokens = cursor.u32()? as usize;
    let params = read_params(&mut cursor)?;
    if cursor.pos != bytes.len() {
        return Err(Error::Checkpoint(format!(
            "{} trailing bytes after text model file",
            bytes.len() - cursor.pos
        )));
    }
    let model = TextModelFile {
        config,
        merges,
        final_loss,
        train_tokens,
        params,
    };
    // Validate tokenizer + architecture agree with the stored params.
    model.tokenizer()?;
    model.to_gpt()?;
    Ok(model)
}

/// Save a [`TextModelFile`] as human-readable JSON.
pub fn save_text_model_json(path: impl AsRef<Path>, model: &TextModelFile) -> Result<()> {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"format\": \"mm-ai-train-engine-text-model\",\n");
    out.push_str("  \"version\": 1,\n");
    out.push_str("  \"task\": \"text-generation\",\n");
    out.push_str(&format!(
        "  \"config\": {{\"vocab_size\": {}, \"context\": {}, \"d_model\": {}, \"n_layer\": {}, \"n_head\": {}}},\n",
        model.config.vocab_size,
        model.config.context,
        model.config.d_model,
        model.config.n_layer,
        model.config.n_head
    ));
    let merges: Vec<String> = model
        .merges
        .iter()
        .map(|(a, b)| format!("[{a}, {b}]"))
        .collect();
    out.push_str(&format!("  \"merges\": [{}],\n", merges.join(", ")));
    out.push_str(&format!("  \"final_loss\": {:?},\n", model.final_loss));
    out.push_str(&format!("  \"train_tokens\": {},\n", model.train_tokens));
    out.push_str("  \"params\": [\n");
    for (i, param) in model.params.iter().enumerate() {
        out.push_str(&format!(
            "    {{\"name\": {}, \"shape\": [{}], \"data\": {}}}{}\n",
            json_escape(&param.name),
            param
                .shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", "),
            json_f32_list(&param.data),
            if i + 1 < model.params.len() { "," } else { "" }
        ));
    }
    out.push_str("  ]\n}\n");
    create_parent_dirs(path.as_ref())?;
    std::fs::write(path, out)?;
    Ok(())
}

fn json_as_usize(value: &Json, field: &str) -> Result<usize> {
    match value {
        Json::Num(n) if *n >= 0.0 && n.fract() == 0.0 => Ok(*n as usize),
        _ => json_err(format!(
            "text model json: field {field:?} must be a non-negative integer"
        )),
    }
}

/// Load a [`TextModelFile`] from JSON written by [`save_text_model_json`].
pub fn load_text_model_json(path: impl AsRef<Path>) -> Result<TextModelFile> {
    let text = std::fs::read_to_string(path)?;
    let value = parse_json_document(&text)?;
    let obj = match &value {
        Json::Obj(entries) => entries,
        _ => return json_err("text model json: top level must be an object"),
    };
    let format = json_as_str(json_get(obj, "format")?, "format")?;
    if format != "mm-ai-train-engine-text-model" {
        return json_err(format!("text model json: unknown format {format:?}"));
    }
    let config_obj = match json_get(obj, "config")? {
        Json::Obj(entries) => entries,
        _ => return json_err("text model json: config must be an object"),
    };
    let config = GptConfig {
        vocab_size: json_as_usize(json_get(config_obj, "vocab_size")?, "vocab_size")?,
        context: json_as_usize(json_get(config_obj, "context")?, "context")?,
        d_model: json_as_usize(json_get(config_obj, "d_model")?, "d_model")?,
        n_layer: json_as_usize(json_get(config_obj, "n_layer")?, "n_layer")?,
        n_head: json_as_usize(json_get(config_obj, "n_head")?, "n_head")?,
    };
    config.validate()?;
    let merges = match json_get(obj, "merges")? {
        Json::Arr(items) => {
            let mut merges = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Json::Arr(pair) if pair.len() == 2 => merges.push((
                        json_as_usize(&pair[0], "merges")?,
                        json_as_usize(&pair[1], "merges")?,
                    )),
                    _ => return json_err("text model json: each merge must be [a, b]"),
                }
            }
            merges
        }
        _ => return json_err("text model json: merges must be an array"),
    };
    let final_loss = match json_get(obj, "final_loss")? {
        Json::Num(n) => *n,
        _ => return json_err("text model json: final_loss must be a number"),
    };
    let train_tokens = json_as_usize(json_get(obj, "train_tokens")?, "train_tokens")?;
    let param_items = match json_get(obj, "params")? {
        Json::Arr(items) => items,
        _ => return json_err("text model json: params must be an array"),
    };
    let mut params = Vec::with_capacity(param_items.len());
    for item in param_items {
        let entry = match item {
            Json::Obj(entries) => entries,
            _ => return json_err("text model json: each param must be an object"),
        };
        let name = json_as_str(json_get(entry, "name")?, "name")?;
        let shape = json_as_usize_list(json_get(entry, "shape")?, "shape")?;
        let data = json_as_f32_list(json_get(entry, "data")?, "data")?;
        params.push(Param::new(name, shape, data)?);
    }
    let model = TextModelFile {
        config,
        merges,
        final_loss,
        train_tokens,
        params,
    };
    model.tokenizer()?;
    model.to_gpt()?;
    Ok(model)
}

/// Save a text model choosing format by extension (`.json` = JSON,
/// `.gguf` = GGUF v3 container, otherwise binary MMG1).
pub fn save_text_model_any(path: impl AsRef<Path>, model: &TextModelFile) -> Result<()> {
    let path = path.as_ref();
    if has_extension(path, "gguf") {
        crate::gguf::save_text_gguf(path, model)
    } else if has_extension(path, "json") {
        save_text_model_json(path, model)
    } else {
        save_text_model(path, model)
    }
}

/// Load a text model saved by [`save_text_model_any`].
pub fn load_text_model_any(path: impl AsRef<Path>) -> Result<TextModelFile> {
    let path = path.as_ref();
    let is_json_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if is_json_ext {
        return load_text_model_json(path);
    }
    let bytes = std::fs::read(path)?;
    if crate::gguf::is_gguf(&bytes) {
        return crate::gguf::text_from_gguf(&crate::gguf::parse_gguf_bytes(&bytes)?);
    }
    if bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        return load_text_model_json(path);
    }
    load_text_model(path)
}

/// Either kind of model file this engine saves.
#[derive(Debug, Clone)]
pub enum AnyModelFile {
    /// Tabular MLP model (classification / regression).
    Mlp(ModelFile),
    /// Tiny GPT text model.
    Text(TextModelFile),
    /// Small CNN image-classification model.
    Image(ImageModelFile),
}

/// Load a model file of either kind, sniffing magic bytes / JSON format.
pub fn load_any_model(path: impl AsRef<Path>) -> Result<AnyModelFile> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)?;
    if crate::gguf::is_gguf(&bytes) {
        let file = crate::gguf::parse_gguf_bytes(&bytes)?;
        return match crate::gguf::architecture(&file) {
            Some("mmte-mlp") => Ok(AnyModelFile::Mlp(crate::gguf::mlp_from_gguf(&file)?)),
            Some("mmte-gpt") => Ok(AnyModelFile::Text(crate::gguf::text_from_gguf(&file)?)),
            Some("mmte-cnn") => Ok(AnyModelFile::Image(crate::gguf::image_from_gguf(&file)?)),
            Some(other) => Err(Error::Checkpoint(format!(
                "gguf: architecture {other:?} is not an Mm AI Train Engine model                  (expected mmte-mlp/mmte-gpt/mmte-cnn); other GGUF runners' models                  cannot be loaded by this engine"
            ))),
            None => Err(Error::Checkpoint(
                "gguf: missing general.architecture metadata".into(),
            )),
        };
    }
    if bytes.starts_with(IMAGE_MODEL_MAGIC) {
        return Ok(AnyModelFile::Image(load_image_model(path)?));
    }
    if bytes.starts_with(TEXT_MODEL_MAGIC) {
        return Ok(AnyModelFile::Text(load_text_model(path)?));
    }
    if bytes.starts_with(MODEL_MAGIC) {
        return Ok(AnyModelFile::Mlp(load_model(path)?));
    }
    if bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        let text = String::from_utf8_lossy(&bytes);
        if text.contains("\"mm-ai-train-engine-image-model\"") {
            return Ok(AnyModelFile::Image(load_image_model_json(path)?));
        }
        if text.contains("\"mm-ai-train-engine-text-model\"") {
            return Ok(AnyModelFile::Text(load_text_model_json(path)?));
        }
        return Ok(AnyModelFile::Mlp(load_model_json(path)?));
    }
    Err(Error::Checkpoint(format!(
        "{} is not a model file saved by mm-ai-train (bad magic)",
        path.display()
    )))
}

// ------------------------------------------------------- image model file
//
// Small CNN + class names in one self-contained file.
// Binary magic "MMI1", version 1 (little-endian):
//   config: input_size, channels1, channels2, num_classes (u32 each)
//   class_names: string list
//   final_loss f64, has_accuracy u8, final_accuracy f64, train_images u32
//   params: u32 count, then per param as in the MMT1 format above.
// JSON twin: {"format": "mm-ai-train-engine-image-model", ...}.

use crate::cnn::{Cnn, CnnConfig};

const IMAGE_MODEL_MAGIC: &[u8; 4] = b"MMI1";
const IMAGE_MODEL_VERSION: u32 = 1;

/// A trained CNN plus its class names and training metadata.
#[derive(Debug, Clone)]
pub struct ImageModelFile {
    pub config: CnnConfig,
    pub class_names: Vec<String>,
    pub final_loss: f64,
    /// Held-out (or train, if no split) accuracy at end of training.
    pub final_accuracy: Option<f64>,
    /// Number of training images.
    pub train_images: usize,
    pub params: Vec<Param>,
}

impl ImageModelFile {
    pub fn param_count(&self) -> usize {
        self.params.iter().map(|p| p.numel()).sum()
    }

    pub fn to_cnn(&self) -> Result<Cnn> {
        if self.class_names.len() != self.config.num_classes {
            return Err(Error::Checkpoint(format!(
                "image model has {} class names for {} classes",
                self.class_names.len(),
                self.config.num_classes
            )));
        }
        Cnn::from_params(self.config, self.params.clone())
    }
}

fn write_params_json(out: &mut String, params: &[Param]) {
    out.push_str("  \"params\": [\n");
    for (i, param) in params.iter().enumerate() {
        out.push_str(&format!(
            "    {{\"name\": {}, \"shape\": [{}], \"data\": {}}}{}\n",
            json_escape(&param.name),
            param
                .shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", "),
            json_f32_list(&param.data),
            if i + 1 < params.len() { "," } else { "" }
        ));
    }
    out.push_str("  ]\n}\n");
}

fn read_params_json(obj: &[(String, Json)]) -> Result<Vec<Param>> {
    let param_items = match json_get(obj, "params")? {
        Json::Arr(items) => items,
        _ => return json_err("model json: params must be an array"),
    };
    let mut params = Vec::with_capacity(param_items.len());
    for item in param_items {
        let entry = match item {
            Json::Obj(entries) => entries,
            _ => return json_err("model json: each param must be an object"),
        };
        let name = json_as_str(json_get(entry, "name")?, "name")?;
        let shape = json_as_usize_list(json_get(entry, "shape")?, "shape")?;
        let data = json_as_f32_list(json_get(entry, "data")?, "data")?;
        params.push(Param::new(name, shape, data)?);
    }
    Ok(params)
}

/// Save an [`ImageModelFile`] in the binary MMI1 format.
pub fn save_image_model(path: impl AsRef<Path>, model: &ImageModelFile) -> Result<()> {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(IMAGE_MODEL_MAGIC);
    buf.extend_from_slice(&IMAGE_MODEL_VERSION.to_le_bytes());
    for value in [
        model.config.input_size,
        model.config.channels1,
        model.config.channels2,
        model.config.num_classes,
    ] {
        buf.extend_from_slice(&(value as u32).to_le_bytes());
    }
    write_string_list(&mut buf, &model.class_names);
    buf.extend_from_slice(&model.final_loss.to_le_bytes());
    buf.push(model.final_accuracy.is_some() as u8);
    buf.extend_from_slice(&model.final_accuracy.unwrap_or(0.0).to_le_bytes());
    buf.extend_from_slice(&(model.train_images as u32).to_le_bytes());
    write_params(&mut buf, &model.params);
    create_parent_dirs(path.as_ref())?;
    let mut file = File::create(path)?;
    file.write_all(&buf)?;
    Ok(())
}

/// Load an [`ImageModelFile`] saved by [`save_image_model`].
pub fn load_image_model(path: impl AsRef<Path>) -> Result<ImageModelFile> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    let mut cursor = Cursor {
        bytes: &bytes,
        pos: 0,
    };
    let magic = cursor.take(4)?;
    if magic != IMAGE_MODEL_MAGIC {
        return Err(Error::Checkpoint(format!(
            "bad magic {magic:?}, expected MMI1 image model file"
        )));
    }
    let version = cursor.u32()?;
    if version != IMAGE_MODEL_VERSION {
        return Err(Error::Checkpoint(format!(
            "unsupported image model file version {version}"
        )));
    }
    let config = CnnConfig {
        input_size: cursor.u32()? as usize,
        channels1: cursor.u32()? as usize,
        channels2: cursor.u32()? as usize,
        num_classes: cursor.u32()? as usize,
    };
    config.validate()?;
    let class_names = cursor.string_list()?;
    let final_loss = cursor.f64()?;
    let has_accuracy = cursor.u8()? != 0;
    let accuracy_value = cursor.f64()?;
    let final_accuracy = if has_accuracy {
        Some(accuracy_value)
    } else {
        None
    };
    let train_images = cursor.u32()? as usize;
    let params = read_params(&mut cursor)?;
    if cursor.pos != bytes.len() {
        return Err(Error::Checkpoint(format!(
            "{} trailing bytes after image model file",
            bytes.len() - cursor.pos
        )));
    }
    let model = ImageModelFile {
        config,
        class_names,
        final_loss,
        final_accuracy,
        train_images,
        params,
    };
    model.to_cnn()?;
    Ok(model)
}

/// Save an [`ImageModelFile`] as human-readable JSON.
pub fn save_image_model_json(path: impl AsRef<Path>, model: &ImageModelFile) -> Result<()> {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"format\": \"mm-ai-train-engine-image-model\",\n");
    out.push_str("  \"version\": 1,\n");
    out.push_str("  \"task\": \"image-classification\",\n");
    out.push_str(&format!(
        "  \"config\": {{\"input_size\": {}, \"channels1\": {}, \"channels2\": {}, \"num_classes\": {}}},\n",
        model.config.input_size,
        model.config.channels1,
        model.config.channels2,
        model.config.num_classes
    ));
    out.push_str(&format!(
        "  \"class_names\": {},\n",
        json_string_list(&model.class_names)
    ));
    out.push_str(&format!("  \"final_loss\": {:?},\n", model.final_loss));
    match model.final_accuracy {
        Some(acc) => out.push_str(&format!("  \"final_accuracy\": {acc:?},\n")),
        None => out.push_str("  \"final_accuracy\": null,\n"),
    }
    out.push_str(&format!("  \"train_images\": {},\n", model.train_images));
    write_params_json(&mut out, &model.params);
    create_parent_dirs(path.as_ref())?;
    std::fs::write(path, out)?;
    Ok(())
}

/// Load an [`ImageModelFile`] from JSON written by [`save_image_model_json`].
pub fn load_image_model_json(path: impl AsRef<Path>) -> Result<ImageModelFile> {
    let text = std::fs::read_to_string(path)?;
    let value = parse_json_document(&text)?;
    let obj = match &value {
        Json::Obj(entries) => entries,
        _ => return json_err("image model json: top level must be an object"),
    };
    let format = json_as_str(json_get(obj, "format")?, "format")?;
    if format != "mm-ai-train-engine-image-model" {
        return json_err(format!("image model json: unknown format {format:?}"));
    }
    let config_obj = match json_get(obj, "config")? {
        Json::Obj(entries) => entries,
        _ => return json_err("image model json: config must be an object"),
    };
    let config = CnnConfig {
        input_size: json_as_usize(json_get(config_obj, "input_size")?, "input_size")?,
        channels1: json_as_usize(json_get(config_obj, "channels1")?, "channels1")?,
        channels2: json_as_usize(json_get(config_obj, "channels2")?, "channels2")?,
        num_classes: json_as_usize(json_get(config_obj, "num_classes")?, "num_classes")?,
    };
    config.validate()?;
    let class_names = json_as_string_list(json_get(obj, "class_names")?, "class_names")?;
    let final_loss = match json_get(obj, "final_loss")? {
        Json::Num(n) => *n,
        _ => return json_err("image model json: final_loss must be a number"),
    };
    let final_accuracy = match json_get(obj, "final_accuracy")? {
        Json::Num(n) => Some(*n),
        Json::Null => None,
        _ => return json_err("image model json: final_accuracy must be a number or null"),
    };
    let train_images = json_as_usize(json_get(obj, "train_images")?, "train_images")?;
    let params = read_params_json(obj)?;
    let model = ImageModelFile {
        config,
        class_names,
        final_loss,
        final_accuracy,
        train_images,
        params,
    };
    model.to_cnn()?;
    Ok(model)
}

/// Save an image model choosing format by extension (`.json` = JSON).
pub fn save_image_model_any(path: impl AsRef<Path>, model: &ImageModelFile) -> Result<()> {
    let path = path.as_ref();
    if has_extension(path, "gguf") {
        crate::gguf::save_image_gguf(path, model)
    } else if has_extension(path, "json") {
        save_image_model_json(path, model)
    } else {
        save_image_model(path, model)
    }
}

/// Load an image model saved by [`save_image_model_any`].
pub fn load_image_model_any(path: impl AsRef<Path>) -> Result<ImageModelFile> {
    let path = path.as_ref();
    let is_json_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if is_json_ext {
        return load_image_model_json(path);
    }
    let bytes = std::fs::read(path)?;
    if crate::gguf::is_gguf(&bytes) {
        return crate::gguf::image_from_gguf(&crate::gguf::parse_gguf_bytes(&bytes)?);
    }
    if bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        return load_image_model_json(path);
    }
    load_image_model(path)
}
