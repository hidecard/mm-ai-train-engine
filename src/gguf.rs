//! GGUF v3 container writer/reader (own std-only implementation).
//!
//! GGUF is the container format popularised by ggml/llama.cpp: a header,
//! typed metadata key/value pairs, tensor infos, then aligned tensor
//! data. This module writes/reads that container so Mm AI Train Engine
//! models can be saved as `.gguf` files like other local models.
//!
//! Honest limit: the architectures written by this module are custom
//! (`mmte-mlp`, `mmte-gpt`, `mmte-cnn`, `mmte-audio`, `mmte-forecast`
//! in `general.architecture`), so
//! llama.cpp and other GGUF runners will NOT run these files — only
//! this engine reads them back. The container is real GGUF v3; the
//! architecture is ours. A natively llama-shaped model is exported
//! with `general.architecture = "llama"` by [`crate::gguf_llama`]
//! instead; that module documents its tokenizer mapping and limits.
//!
//! Why the text model cannot simply be relabelled
//! `general.architecture = "llama"`: our GPT uses learned position
//! embeddings, LayerNorm (mean subtraction + bias), a two-matrix GELU
//! MLP and biases on every projection, while llama.cpp's `llama`
//! architecture computes RoPE positions, RMSNorm (no mean, no bias),
//! a three-matrix SwiGLU FFN and no biases. Several tensor *shapes*
//! coincide, so a relabelled file could load and then compute a
//! different function — garbage, not compatibility. See
//! [`llama_compat_report`] for the measured per-model blockers and
//! `docs/en/09-llama-gguf.md` for the full mapping and roadmap.
//!
//! Layout written (all little-endian):
//! ```text
//! magic "GGUF", version u32 = 3, tensor_count u64, metadata_kv_count u64
//! metadata KV: key string (u64 len + bytes), value_type u32, value
//! tensor infos: name string, n_dims u32, dims u64[n_dims] (reversed
//!   vs our row-major shape, ggml convention: ne[0] is fastest),
//!   type u32 (0 = F32, 2 = Q4_0, 8 = Q8_0),
//!   offset u64 (from start of tensor data)
//! padding to general.alignment (32)
//! tensor data: F32 little-endian (or Q4_0/Q8_0 blocks, see
//!   [`Quantization`]), each tensor at an aligned offset
//! ```

use std::collections::BTreeMap;
use std::path::Path;

use crate::checkpoint::{
    create_parent_dirs, AudioModelFile, ForecastModelFile, ImageModelFile, ModelFile, TextModelFile,
};
use crate::cnn::CnnConfig;
use crate::error::{Error, Result};
use crate::gpt::GptConfig;
use crate::nn::{Activation, Param, MAX_MODEL_PARAMS};

const MAGIC: &[u8; 4] = b"GGUF";
const VERSION: u32 = 3;
const ALIGNMENT: usize = 32;
const TYPE_F32: u32 = 0;
/// ggml tensor type id for Q4_0.
const TYPE_Q4_0: u32 = 2;
/// ggml tensor type id for Q8_0.
const TYPE_Q8_0: u32 = 8;
/// Values per Q4_0 block (ggml `QK4_0`).
const Q4_0_BLOCK_VALUES: usize = 32;
/// Bytes per Q4_0 block: f16 scale `d` + 16 bytes of packed nibbles.
const Q4_0_BLOCK_BYTES: usize = 18;
/// Values per Q8_0 block (ggml `QK8_0`).
const Q8_0_BLOCK_VALUES: usize = 32;
/// Bytes per Q8_0 block: f16 scale `d` + 32 i8 quants.
const Q8_0_BLOCK_BYTES: usize = 34;

// GGUF metadata value types.
const T_INT32: u32 = 5;
const T_UINT32: u32 = 4;
const T_FLOAT32: u32 = 6;
const T_BOOL: u32 = 7;
const T_STRING: u32 = 8;
const T_ARRAY: u32 = 9;
const T_UINT64: u32 = 10;
const T_FLOAT64: u32 = 12;

/// A GGUF metadata value (subset this engine writes/reads).
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U32(u32),
    U64(u64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    ArrayStr(Vec<String>),
    ArrayU32(Vec<u32>),
    /// Signed 32-bit array (GGUF element type 5). This is the type
    /// llama.cpp expects for `tokenizer.ggml.token_type`; writing
    /// that key as a `uint32` array is not equivalent.
    ArrayI32(Vec<i32>),
    ArrayF32(Vec<f32>),
}

impl MetaValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            MetaValue::U32(v) => Some(*v),
            MetaValue::U64(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            MetaValue::F64(v) => Some(*v),
            MetaValue::F32(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            MetaValue::Bool(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_str_array(&self) -> Option<&[String]> {
        match self {
            MetaValue::ArrayStr(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_u32_array(&self) -> Option<&[u32]> {
        match self {
            MetaValue::ArrayU32(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_i32_array(&self) -> Option<&[i32]> {
        match self {
            MetaValue::ArrayI32(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_f32_array(&self) -> Option<&[f32]> {
        match self {
            MetaValue::ArrayF32(v) => Some(v),
            _ => None,
        }
    }
}

/// A parsed GGUF file: metadata + F32 tensors (row-major shapes).
/// Q4_0/Q8_0 tensors are dequantized to F32 while parsing, so
/// `tensors` always holds plain F32 data whichever type the file used.
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub metadata: BTreeMap<String, MetaValue>,
    pub tensors: Vec<Param>,
}

/// Tensor storage type used when writing a GGUF file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Quantization {
    /// Plain F32 tensors (ggml type 0). The default; lossless.
    #[default]
    F32,
    /// Q8_0 (ggml type 8): blocks of 32 values stored as an f16 scale
    /// plus 32 i8 quants — 34 bytes per 32 values instead of 128
    /// (~3.76x smaller for quantized tensors, lossy). Only tensors
    /// whose element count is a multiple of 32 (and at least 32) are
    /// quantized; the rest (e.g. small biases) stay F32, exactly like
    /// ggml's own quantizer. Files that contain Q8_0 tensors carry
    /// `mmte.quantization = "q8_0"` metadata.
    Q8_0,
    /// Q4_0 (ggml type 2): blocks of 32 values stored as an f16 scale
    /// plus 16 bytes of packed 4-bit quants — 18 bytes per 32 values
    /// instead of 128 (~7.1x smaller for quantized tensors, lossier
    /// than Q8_0). Only tensors whose element count is a multiple of
    /// 32 (and at least 32) are quantized; the rest stay F32. Files
    /// that contain Q4_0 tensors carry `mmte.quantization = "q4_0"`
    /// metadata.
    Q4_0,
}

impl Quantization {
    /// Stable lowercase name (`"f32"` / `"q8_0"` / `"q4_0"`), as
    /// stored in `mmte.quantization` metadata and accepted by
    /// [`Self::from_name`].
    pub fn name(self) -> &'static str {
        match self {
            Quantization::F32 => "f32",
            Quantization::Q8_0 => "q8_0",
            Quantization::Q4_0 => "q4_0",
        }
    }

    /// Parse a quantization name (`"f32"`, `"q8_0"`, `"q4_0"`; also
    /// `"q8"` / `"q4"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "f32" => Some(Quantization::F32),
            "q8_0" | "q8" => Some(Quantization::Q8_0),
            "q4_0" | "q4" => Some(Quantization::Q4_0),
            _ => None,
        }
    }
}

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Checkpoint(format!("gguf: {}", msg.into())))
}

fn write_string(buf: &mut Vec<u8>, value: &str) {
    buf.extend_from_slice(&(value.len() as u64).to_le_bytes());
    buf.extend_from_slice(value.as_bytes());
}

fn write_value(buf: &mut Vec<u8>, value: &MetaValue) {
    match value {
        MetaValue::U32(v) => {
            buf.extend_from_slice(&T_UINT32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        MetaValue::U64(v) => {
            buf.extend_from_slice(&T_UINT64.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        MetaValue::F32(v) => {
            buf.extend_from_slice(&T_FLOAT32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        MetaValue::F64(v) => {
            buf.extend_from_slice(&T_FLOAT64.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        MetaValue::Bool(v) => {
            buf.extend_from_slice(&T_BOOL.to_le_bytes());
            buf.push(*v as u8);
        }
        MetaValue::Str(v) => {
            buf.extend_from_slice(&T_STRING.to_le_bytes());
            write_string(buf, v);
        }
        MetaValue::ArrayStr(items) => {
            buf.extend_from_slice(&T_ARRAY.to_le_bytes());
            buf.extend_from_slice(&T_STRING.to_le_bytes());
            buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                write_string(buf, item);
            }
        }
        MetaValue::ArrayU32(items) => {
            buf.extend_from_slice(&T_ARRAY.to_le_bytes());
            buf.extend_from_slice(&T_UINT32.to_le_bytes());
            buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                buf.extend_from_slice(&item.to_le_bytes());
            }
        }
        MetaValue::ArrayI32(items) => {
            buf.extend_from_slice(&T_ARRAY.to_le_bytes());
            buf.extend_from_slice(&T_INT32.to_le_bytes());
            buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                buf.extend_from_slice(&item.to_le_bytes());
            }
        }
        MetaValue::ArrayF32(items) => {
            buf.extend_from_slice(&T_ARRAY.to_le_bytes());
            buf.extend_from_slice(&T_FLOAT32.to_le_bytes());
            buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                buf.extend_from_slice(&item.to_le_bytes());
            }
        }
    }
}

fn align_up(value: usize, alignment: usize) -> usize {
    value.div_ceil(alignment) * alignment
}

/// Convert an f32 to IEEE 754 half precision (f16) bits,
/// round-to-nearest-even. Overflow becomes infinity, tiny values
/// become f16 subnormals or signed zero, NaN stays NaN.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        // Infinity, or NaN (quiet, payload dropped).
        return sign | if mant != 0 { 0x7e00 } else { 0x7c00 };
    }
    if exp == 0 {
        // Zero, or an f32 subnormal: far below half the smallest f16
        // subnormal (2^-25), so it rounds to signed zero.
        return sign;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00; // overflow to infinity
    }
    if e <= 0 {
        if e < -10 {
            return sign; // below 2^-25: rounds to signed zero
        }
        // f16 subnormal: value / 2^-24, rounded to nearest even.
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let mut half = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && half & 1 == 1) {
            half += 1; // may reach 0x400 = smallest f16 normal, correct
        }
        return sign | half as u16;
    }
    let mut half_mant = mant >> 13;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && half_mant & 1 == 1) {
        half_mant += 1;
        if half_mant == 0x400 {
            // Mantissa carried into the exponent.
            let e = e + 1;
            if e >= 31 {
                return sign | 0x7c00;
            }
            return sign | ((e as u16) << 10);
        }
    }
    sign | ((e as u16) << 10) | half_mant as u16
}

/// Convert IEEE 754 half precision (f16) bits to f32. Exact for every
/// finite f16 value; infinity/NaN map to their f32 counterparts.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    let magnitude = match exp {
        // Zero or subnormal: mant * 2^-24 (exact in f32).
        0 => (mant as f32) * (1.0 / 16_777_216.0),
        31 => {
            if mant == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => f32::from_bits(((exp + 112) << 23) | (mant << 13)),
    };
    f32::from_bits(magnitude.to_bits() | (sign << 31))
}

/// Quantize values as ggml Q8_0 blocks: per 32 values, an f16 scale
/// `d = max_abs / 127` followed by 32 i8 quants `round(v / d)`
/// clamped to [-127, 127]. A trailing partial block is zero-padded
/// (pass the true count to [`dequantize_q8_0`] to trim it back).
/// Non-finite inputs are stored as 0. The scale is saturated to the
/// largest finite f16, so blocks whose `max_abs` exceeds
/// `127 * 65504` saturate their quants instead of storing infinity.
pub fn quantize_q8_0(data: &[f32]) -> Vec<u8> {
    let blocks = data.len().div_ceil(Q8_0_BLOCK_VALUES);
    let mut out = Vec::with_capacity(blocks * Q8_0_BLOCK_BYTES);
    for chunk in data.chunks(Q8_0_BLOCK_VALUES) {
        let max_abs = chunk
            .iter()
            .filter(|v| v.is_finite())
            .fold(0.0f32, |acc, v| acc.max(v.abs()));
        if max_abs == 0.0 {
            out.extend_from_slice(&[0u8; Q8_0_BLOCK_BYTES]);
            continue;
        }
        let mut d_bits = f32_to_f16(max_abs / 127.0);
        if d_bits == 0 {
            d_bits = 1; // scale underflowed f16: use smallest subnormal
        } else if d_bits >= 0x7c00 {
            d_bits = 0x7bff; // saturate at largest finite f16
        }
        // Quantize against the scale as stored (f16-rounded), so the
        // dequantized error stays within half a quant step.
        let d = f16_to_f32(d_bits);
        out.extend_from_slice(&d_bits.to_le_bytes());
        for i in 0..Q8_0_BLOCK_VALUES {
            let v = chunk.get(i).copied().unwrap_or(0.0);
            let v = if v.is_finite() { v } else { 0.0 };
            let q = (v / d).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Dequantize Q8_0 blocks back to `count` F32 values (`q * d` per
/// value). `bytes` must hold exactly `ceil(count / 32)` blocks.
/// A non-finite or negative block scale is reported as corruption
/// rather than producing NaN/inf weights.
pub fn dequantize_q8_0(bytes: &[u8], count: usize) -> Result<Vec<f32>> {
    let blocks = count.div_ceil(Q8_0_BLOCK_VALUES);
    let expected = blocks
        .checked_mul(Q8_0_BLOCK_BYTES)
        .ok_or_else(|| Error::Checkpoint("gguf: q8_0 size overflow".into()))?;
    if bytes.len() != expected {
        return err(format!(
            "q8_0 data is {} bytes, expected {expected} for {count} values",
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(count);
    for block in bytes.chunks_exact(Q8_0_BLOCK_BYTES) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        if !d.is_finite() || d < 0.0 {
            return err("q8_0 block scale is not a finite non-negative number");
        }
        for &q in &block[2..] {
            out.push(q as i8 as f32 * d);
        }
    }
    out.truncate(count);
    Ok(out)
}

/// Quantize values as ggml Q4_0 blocks: per 32 values, an f16 scale
/// `d` followed by 16 bytes packing two 4-bit quants each. Byte `j`
/// holds value `j` in its low nibble and value `j + 16` in its high
/// nibble (ggml's layout); a value dequantizes as `d * (nibble - 8)`.
///
/// This engine writes a positive scale `d = max_abs / 7`, so the
/// block range is covered symmetrically by nibbles 1..=15
/// (`-7d..=7d`, error at most half a step, `max_abs / 14`) and no
/// value clips. (ggml's own quantizer instead signs the scale by the
/// largest-magnitude element; [`dequantize_q4_0`] accepts those
/// negative scales too, so ggml-written Q4_0 blocks read back
/// correctly.) A trailing partial block is zero-padded (pass the
/// true count to [`dequantize_q4_0`] to trim it back). Non-finite
/// inputs are stored as 0. The scale is saturated to the largest
/// finite f16, so blocks whose `max_abs` exceeds `7 * 65504`
/// saturate their quants instead of storing infinity.
pub fn quantize_q4_0(data: &[f32]) -> Vec<u8> {
    let blocks = data.len().div_ceil(Q4_0_BLOCK_VALUES);
    let mut out = Vec::with_capacity(blocks * Q4_0_BLOCK_BYTES);
    for chunk in data.chunks(Q4_0_BLOCK_VALUES) {
        let max_abs = chunk
            .iter()
            .filter(|v| v.is_finite())
            .fold(0.0f32, |acc, v| acc.max(v.abs()));
        if max_abs == 0.0 {
            out.extend_from_slice(&[0u8; Q4_0_BLOCK_BYTES]);
            continue;
        }
        let mut d_bits = f32_to_f16(max_abs / 7.0);
        if d_bits == 0 {
            d_bits = 1; // scale underflowed f16: use smallest subnormal
        } else if d_bits >= 0x7c00 {
            d_bits = 0x7bff; // saturate at largest finite f16
        }
        // Quantize against the scale as stored (f16-rounded), so the
        // dequantized error stays within half a quant step.
        let d = f16_to_f32(d_bits);
        out.extend_from_slice(&d_bits.to_le_bytes());
        let nibble = |i: usize| -> u8 {
            let v = chunk.get(i).copied().unwrap_or(0.0);
            let v = if v.is_finite() { v } else { 0.0 };
            ((v / d).round() + 8.0).clamp(0.0, 15.0) as u8
        };
        for j in 0..Q4_0_BLOCK_VALUES / 2 {
            out.push(nibble(j) | (nibble(j + Q4_0_BLOCK_VALUES / 2) << 4));
        }
    }
    out
}

/// Dequantize Q4_0 blocks back to `count` F32 values
/// (`d * (nibble - 8)` per value, low nibbles are the first 16
/// values of a block, high nibbles the last 16). `bytes` must hold
/// exactly `ceil(count / 32)` blocks. A non-finite block scale is
/// reported as corruption rather than producing NaN/inf weights; a
/// negative scale is accepted because ggml's own Q4_0 quantizer
/// writes signed scales.
pub fn dequantize_q4_0(bytes: &[u8], count: usize) -> Result<Vec<f32>> {
    let blocks = count.div_ceil(Q4_0_BLOCK_VALUES);
    let expected = blocks
        .checked_mul(Q4_0_BLOCK_BYTES)
        .ok_or_else(|| Error::Checkpoint("gguf: q4_0 size overflow".into()))?;
    if bytes.len() != expected {
        return err(format!(
            "q4_0 data is {} bytes, expected {expected} for {count} values",
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(count);
    for block in bytes.chunks_exact(Q4_0_BLOCK_BYTES) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        if !d.is_finite() {
            return err("q4_0 block scale is not a finite number");
        }
        let mut values = [0.0f32; Q4_0_BLOCK_VALUES];
        for (j, &byte) in block[2..].iter().enumerate() {
            values[j] = d * ((byte & 0x0f) as f32 - 8.0);
            values[j + Q4_0_BLOCK_VALUES / 2] = d * ((byte >> 4) as f32 - 8.0);
        }
        out.extend_from_slice(&values);
    }
    out.truncate(count);
    Ok(out)
}

/// True if a tensor of `numel` values can be stored as Q4_0/Q8_0
/// (ggml requires whole 32-value blocks).
fn quantizable(numel: usize) -> bool {
    numel >= Q8_0_BLOCK_VALUES && numel % Q8_0_BLOCK_VALUES == 0
}

/// Serialize metadata + F32 tensors as GGUF v3 bytes.
/// `general.alignment` is set automatically if absent.
pub fn write_gguf_bytes(metadata: &[(String, MetaValue)], tensors: &[Param]) -> Result<Vec<u8>> {
    write_gguf_bytes_quantized(metadata, tensors, Quantization::F32)
}

/// Serialize metadata + tensors as GGUF v3 bytes, storing eligible
/// tensors (element count a multiple of 32) in the `quant` format
/// ([`Quantization::Q8_0`] / [`Quantization::Q4_0`]); all other
/// tensors stay F32. When at least one tensor is quantized,
/// `mmte.quantization` metadata naming the format (`"q8_0"` /
/// `"q4_0"`) is added (any caller-supplied value for that key is
/// replaced). `general.alignment` is set automatically if absent.
pub fn write_gguf_bytes_quantized(
    metadata: &[(String, MetaValue)],
    tensors: &[Param],
    quant: Quantization,
) -> Result<Vec<u8>> {
    write_gguf_bytes_quantized_where(metadata, tensors, quant, |_| true)
}

/// Like [`write_gguf_bytes_quantized`], but only tensors for which
/// `select` returns true are eligible for quantization (the rest stay
/// F32 even if their element count is a multiple of 32). The
/// llama-architecture writer uses this to keep 1-D norm weights F32,
/// matching ggml/llama.cpp quantization practice.
pub(crate) fn write_gguf_bytes_quantized_where(
    metadata: &[(String, MetaValue)],
    tensors: &[Param],
    quant: Quantization,
    select: impl Fn(&Param) -> bool,
) -> Result<Vec<u8>> {
    // Encode each tensor first: (ggml type id, stored bytes).
    let mut encoded: Vec<(u32, Vec<u8>)> = Vec::with_capacity(tensors.len());
    let mut any_quantized = false;
    for tensor in tensors {
        if quant != Quantization::F32 && select(tensor) && quantizable(tensor.data.len()) {
            any_quantized = true;
            encoded.push(match quant {
                Quantization::Q8_0 => (TYPE_Q8_0, quantize_q8_0(&tensor.data)),
                Quantization::Q4_0 => (TYPE_Q4_0, quantize_q4_0(&tensor.data)),
                Quantization::F32 => unreachable!("guarded by quant != F32"),
            });
        } else {
            let mut bytes = Vec::with_capacity(tensor.data.len() * 4);
            for value in &tensor.data {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            encoded.push((TYPE_F32, bytes));
        }
    }

    let mut metadata: Vec<(String, MetaValue)> = metadata
        .iter()
        .filter(|(k, _)| k != "mmte.quantization")
        .cloned()
        .collect();
    if !metadata.iter().any(|(k, _)| k == "general.alignment") {
        metadata.push(("general.alignment".into(), MetaValue::U32(ALIGNMENT as u32)));
    }
    if any_quantized {
        metadata.push((
            "mmte.quantization".into(),
            MetaValue::Str(quant.name().into()),
        ));
    }
    // Tensor data offsets (aligned, relative to data start).
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cursor = 0usize;
    for (_, bytes) in &encoded {
        cursor = align_up(cursor, ALIGNMENT);
        offsets.push(cursor);
        cursor += bytes.len();
    }
    let data_len = cursor;

    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&VERSION.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, value) in &metadata {
        write_string(&mut buf, key);
        write_value(&mut buf, value);
    }
    for ((tensor, (tensor_type, _)), offset) in tensors.iter().zip(&encoded).zip(&offsets) {
        write_string(&mut buf, &tensor.name);
        buf.extend_from_slice(&(tensor.shape.len() as u32).to_le_bytes());
        // ggml convention: dims reversed (ne[0] = fastest-varying).
        for dim in tensor.shape.iter().rev() {
            buf.extend_from_slice(&(*dim as u64).to_le_bytes());
        }
        buf.extend_from_slice(&tensor_type.to_le_bytes());
        buf.extend_from_slice(&(*offset as u64).to_le_bytes());
    }
    let data_start = align_up(buf.len(), ALIGNMENT);
    buf.resize(data_start, 0);
    buf.resize(data_start + data_len, 0);
    for ((_, bytes), offset) in encoded.iter().zip(&offsets) {
        let start = data_start + offset;
        buf[start..start + bytes.len()].copy_from_slice(bytes);
    }
    Ok(buf)
}

/// Write a GGUF file to `path` (parent dirs created).
pub fn write_gguf(
    path: impl AsRef<Path>,
    metadata: &[(String, MetaValue)],
    tensors: &[Param],
) -> Result<()> {
    write_gguf_quantized(path, metadata, tensors, Quantization::F32)
}

/// Write a GGUF file to `path` with the given tensor quantization
/// (parent dirs created).
pub fn write_gguf_quantized(
    path: impl AsRef<Path>,
    metadata: &[(String, MetaValue)],
    tensors: &[Param],
    quant: Quantization,
) -> Result<()> {
    let bytes = write_gguf_bytes_quantized(metadata, tensors, quant)?;
    create_parent_dirs(path.as_ref())?;
    std::fs::write(path, bytes)?;
    Ok(())
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        if n > self.bytes.len().saturating_sub(self.pos) {
            return err("unexpected end of file");
        }
        let slice = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        if len > 64 * 1024 * 1024 {
            return err(format!("string length {len} is implausible"));
        }
        let bytes = self.take(len as usize)?;
        // GGUF strings are bytes; token strings may be non-UTF8 in
        // other files. Lossy-convert rather than failing the load.
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
    fn value(&mut self, value_type: u32, depth: usize) -> Result<MetaValue> {
        if depth > 4 {
            return err("metadata arrays nested too deep");
        }
        Ok(match value_type {
            0 => MetaValue::U32(self.u8()? as u32),
            1 => MetaValue::U32(self.u8()? as i8 as i32 as u32),
            2 => MetaValue::U32(self.u16()? as u32),
            3 => MetaValue::U32(self.u16()? as i16 as i32 as u32),
            T_UINT32 => MetaValue::U32(self.u32()?),
            5 => MetaValue::U32(self.u32()? as i32 as u32),
            T_FLOAT32 => MetaValue::F32(self.f32()?),
            T_BOOL => MetaValue::Bool(self.u8()? != 0),
            T_STRING => MetaValue::Str(self.string()?),
            T_ARRAY => {
                let elem_type = self.u32()?;
                let count = self.u64()?;
                if count > 16 * 1024 * 1024 {
                    return err(format!("array length {count} is implausible"));
                }
                match elem_type {
                    T_STRING => {
                        let mut items = Vec::with_capacity((count as usize).min(1024));
                        for _ in 0..count {
                            items.push(self.string()?);
                        }
                        MetaValue::ArrayStr(items)
                    }
                    T_FLOAT32 => {
                        let mut items = Vec::with_capacity((count as usize).min(1024));
                        for _ in 0..count {
                            items.push(self.f32()?);
                        }
                        MetaValue::ArrayF32(items)
                    }
                    T_INT32 => {
                        let mut items = Vec::with_capacity((count as usize).min(1024));
                        for _ in 0..count {
                            items.push(self.u32()? as i32);
                        }
                        MetaValue::ArrayI32(items)
                    }
                    T_UINT32 | 0 | 1 | 2 | 3 => {
                        let mut items = Vec::with_capacity((count as usize).min(1024));
                        for _ in 0..count {
                            match self.value(elem_type, depth + 1)? {
                                MetaValue::U32(v) => items.push(v),
                                _ => return err("unexpected array element"),
                            }
                        }
                        MetaValue::ArrayU32(items)
                    }
                    other => {
                        // Skip unsupported element arrays by parsing and
                        // discarding, so foreign GGUF metadata still loads.
                        for _ in 0..count {
                            let _ = self.value(other, depth + 1)?;
                        }
                        MetaValue::ArrayStr(Vec::new())
                    }
                }
            }
            T_UINT64 => MetaValue::U64(self.u64()?),
            11 => MetaValue::U64(self.u64()? as i64 as u64),
            T_FLOAT64 => MetaValue::F64(self.f64()?),
            other => return err(format!("unknown metadata value type {other}")),
        })
    }
}

/// Parse GGUF bytes (v2/v3; F32, Q4_0 and Q8_0 tensors — quantized
/// tensors are dequantized to F32 transparently, other tensor types
/// give a clear error rather than garbage weights). Malformed input
/// is an error, never a panic.
pub fn parse_gguf_bytes(bytes: &[u8]) -> Result<GgufFile> {
    let mut reader = Reader { bytes, pos: 0 };
    if reader.take(4)? != MAGIC {
        return err("bad magic, expected GGUF");
    }
    let version = reader.u32()?;
    if version != 2 && version != 3 {
        return err(format!("unsupported GGUF version {version}"));
    }
    let tensor_count = reader.u64()?;
    let kv_count = reader.u64()?;
    if tensor_count > 100_000 || kv_count > 100_000 {
        return err("implausible tensor/metadata counts");
    }
    let mut metadata = BTreeMap::new();
    for _ in 0..kv_count {
        let key = reader.string()?;
        let value_type = reader.u32()?;
        let value = reader.value(value_type, 0)?;
        metadata.insert(key, value);
    }
    struct Info {
        name: String,
        shape: Vec<usize>,
        tensor_type: u32,
        offset: usize,
        numel: usize,
    }
    let mut infos = Vec::with_capacity(tensor_count as usize);
    let mut total_numel = 0usize;
    for _ in 0..tensor_count {
        let name = reader.string()?;
        let n_dims = reader.u32()? as usize;
        if n_dims > 8 {
            return err(format!("tensor {name:?} has {n_dims} dims"));
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            let dim = reader.u64()?;
            if dim == 0 || dim > 1_000_000_000 {
                return err(format!("tensor {name:?} has implausible dim {dim}"));
            }
            dims.push(dim as usize);
        }
        let tensor_type = reader.u32()?;
        if tensor_type != TYPE_F32 && tensor_type != TYPE_Q4_0 && tensor_type != TYPE_Q8_0 {
            return err(format!(
                "tensor {name:?} has type {tensor_type}; only F32 (0), Q4_0 (2) and Q8_0 (8) are supported"
            ));
        }
        let offset = usize::try_from(reader.u64()?)
            .map_err(|_| Error::Checkpoint("gguf: tensor offset overflow".into()))?;
        let numel = dims
            .iter()
            .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
            .ok_or_else(|| {
                Error::Checkpoint(format!("gguf: tensor {name:?} element count overflow"))
            })?;
        if tensor_type != TYPE_F32 && !quantizable(numel) {
            let type_name = if tensor_type == TYPE_Q4_0 {
                "Q4_0"
            } else {
                "Q8_0"
            };
            return err(format!(
                "tensor {name:?} is {type_name} but has {numel} elements, not a multiple of 32"
            ));
        }
        // Tensors may alias the same data bytes, so the file size
        // does not bound the materialized element count; cap the
        // total (each element becomes an f32 plus a grad f32).
        total_numel = total_numel
            .checked_add(numel)
            .ok_or_else(|| Error::Checkpoint("gguf: total tensor element count overflow".into()))?;
        if total_numel > MAX_MODEL_PARAMS {
            return err(format!(
                "tensors hold {total_numel} elements in total (limit {MAX_MODEL_PARAMS})"
            ));
        }
        dims.reverse(); // back to row-major shape
        infos.push(Info {
            name,
            shape: dims,
            tensor_type,
            offset,
            numel,
        });
    }
    let alignment = metadata
        .get("general.alignment")
        .and_then(|v| v.as_u32())
        .unwrap_or(ALIGNMENT as u32) as usize;
    if alignment == 0 || !alignment.is_power_of_two() || alignment > 4096 {
        return err(format!("invalid general.alignment {alignment}"));
    }
    let data_start = align_up(reader.pos, alignment);
    let mut tensors = Vec::with_capacity(infos.len());
    for info in infos {
        let start = data_start
            .checked_add(info.offset)
            .ok_or_else(|| Error::Checkpoint("gguf: tensor offset overflow".into()))?;
        let byte_len = match info.tensor_type {
            TYPE_Q4_0 => (info.numel / Q4_0_BLOCK_VALUES).checked_mul(Q4_0_BLOCK_BYTES),
            TYPE_Q8_0 => (info.numel / Q8_0_BLOCK_VALUES).checked_mul(Q8_0_BLOCK_BYTES),
            _ => info.numel.checked_mul(4),
        }
        .ok_or_else(|| Error::Checkpoint("gguf: tensor size overflow".into()))?;
        if start
            .checked_add(byte_len)
            .is_none_or(|end| end > bytes.len())
        {
            return err(format!(
                "tensor {:?} data extends past end of file",
                info.name
            ));
        }
        let raw = &bytes[start..start + byte_len];
        let data = if info.tensor_type != TYPE_F32 {
            let dequantized = if info.tensor_type == TYPE_Q4_0 {
                dequantize_q4_0(raw, info.numel)
            } else {
                dequantize_q8_0(raw, info.numel)
            };
            dequantized.map_err(|e| {
                let msg = e.to_string();
                let detail = msg.strip_prefix("gguf: ").unwrap_or(&msg);
                Error::Checkpoint(format!("gguf: tensor {:?}: {detail}", info.name))
            })?
        } else {
            raw.chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        };
        tensors.push(Param::new(info.name, info.shape, data)?);
    }
    Ok(GgufFile {
        version,
        metadata,
        tensors,
    })
}

/// Read and parse a GGUF file.
pub fn read_gguf(path: impl AsRef<Path>) -> Result<GgufFile> {
    let bytes = std::fs::read(path)?;
    parse_gguf_bytes(&bytes)
}

/// True if the bytes start with the GGUF magic.
pub fn is_gguf(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC)
}

// ------------------------------------------------- model <-> GGUF mapping

fn meta_str(key: &str, value: &str) -> (String, MetaValue) {
    (key.into(), MetaValue::Str(value.into()))
}
fn meta_u32(key: &str, value: usize) -> (String, MetaValue) {
    (key.into(), MetaValue::U32(value as u32))
}
fn meta_strs(key: &str, values: &[String]) -> (String, MetaValue) {
    (key.into(), MetaValue::ArrayStr(values.to_vec()))
}
fn meta_f32s(key: &str, values: &[f32]) -> (String, MetaValue) {
    (key.into(), MetaValue::ArrayF32(values.to_vec()))
}

fn require<'a>(file: &'a GgufFile, key: &str) -> Result<&'a MetaValue> {
    file.metadata
        .get(key)
        .ok_or_else(|| Error::Checkpoint(format!("gguf: missing metadata {key:?}")))
}
fn require_str(file: &GgufFile, key: &str) -> Result<String> {
    require(file, key)?
        .as_str()
        .map(|s| s.to_owned())
        .ok_or_else(|| Error::Checkpoint(format!("gguf: metadata {key:?} must be a string")))
}
fn require_u32(file: &GgufFile, key: &str) -> Result<usize> {
    require(file, key)?
        .as_u32()
        .map(|v| v as usize)
        .ok_or_else(|| Error::Checkpoint(format!("gguf: metadata {key:?} must be an integer")))
}
fn require_strs(file: &GgufFile, key: &str) -> Result<Vec<String>> {
    require(file, key)?
        .as_str_array()
        .map(|v| v.to_vec())
        .ok_or_else(|| Error::Checkpoint(format!("gguf: metadata {key:?} must be a string array")))
}
fn require_f32s(file: &GgufFile, key: &str) -> Result<Vec<f32>> {
    require(file, key)?
        .as_f32_array()
        .map(|v| v.to_vec())
        .ok_or_else(|| Error::Checkpoint(format!("gguf: metadata {key:?} must be a float array")))
}

/// Save an MLP model as GGUF (`general.architecture = "mmte-mlp"`).
pub fn save_mlp_gguf(path: impl AsRef<Path>, model: &ModelFile) -> Result<()> {
    save_mlp_gguf_quantized(path, model, Quantization::F32)
}

/// Save an MLP model as GGUF with the given tensor quantization
/// (see [`Quantization`]; eligible tensors only, biases may stay F32).
pub fn save_mlp_gguf_quantized(
    path: impl AsRef<Path>,
    model: &ModelFile,
    quant: Quantization,
) -> Result<()> {
    let metadata = vec![
        meta_str("general.architecture", "mmte-mlp"),
        meta_str("general.name", &model.label_name),
        meta_str(
            "mmte.task",
            if model.classification {
                "classification"
            } else {
                "regression"
            },
        ),
        meta_str("mmte.activation", model.activation.name()),
        (
            "mmte.sizes".into(),
            MetaValue::ArrayU32(model.sizes.iter().map(|s| *s as u32).collect()),
        ),
        meta_strs("mmte.feature_names", &model.feature_names),
        meta_str("mmte.label_name", &model.label_name),
        meta_strs("mmte.class_names", &model.class_names),
        meta_strs("mmte.output_names", &model.output_names),
        meta_f32s("mmte.standardization.mean", &model.mean),
        meta_f32s("mmte.standardization.std", &model.std),
        meta_f32s("mmte.target_standardization.mean", &model.target_mean),
        meta_f32s("mmte.target_standardization.std", &model.target_std),
        ("mmte.final_loss".into(), MetaValue::F64(model.final_loss)),
        (
            "mmte.has_final_accuracy".into(),
            MetaValue::Bool(model.final_accuracy.is_some()),
        ),
        (
            "mmte.final_accuracy".into(),
            MetaValue::F64(model.final_accuracy.unwrap_or(0.0)),
        ),
    ];
    write_gguf_quantized(path, &metadata, &model.params, quant)
}

pub fn mlp_from_gguf(file: &GgufFile) -> Result<ModelFile> {
    let task = require_str(file, "mmte.task")?;
    let classification = match task.as_str() {
        "classification" => true,
        "regression" => false,
        other => return err(format!("unknown mmte.task {other:?}")),
    };
    let activation_name = require_str(file, "mmte.activation")?;
    let activation = Activation::from_name(&activation_name).ok_or_else(|| {
        Error::Checkpoint(format!("gguf: unknown activation {activation_name:?}"))
    })?;
    let sizes = require(file, "mmte.sizes")?
        .as_u32_array()
        .map(|v| v.iter().map(|s| *s as usize).collect::<Vec<_>>())
        .ok_or_else(|| Error::Checkpoint("gguf: mmte.sizes must be an integer array".into()))?;
    let has_accuracy = require(file, "mmte.has_final_accuracy")?
        .as_bool()
        .unwrap_or(false);
    let model = ModelFile {
        sizes,
        activation,
        classification,
        feature_names: require_strs(file, "mmte.feature_names")?,
        label_name: require_str(file, "mmte.label_name")?,
        class_names: require_strs(file, "mmte.class_names")?,
        output_names: require_strs(file, "mmte.output_names")?,
        mean: require_f32s(file, "mmte.standardization.mean")?,
        std: require_f32s(file, "mmte.standardization.std")?,
        target_mean: require_f32s(file, "mmte.target_standardization.mean")?,
        target_std: require_f32s(file, "mmte.target_standardization.std")?,
        final_loss: require(file, "mmte.final_loss")?.as_f64().unwrap_or(0.0),
        final_accuracy: if has_accuracy {
            require(file, "mmte.final_accuracy")?.as_f64()
        } else {
            None
        },
        params: file.tensors.clone(),
    };
    if model.mean.len() != model.feature_names.len() || model.std.len() != model.feature_names.len()
    {
        return err("standardization stats do not match feature names");
    }
    model.to_mlp()?; // validate architecture vs tensors
    Ok(model)
}

/// Save a text (GPT) model as GGUF (`general.architecture = "mmte-gpt"`).
/// Tokenizer merges are stored in `tokenizer.ggml.merges` ("a b" pairs)
/// and the vocab size in `tokenizer.ggml.tokens` length terms
/// (`mmte.vocab_size`), so the file is self-contained for this engine.
pub fn save_text_gguf(path: impl AsRef<Path>, model: &TextModelFile) -> Result<()> {
    save_text_gguf_quantized(path, model, Quantization::F32)
}

/// Save a text (GPT) model as GGUF with the given tensor quantization.
pub fn save_text_gguf_quantized(
    path: impl AsRef<Path>,
    model: &TextModelFile,
    quant: Quantization,
) -> Result<()> {
    let merges: Vec<String> = model
        .merges
        .iter()
        .map(|(a, b)| format!("{a} {b}"))
        .collect();
    let metadata = vec![
        meta_str("general.architecture", "mmte-gpt"),
        meta_str("general.name", "mm-ai-train-engine text model"),
        meta_u32("mmte-gpt.context_length", model.config.context),
        meta_u32("mmte-gpt.embedding_length", model.config.d_model),
        meta_u32("mmte-gpt.block_count", model.config.n_layer),
        meta_u32("mmte-gpt.attention.head_count", model.config.n_head),
        meta_u32("mmte.vocab_size", model.config.vocab_size),
        meta_str("tokenizer.ggml.model", "mmte-bpe"),
        meta_strs("tokenizer.ggml.merges", &merges),
        ("mmte.final_loss".into(), MetaValue::F64(model.final_loss)),
        meta_u32("mmte.train_tokens", model.train_tokens),
    ];
    write_gguf_quantized(path, &metadata, &model.params, quant)
}

pub fn text_from_gguf(file: &GgufFile) -> Result<TextModelFile> {
    let config = GptConfig {
        vocab_size: require_u32(file, "mmte.vocab_size")?,
        context: require_u32(file, "mmte-gpt.context_length")?,
        d_model: require_u32(file, "mmte-gpt.embedding_length")?,
        n_layer: require_u32(file, "mmte-gpt.block_count")?,
        n_head: require_u32(file, "mmte-gpt.attention.head_count")?,
    };
    config.validate()?;
    let merge_strings = require_strs(file, "tokenizer.ggml.merges")?;
    let mut merges = Vec::with_capacity(merge_strings.len());
    for entry in &merge_strings {
        let mut parts = entry.split_whitespace();
        let a: usize = parts
            .next()
            .and_then(|p| p.parse().ok())
            .ok_or_else(|| Error::Checkpoint(format!("gguf: bad merge entry {entry:?}")))?;
        let b: usize = parts
            .next()
            .and_then(|p| p.parse().ok())
            .ok_or_else(|| Error::Checkpoint(format!("gguf: bad merge entry {entry:?}")))?;
        merges.push((a, b));
    }
    let model = TextModelFile {
        config,
        merges,
        final_loss: require(file, "mmte.final_loss")?.as_f64().unwrap_or(0.0),
        train_tokens: require_u32(file, "mmte.train_tokens")?,
        params: file.tensors.clone(),
    };
    model.tokenizer()?;
    model.to_gpt()?;
    Ok(model)
}

/// Save an image (CNN) model as GGUF (`general.architecture = "mmte-cnn"`).
pub fn save_image_gguf(path: impl AsRef<Path>, model: &ImageModelFile) -> Result<()> {
    save_image_gguf_quantized(path, model, Quantization::F32)
}

/// Save an image (CNN) model as GGUF with the given tensor quantization.
pub fn save_image_gguf_quantized(
    path: impl AsRef<Path>,
    model: &ImageModelFile,
    quant: Quantization,
) -> Result<()> {
    let metadata = vec![
        meta_str("general.architecture", "mmte-cnn"),
        meta_str("general.name", "mm-ai-train-engine image model"),
        meta_u32("mmte.input_size", model.config.input_size),
        meta_u32("mmte.channels1", model.config.channels1),
        meta_u32("mmte.channels2", model.config.channels2),
        meta_u32("mmte.num_classes", model.config.num_classes),
        meta_strs("mmte.class_names", &model.class_names),
        ("mmte.final_loss".into(), MetaValue::F64(model.final_loss)),
        (
            "mmte.has_final_accuracy".into(),
            MetaValue::Bool(model.final_accuracy.is_some()),
        ),
        (
            "mmte.final_accuracy".into(),
            MetaValue::F64(model.final_accuracy.unwrap_or(0.0)),
        ),
        meta_u32("mmte.train_images", model.train_images),
    ];
    write_gguf_quantized(path, &metadata, &model.params, quant)
}

pub fn image_from_gguf(file: &GgufFile) -> Result<ImageModelFile> {
    let config = CnnConfig {
        input_size: require_u32(file, "mmte.input_size")?,
        channels1: require_u32(file, "mmte.channels1")?,
        channels2: require_u32(file, "mmte.channels2")?,
        num_classes: require_u32(file, "mmte.num_classes")?,
    };
    config.validate()?;
    let has_accuracy = require(file, "mmte.has_final_accuracy")?
        .as_bool()
        .unwrap_or(false);
    let model = ImageModelFile {
        config,
        class_names: require_strs(file, "mmte.class_names")?,
        final_loss: require(file, "mmte.final_loss")?.as_f64().unwrap_or(0.0),
        final_accuracy: if has_accuracy {
            require(file, "mmte.final_accuracy")?.as_f64()
        } else {
            None
        },
        train_images: require_u32(file, "mmte.train_images")?,
        params: file.tensors.clone(),
    };
    model.to_cnn()?;
    Ok(model)
}

/// Save an audio model as GGUF (`general.architecture = "mmte-audio"`).
pub fn save_audio_gguf(path: impl AsRef<Path>, model: &AudioModelFile) -> Result<()> {
    save_audio_gguf_quantized(path, model, Quantization::F32)
}

pub fn save_audio_gguf_quantized(
    path: impl AsRef<Path>,
    model: &AudioModelFile,
    quant: Quantization,
) -> Result<()> {
    let bytes = audio_gguf_bytes_quantized(model, quant)?;
    create_parent_dirs(path.as_ref())?;
    std::fs::write(path, bytes)?;
    Ok(())
}

/// Serialize an audio model as GGUF bytes (FFI/app use).
pub fn audio_gguf_bytes_quantized(model: &AudioModelFile, quant: Quantization) -> Result<Vec<u8>> {
    let clf = &model.classifier;
    let mut sizes = vec![clf.input_dim()];
    sizes.extend(clf.hidden_sizes());
    sizes.push(clf.num_classes());
    let metadata = vec![
        meta_str("general.architecture", "mmte-audio"),
        meta_str("general.name", "mm-ai-train-engine audio model"),
        meta_str("mmte.activation", clf.activation_name()),
        (
            "mmte.sizes".into(),
            MetaValue::ArrayU32(sizes.iter().map(|s| *s as u32).collect()),
        ),
        meta_strs("mmte.class_names", clf.classes()),
        meta_u32("mmte.feature_dim", clf.input_dim()),
        meta_u32("mmte.mel_bins", crate::audio::MEL_BINS),
        meta_u32("mmte.sample_rate", clf.sample_rate() as usize),
        meta_f32s("mmte.feature_mean", clf.feature_mean()),
        meta_f32s("mmte.feature_std", clf.feature_std()),
        ("mmte.final_loss".into(), MetaValue::F64(model.final_loss)),
        (
            "mmte.has_final_accuracy".into(),
            MetaValue::Bool(model.final_accuracy.is_some()),
        ),
        (
            "mmte.final_accuracy".into(),
            MetaValue::F64(model.final_accuracy.unwrap_or(0.0)),
        ),
        meta_u32("mmte.train_files", model.train_files),
    ];
    let mut params = Vec::new();
    for (i, (weight, bias)) in clf.layers().iter().enumerate() {
        let in_dim = weight.len();
        let out_dim = bias.len();
        let mut data = Vec::with_capacity(in_dim * out_dim);
        for row in weight {
            data.extend_from_slice(row);
        }
        params.push(Param::new(
            format!("layer{i}.weight"),
            vec![in_dim, out_dim],
            data,
        )?);
        params.push(Param::new(
            format!("layer{i}.bias"),
            vec![out_dim],
            bias.clone(),
        )?);
    }
    write_gguf_bytes_quantized(&metadata, &params, quant)
}

pub fn audio_from_gguf(file: &GgufFile) -> Result<AudioModelFile> {
    let classes = require_strs(file, "mmte.class_names")?;
    let sizes = require(file, "mmte.sizes")?
        .as_u32_array()
        .map(|v| v.iter().map(|s| *s as usize).collect::<Vec<_>>())
        .ok_or_else(|| Error::Checkpoint("gguf: mmte.sizes must be an integer array".into()))?;
    if sizes.len() < 2 {
        return err("gguf: mmte.sizes needs at least [input, classes]");
    }
    let mut layers = Vec::new();
    for i in 0..sizes.len() - 1 {
        let (in_dim, out_dim) = (sizes[i], sizes[i + 1]);
        let w = file
            .tensors
            .iter()
            .find(|t| t.name == format!("layer{i}.weight"))
            .ok_or_else(|| Error::Checkpoint(format!("gguf: missing tensor layer{i}.weight")))?;
        let b = file
            .tensors
            .iter()
            .find(|t| t.name == format!("layer{i}.bias"))
            .ok_or_else(|| Error::Checkpoint(format!("gguf: missing tensor layer{i}.bias")))?;
        if w.data.len() != in_dim * out_dim || b.data.len() != out_dim {
            return err(format!("gguf: layer{i} tensor size mismatch"));
        }
        let weight: Vec<Vec<f32>> = (0..in_dim)
            .map(|r| w.data[r * out_dim..(r + 1) * out_dim].to_vec())
            .collect();
        layers.push((weight, b.data.clone()));
    }
    let classifier = crate::audio::AudioClassifier::from_parts(
        classes,
        layers,
        require_f32s(file, "mmte.feature_mean")?,
        require_f32s(file, "mmte.feature_std")?,
        require_u32(file, "mmte.sample_rate")? as u32,
    )?;
    let has_accuracy = require(file, "mmte.has_final_accuracy")?
        .as_bool()
        .unwrap_or(false);
    Ok(AudioModelFile {
        classifier,
        final_loss: require(file, "mmte.final_loss")?.as_f64().unwrap_or(0.0),
        final_accuracy: if has_accuracy {
            require(file, "mmte.final_accuracy")?.as_f64()
        } else {
            None
        },
        train_files: require_u32(file, "mmte.train_files")?,
    })
}

/// Save a forecast model as GGUF (`general.architecture = "mmte-forecast"`).
pub fn save_forecast_gguf(path: impl AsRef<Path>, model: &ForecastModelFile) -> Result<()> {
    save_forecast_gguf_quantized(path, model, Quantization::F32)
}

pub fn save_forecast_gguf_quantized(
    path: impl AsRef<Path>,
    model: &ForecastModelFile,
    quant: Quantization,
) -> Result<()> {
    let bytes = forecast_gguf_bytes_quantized(model, quant)?;
    create_parent_dirs(path.as_ref())?;
    std::fs::write(path, bytes)?;
    Ok(())
}

/// Serialize a forecast model as GGUF bytes (FFI/app use).
///
/// Both kinds are written: `mmte.forecast_kind` is `"mlp"` or `"gru"`
/// (GRU files also carry `mmte.gru_hidden`, and `mmte.sizes` is
/// `[window, hidden, horizon]`; MLP `mmte.sizes` is the layer sizes,
/// whose first entry is `window * columns`).
///
/// Multivariate models (more than one input column, or named columns)
/// additionally carry `mmte.forecast_columns` (string array, input
/// order), `mmte.forecast_column_count`, `mmte.forecast_target`
/// (target column index), `mmte.forecast_target_name`, and per-column
/// `mmte.forecast_means` / `mmte.forecast_stds` (f32 arrays);
/// `mmte.mean` / `mmte.std` remain the target column's stats. A plain
/// univariate model writes none of these keys, and a file without them
/// loads as one column.
///
/// Interval calibration, when present, is written as
/// `mmte.forecast_interval_q80` / `_q90` / `_q95` (f32 arrays, one
/// half-width per horizon step) plus `mmte.forecast_interval_windows`
/// (calibration window count); a file without them loads with no
/// calibration and interval prediction errors asking for a retrain.
/// A future-exogenous model (either kind) carries
/// `mmte.forecast_future_exog = true` (absent/false = plain model).
/// For the MLP its `mmte.sizes[0]` includes the future exogenous
/// inputs; for the GRU `mmte.sizes` stays `[window, hidden, horizon]`
/// (the sequence extends over the horizon at predict time, which the
/// flag alone records).
/// Tensors are the model's parameters under their own names
/// (`layer{i}.*` for MLP, `gru.*` + `head.*` for GRU). Q8_0/Q4_0
/// quantization applies to eligible tensors of either kind exactly as
/// for the other architectures (element count a multiple of 32; the
/// rest stay F32) and dequantizes transparently on load — lossy, so a
/// quantized GRU's predictions drift slightly from the F32 original,
/// recurrently compounded over the window.
pub fn forecast_gguf_bytes_quantized(
    model: &ForecastModelFile,
    quant: Quantization,
) -> Result<Vec<u8>> {
    let m = &model.model;
    let mut metadata = vec![
        meta_str("general.architecture", "mmte-forecast"),
        meta_str("general.name", "mm-ai-train-engine forecast model"),
        meta_str("mmte.forecast_kind", m.kind().name()),
        meta_str("mmte.activation", m.activation().name()),
        (
            "mmte.sizes".into(),
            MetaValue::ArrayU32(m.sizes().iter().map(|s| *s as u32).collect()),
        ),
        meta_u32("mmte.window", m.window()),
        meta_u32("mmte.horizon", m.horizon()),
        ("mmte.mean".into(), MetaValue::F64(m.mean() as f64)),
        ("mmte.std".into(), MetaValue::F64(m.std() as f64)),
        ("mmte.val_mae".into(), MetaValue::F64(model.val_mae)),
        ("mmte.val_rmse".into(), MetaValue::F64(model.val_rmse)),
        (
            "mmte.naive_val_mae".into(),
            MetaValue::F64(model.naive_val_mae),
        ),
        (
            "mmte.naive_val_rmse".into(),
            MetaValue::F64(model.naive_val_rmse),
        ),
        meta_u32("mmte.train_points", model.train_points),
    ];
    if let Some(hidden) = m.gru_hidden() {
        metadata.push(meta_u32("mmte.gru_hidden", hidden));
    }
    if m.future_exog() {
        metadata.push(("mmte.forecast_future_exog".into(), MetaValue::Bool(true)));
    }
    if let Some(calibration) = m.interval_calibration() {
        metadata.push(meta_f32s(
            "mmte.forecast_interval_q80",
            calibration.half_widths(80)?,
        ));
        metadata.push(meta_f32s(
            "mmte.forecast_interval_q90",
            calibration.half_widths(90)?,
        ));
        metadata.push(meta_f32s(
            "mmte.forecast_interval_q95",
            calibration.half_widths(95)?,
        ));
        metadata.push(meta_u32(
            "mmte.forecast_interval_windows",
            calibration.windows(),
        ));
    }
    if m.n_columns() > 1 || !m.column_names().is_empty() {
        let names: Vec<String> = if m.column_names().is_empty() {
            (0..m.n_columns()).map(|i| format!("col{i}")).collect()
        } else {
            m.column_names().to_vec()
        };
        metadata.push(meta_strs("mmte.forecast_columns", &names));
        metadata.push(meta_u32("mmte.forecast_column_count", m.n_columns()));
        metadata.push(meta_u32("mmte.forecast_target", m.target_idx()));
        if let Some(target) = m.target_name() {
            metadata.push(meta_str("mmte.forecast_target_name", target));
        }
        metadata.push(meta_f32s("mmte.forecast_means", m.means()));
        metadata.push(meta_f32s("mmte.forecast_stds", m.stds()));
    }
    write_gguf_bytes_quantized(&metadata, m.params(), quant)
}

/// Rebuild a forecast model from a parsed GGUF file.
///
/// `mmte.forecast_kind` selects the architecture; a file without it
/// (written before the GRU existed) loads as MLP, exactly as before.
/// Multivariate metadata (`mmte.forecast_columns` /
/// `mmte.forecast_column_count` / `mmte.forecast_target` /
/// `mmte.forecast_means` / `mmte.forecast_stds`) is likewise optional:
/// absent means one unnamed column (target 0, stats from
/// `mmte.mean`/`mmte.std`). When any of it is present it must be
/// complete and self-consistent (count in `1..=MAX_COLUMNS`, target in
/// range, names/means/stds arrays matching the count, scalar
/// mean/std equal to the target column's stats).
/// An unknown or non-string kind, a GRU file whose `mmte.sizes` /
/// `mmte.gru_hidden` disagree, or tensors that do not match the
/// declared architecture (count, names, shapes, non-finite GRU
/// weights, caps) are clear errors, never panics. Interval metadata
/// (`mmte.forecast_interval_q80/q90/q95/windows`) is all-or-nothing
/// and must match the horizon with ordered non-negative widths;
/// `mmte.forecast_future_exog` must be a bool, and true requires at
/// least two columns (either kind: an MLP whose input width includes
/// the future exogenous inputs, or a GRU whose sequence extends over
/// the horizon — its `mmte.sizes` stays `[window, hidden, horizon]`).
pub fn forecast_from_gguf(file: &GgufFile) -> Result<ForecastModelFile> {
    use crate::forecast::{ForecastKind, ForecastModel};

    let kind = match file.metadata.get("mmte.forecast_kind") {
        None => ForecastKind::Mlp,
        Some(value) => {
            let name = value.as_str().ok_or_else(|| {
                Error::Checkpoint("gguf: metadata \"mmte.forecast_kind\" must be a string".into())
            })?;
            ForecastKind::from_name(name).ok_or_else(|| {
                Error::Checkpoint(format!("gguf: unknown mmte.forecast_kind {name:?}"))
            })?
        }
    };
    let sizes = require(file, "mmte.sizes")?
        .as_u32_array()
        .map(|v| v.iter().map(|s| *s as usize).collect::<Vec<_>>())
        .ok_or_else(|| Error::Checkpoint("gguf: mmte.sizes must be an integer array".into()))?;
    let window = require_u32(file, "mmte.window")?;
    let horizon = require_u32(file, "mmte.horizon")?;
    let mean = require(file, "mmte.mean")?
        .as_f64()
        .ok_or_else(|| Error::Checkpoint("gguf: metadata \"mmte.mean\" must be a float".into()))?
        as f32;
    let std = require(file, "mmte.std")?
        .as_f64()
        .ok_or_else(|| Error::Checkpoint("gguf: metadata \"mmte.std\" must be a float".into()))?
        as f32;

    // Multivariate metadata: all-or-nothing (see doc comment).
    let multi_keys = [
        "mmte.forecast_columns",
        "mmte.forecast_column_count",
        "mmte.forecast_target",
        "mmte.forecast_means",
        "mmte.forecast_stds",
    ];
    let (means, stds, target_idx, column_names) =
        if multi_keys.iter().any(|k| file.metadata.contains_key(*k)) {
            let count = require_u32(file, "mmte.forecast_column_count")?;
            if count == 0 || count > crate::forecast::MAX_COLUMNS {
                return err(format!(
                    "mmte.forecast_column_count {count} out of range 1..={}",
                    crate::forecast::MAX_COLUMNS
                ));
            }
            let target_idx = require_u32(file, "mmte.forecast_target")?;
            if target_idx >= count {
                return err(format!(
                    "mmte.forecast_target {target_idx} out of range for {count} columns"
                ));
            }
            let names: Vec<String> = match file.metadata.get("mmte.forecast_columns") {
                Some(value) => value.as_str_array().map(|v| v.to_vec()).ok_or_else(|| {
                    Error::Checkpoint("gguf: mmte.forecast_columns must be a string array".into())
                })?,
                None => Vec::new(),
            };
            if !names.is_empty() && names.len() != count {
                return err(format!(
                    "mmte.forecast_columns has {} names for {count} columns",
                    names.len()
                ));
            }
            if let Some(target_name) = file
                .metadata
                .get("mmte.forecast_target_name")
                .and_then(|v| v.as_str())
            {
                if names.get(target_idx).is_some_and(|n| n != target_name) {
                    return err(format!(
                        "mmte.forecast_target_name {target_name:?} does not match \
                         column {target_idx} {:?}",
                        names[target_idx]
                    ));
                }
            }
            let means: Vec<f32> = require(file, "mmte.forecast_means")?
                .as_f32_array()
                .map(|v| v.to_vec())
                .ok_or_else(|| {
                    Error::Checkpoint("gguf: mmte.forecast_means must be an f32 array".into())
                })?;
            let stds: Vec<f32> = require(file, "mmte.forecast_stds")?
                .as_f32_array()
                .map(|v| v.to_vec())
                .ok_or_else(|| {
                    Error::Checkpoint("gguf: mmte.forecast_stds must be an f32 array".into())
                })?;
            if means.len() != count || stds.len() != count {
                return err(format!(
                    "mmte.forecast_means/stds have {}/{} values for {count} columns",
                    means.len(),
                    stds.len()
                ));
            }
            if means[target_idx] != mean || stds[target_idx] != std {
                return err("mmte.mean/std do not match the target column's \
                     mmte.forecast_means/stds");
            }
            (means, stds, target_idx, names)
        } else {
            (vec![mean], vec![std], 0, Vec::new())
        };

    let future_exog = match file.metadata.get("mmte.forecast_future_exog") {
        None => false,
        Some(value) => value.as_bool().ok_or_else(|| {
            Error::Checkpoint("gguf: metadata \"mmte.forecast_future_exog\" must be a bool".into())
        })?,
    };
    if future_exog && means.len() < 2 {
        return err("mmte.forecast_future_exog is true but the model has fewer than 2 columns");
    }
    let interval_keys = [
        "mmte.forecast_interval_q80",
        "mmte.forecast_interval_q90",
        "mmte.forecast_interval_q95",
        "mmte.forecast_interval_windows",
    ];
    let calibration = if interval_keys.iter().any(|k| file.metadata.contains_key(*k)) {
        let widths = |key: &str| -> Result<Vec<f32>> {
            require(file, key)?
                .as_f32_array()
                .map(|v| v.to_vec())
                .ok_or_else(|| Error::Checkpoint(format!("gguf: {key} must be an f32 array")))
        };
        let calibration = crate::forecast::IntervalCalibration::new(
            require_u32(file, "mmte.forecast_interval_windows")?,
            widths("mmte.forecast_interval_q80")?,
            widths("mmte.forecast_interval_q90")?,
            widths("mmte.forecast_interval_q95")?,
        )
        .map_err(|e| Error::Checkpoint(format!("gguf: {e}")))?;
        if calibration.horizon() != horizon {
            return err(format!(
                "mmte.forecast_interval_* cover {} steps, mmte.horizon is {horizon}",
                calibration.horizon()
            ));
        }
        Some(calibration)
    } else {
        None
    };

    let mut model = match kind {
        ForecastKind::Mlp => {
            let activation_name = require_str(file, "mmte.activation")?;
            let activation = Activation::from_name(&activation_name).ok_or_else(|| {
                Error::Checkpoint(format!("gguf: unknown activation {activation_name:?}"))
            })?;
            let mut mlp = crate::nn::Mlp::new(&sizes, activation, &mut crate::rng::Rng::new(0))?;
            if mlp.params().len() != file.tensors.len() {
                return err("gguf: forecast tensor count does not match mmte.sizes");
            }
            for (dst, src) in mlp.params_mut().iter_mut().zip(&file.tensors) {
                if dst.name != src.name
                    || dst.shape != src.shape
                    || dst.data.len() != src.data.len()
                {
                    return err(format!(
                        "gguf: forecast tensor {:?} does not match architecture",
                        src.name
                    ));
                }
                dst.data.copy_from_slice(&src.data);
            }
            ForecastModel::from_parts_multi_future_exog(
                window,
                horizon,
                &means,
                &stds,
                target_idx,
                column_names,
                mlp,
                future_exog,
            )?
        }
        ForecastKind::Gru => {
            let hidden = require_u32(file, "mmte.gru_hidden")?;
            if sizes != [window, hidden, horizon] {
                return err(format!(
                    "gguf: forecast GRU mmte.sizes {sizes:?} does not match \
                     [window {window}, gru_hidden {hidden}, horizon {horizon}]"
                ));
            }
            ForecastModel::from_parts_gru_multi_future_exog(
                window,
                horizon,
                &means,
                &stds,
                target_idx,
                column_names,
                hidden,
                file.tensors.clone(),
                future_exog,
            )?
        }
    };
    if let Some(calibration) = calibration {
        model.set_interval_calibration(calibration)?;
    }
    Ok(ForecastModelFile {
        model,
        val_mae: require(file, "mmte.val_mae")?.as_f64().unwrap_or(0.0),
        val_rmse: require(file, "mmte.val_rmse")?.as_f64().unwrap_or(0.0),
        naive_val_mae: require(file, "mmte.naive_val_mae")?.as_f64().unwrap_or(0.0),
        naive_val_rmse: require(file, "mmte.naive_val_rmse")?
            .as_f64()
            .unwrap_or(0.0),
        train_points: require_u32(file, "mmte.train_points")?,
    })
}

/// Architecture string of a GGUF file, if present.
pub fn architecture(file: &GgufFile) -> Option<&str> {
    file.metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
}

/// Quantization the file's tensors were stored with, from
/// `mmte.quantization` metadata (`None` for plain F32 files written
/// before quantization existed, or by other tools).
pub fn quantization(file: &GgufFile) -> Option<&str> {
    file.metadata
        .get("mmte.quantization")
        .and_then(|v| v.as_str())
}

// ------------------------------------------- llama.cpp compatibility spike
//
// Result of the v1.1 spike (docs/en/09-llama-gguf.md): a trained
// `mmte-gpt` model cannot be converted losslessly into a llama.cpp
// `llama`-architecture GGUF, because the two architectures compute
// different functions (learned positions vs RoPE, LayerNorm vs
// RMSNorm, two-matrix GELU MLP vs three-matrix SwiGLU, biases vs
// none). Relabelling would produce a file that may load but computes
// garbage, so this engine deliberately does not offer such an export.
// What it offers instead is a measured report of exactly what blocks
// conversion for a given model, so a future CLI flag can fail honestly
// with reasons instead of writing a misleading file. Genuine
// compatibility requires training a llama-shaped model natively
// (roadmap in the doc), at which point the exact-copy tensors and
// metadata listed in the report carry over unchanged.

/// One reason a model cannot be exported as llama-architecture GGUF.
#[derive(Debug, Clone, PartialEq)]
pub struct LlamaBlocker {
    /// Component name, e.g. `"positions"`, `"normalization"`, `"ffn"`,
    /// `"biases"`, `"tokenizer"`.
    pub component: &'static str,
    /// What this engine's GPT does, with measured values from the model.
    pub ours: String,
    /// What llama.cpp's `llama` architecture computes instead.
    pub llama: &'static str,
    /// Why no weight copying can bridge the two.
    pub why: &'static str,
}

/// Measured llama.cpp-compatibility report for one text model.
#[derive(Debug, Clone, PartialEq)]
pub struct LlamaCompatReport {
    /// True only if a lossless llama-architecture export exists.
    /// Always `false` for the current `mmte-gpt` architecture.
    pub convertible: bool,
    /// Tensors/metadata that would copy byte-for-byte into a
    /// llama-shaped model (`"tok_emb -> token_embd.weight"`, ...).
    pub exact_copies: Vec<String>,
    /// Every architectural blocker found, in computation order.
    pub blockers: Vec<LlamaBlocker>,
    /// Caveats that do not block conversion (e.g. tokenizer
    /// pre-tokenizer differences, unverified-against-llama.cpp notes).
    pub notes: Vec<String>,
}

impl LlamaCompatReport {
    /// Human-readable multi-line summary (CLI / error messages).
    pub fn summary(&self) -> String {
        let mut out = String::new();
        if self.convertible {
            out.push_str("llama.cpp GGUF export: convertible\n");
        } else {
            out.push_str(
                "llama.cpp GGUF export: NOT convertible losslessly \
                 (mmte-gpt and llama compute different functions)\n",
            );
        }
        if !self.exact_copies.is_empty() {
            out.push_str("would copy exactly:\n");
            for copy in &self.exact_copies {
                out.push_str(&format!("  - {copy}\n"));
            }
        }
        if !self.blockers.is_empty() {
            out.push_str("blockers:\n");
            for blocker in &self.blockers {
                out.push_str(&format!(
                    "  - {}: ours {}; llama {}; {}\n",
                    blocker.component, blocker.ours, blocker.llama, blocker.why
                ));
            }
        }
        if !self.notes.is_empty() {
            out.push_str("notes:\n");
            for note in &self.notes {
                out.push_str(&format!("  - {note}\n"));
            }
        }
        out.push_str("see docs/en/09-llama-gguf.md for the mapping and roadmap");
        out
    }
}

fn param_max_abs(model: &TextModelFile, pred: impl Fn(&str) -> bool) -> f32 {
    model
        .params
        .iter()
        .filter(|p| pred(&p.name))
        .flat_map(|p| p.data.iter())
        .filter(|v| v.is_finite())
        .fold(0.0f32, |acc, v| acc.max(v.abs()))
}

/// Measure why `model` can or cannot be exported as a llama.cpp
/// `llama`-architecture GGUF. Never writes anything; see the module
/// docs and `docs/en/09-llama-gguf.md` for the full analysis.
pub fn llama_compat_report(model: &TextModelFile) -> LlamaCompatReport {
    let cfg = model.config;
    let d = cfg.d_model;
    let mut exact_copies = vec![
        "tok_emb -> token_embd.weight".to_string(),
        "head.weight -> output.weight (untied output is supported)".to_string(),
        format!(
            "config -> llama.context_length={}, llama.embedding_length={d}, \
             llama.block_count={}, llama.attention.head_count={}, \
             llama.attention.head_count_kv={} (MHA is the kv=heads case of GQA)",
            cfg.context, cfg.n_layer, cfg.n_head, cfg.n_head
        ),
        "Q8_0/Q4_0 tensor block formats are already ggml's".to_string(),
    ];
    for layer in 0..cfg.n_layer {
        for (ours, llama) in [
            ("attn.q", "attn_q"),
            ("attn.k", "attn_k"),
            ("attn.v", "attn_v"),
            ("attn.proj", "attn_output"),
        ] {
            exact_copies.push(format!(
                "block{layer}.{ours}.weight -> blk.{layer}.{llama}.weight"
            ));
        }
    }

    let ln_bias_max = param_max_abs(model, |name| {
        name.contains(".ln1.bias") || name.contains(".ln2.bias") || name == "ln_f.bias"
    });
    let proj_bias_max = param_max_abs(model, |name| {
        name.ends_with(".bias") && !name.contains(".ln") && name != "ln_f.bias"
    });
    let blockers = vec![
        LlamaBlocker {
            component: "positions",
            ours: format!(
                "learned pos_emb table [{}, {d}] added to token embeddings",
                cfg.context
            ),
            llama: "RoPE rotation of Q/K per head (llama.rope.freq_base, \
                    llama.rope.dimension_count); no position tensor exists",
            why: "dropping pos_emb changes every hidden state; no RoPE \
                  setting reproduces an arbitrary learned table",
        },
        LlamaBlocker {
            component: "normalization",
            ours: format!(
                "pre-LN LayerNorm (mean subtraction, weight + bias, eps 1e-5; \
                 max |norm bias| = {ln_bias_max:.6})"
            ),
            llama: "pre-LN RMSNorm (no mean subtraction, weight only, \
                    llama.attention.layer_norm_rms_epsilon)",
            why: "copying the weight into attn_norm/ffn_norm/output_norm \
                  keeps the shape but changes the function",
        },
        LlamaBlocker {
            component: "ffn",
            ours: format!(
                "two-matrix GELU MLP: mlp.fc [{d}, {}] -> GELU -> mlp.proj [{}, {d}]",
                4 * d,
                4 * d
            ),
            llama: "three-matrix SwiGLU: ffn_gate + ffn_up -> silu(gate)*up \
                    -> ffn_down (llama.feed_forward_length)",
            why: "no gate/up/down weights compute GELU(fc(x)) exactly; \
                  the third matrix has no source",
        },
        LlamaBlocker {
            component: "biases",
            ours: format!(
                "bias on every attention/MLP projection and the output head \
                 (max |bias| = {proj_bias_max:.6})"
            ),
            llama: "no bias tensors in the llama architecture",
            why: "dropping trained biases changes the function; even \
                  all-zero biases would leave the blockers above",
        },
        LlamaBlocker {
            component: "tokenizer",
            ours: format!(
                "byte-level BPE, {} merges over raw byte ids, own \
                 pre-tokenizer (leading whitespace + non-whitespace chunk, \
                 32-byte cap), <eos> id 256, no BOS",
                model.merges.len()
            ),
            llama: "tokenizer.ggml.model \"llama\" (SentencePiece unigram) or \
                    \"gpt2\" (BPE with a fixed pre-tokenizer regex from \
                    llama.cpp's built-in list), tokens + token_type (i32) \
                    + bos/eos ids",
            why: "merge ranks are not unigram scores, and no built-in \
                  pre-tokenizer matches our chunking, so the same text \
                  can tokenize to different ids than training used",
        },
    ];

    LlamaCompatReport {
        convertible: false,
        exact_copies,
        blockers,
        notes: Vec::new(),
    }
}

/// Guard for a future `export --llama`-style CLI flag: succeeds only
/// if a lossless llama-architecture export exists for `model`, which
/// it does not for the current `mmte-gpt` architecture. The error
/// carries the measured blockers instead of writing a file that
/// loads in llama.cpp but computes garbage.
pub fn check_llama_exportable(model: &TextModelFile) -> Result<()> {
    let report = llama_compat_report(model);
    if report.convertible {
        Ok(())
    } else {
        err(report.summary())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tensors() -> Vec<Param> {
        vec![
            Param::new(
                "layer0.weight",
                vec![2, 3],
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            )
            .unwrap(),
            Param::new("layer0.bias", vec![3], vec![0.5, -0.5, 1.5]).unwrap(),
        ]
    }

    #[test]
    fn gguf_round_trip_header_metadata_tensors() {
        let metadata = vec![
            meta_str("general.architecture", "mmte-mlp"),
            meta_u32("mmte-gpt.context_length", 128),
            ("mmte.final_loss".into(), MetaValue::F64(0.25)),
            ("flag".into(), MetaValue::Bool(true)),
            meta_strs("names", &["alpha".into(), "မြန်မာ".into()]),
            meta_f32s("stats", &[1.5, -2.5]),
        ];
        let bytes = write_gguf_bytes(&metadata, &sample_tensors()).unwrap();
        assert!(is_gguf(&bytes));
        assert_eq!(&bytes[0..4], b"GGUF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3);
        let file = parse_gguf_bytes(&bytes).unwrap();
        assert_eq!(file.version, 3);
        assert_eq!(architecture(&file), Some("mmte-mlp"));
        assert_eq!(file.metadata["mmte-gpt.context_length"].as_u32(), Some(128));
        assert_eq!(file.metadata["names"].as_str_array().unwrap()[1], "မြန်မာ");
        assert_eq!(file.tensors.len(), 2);
        assert_eq!(file.tensors[0].shape, vec![2, 3]);
        assert_eq!(file.tensors[0].data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(file.tensors[1].data, vec![0.5, -0.5, 1.5]);
        // Tensor data starts at a 32-byte aligned offset.
        assert_eq!(file.metadata["general.alignment"].as_u32(), Some(32));
    }

    #[test]
    fn gguf_rejects_corrupted_files() {
        let bytes = write_gguf_bytes(&[], &sample_tensors()).unwrap();
        assert!(parse_gguf_bytes(b"NOPE....").is_err());
        assert!(parse_gguf_bytes(&bytes[..10]).is_err());
        assert!(parse_gguf_bytes(&bytes[..bytes.len() - 4]).is_err());
        let mut bad_version = bytes.clone();
        bad_version[4] = 99;
        assert!(parse_gguf_bytes(&bad_version).is_err());
    }
}
