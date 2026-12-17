//! GGUF Q8_0/Q4_0 quantization: block codecs, f16 conversion, mixed
//! F32/quantized tensors, and model save/load with close predictions.

use std::path::PathBuf;

use mm_ai_train_engine::checkpoint::{ImageModelFile, ModelFile, TextModelFile};
use mm_ai_train_engine::cnn::{Cnn, CnnConfig};
use mm_ai_train_engine::gguf::{
    dequantize_q4_0, dequantize_q8_0, f16_to_f32, f32_to_f16, image_from_gguf, mlp_from_gguf,
    parse_gguf_bytes, quantization, quantize_q4_0, quantize_q8_0, read_gguf, save_image_gguf,
    save_image_gguf_quantized, save_mlp_gguf, save_mlp_gguf_quantized, save_text_gguf,
    save_text_gguf_quantized, text_from_gguf, write_gguf_bytes_quantized, MetaValue, Quantization,
};
use mm_ai_train_engine::gpt::{Gpt, GptConfig};
use mm_ai_train_engine::nn::{Activation, Param};
use mm_ai_train_engine::rng::Rng;

/// Deterministic pseudo-random values in [-scale, scale).
fn values(n: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 33) as f32) / (1u64 << 31) as f32; // [0, 2)
            (unit - 1.0) * scale
        })
        .collect()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mm-ai-train-gguf-quant-test-{}-{tag}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Walk a GGUF file's header (metadata values limited to the u32 /
/// string kinds our writer emits here) and return
/// (tensor name, ggml type id, data offset) per tensor plus the
/// absolute offset where tensor data starts.
fn tensor_infos(bytes: &[u8]) -> (Vec<(String, u32, usize)>, usize) {
    fn u32_at(bytes: &[u8], pos: usize) -> u32 {
        u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap())
    }
    fn u64_at(bytes: &[u8], pos: usize) -> u64 {
        u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap())
    }
    fn string_at(bytes: &[u8], pos: &mut usize) -> String {
        let len = u64_at(bytes, *pos) as usize;
        *pos += 8;
        let s = String::from_utf8_lossy(&bytes[*pos..*pos + len]).into_owned();
        *pos += len;
        s
    }
    assert_eq!(&bytes[0..4], b"GGUF");
    let tensor_count = u64_at(bytes, 8) as usize;
    let kv_count = u64_at(bytes, 16) as usize;
    let mut pos = 24;
    for _ in 0..kv_count {
        let _key = string_at(bytes, &mut pos);
        let value_type = u32_at(bytes, pos);
        pos += 4;
        match value_type {
            4 => pos += 4, // u32
            8 => {
                let _ = string_at(bytes, &mut pos);
            }
            other => panic!("test walker: unexpected metadata type {other}"),
        }
    }
    let mut infos = Vec::new();
    for _ in 0..tensor_count {
        let name = string_at(bytes, &mut pos);
        let n_dims = u32_at(bytes, pos) as usize;
        pos += 4 + n_dims * 8;
        let tensor_type = u32_at(bytes, pos);
        pos += 4;
        let offset = u64_at(bytes, pos) as usize;
        pos += 8;
        infos.push((name, tensor_type, offset));
    }
    let data_start = pos.div_ceil(32) * 32;
    (infos, data_start)
}

#[test]
fn f16_conversion_known_values() {
    // Exact / well-known encodings.
    assert_eq!(f32_to_f16(0.0), 0x0000);
    assert_eq!(f32_to_f16(-0.0), 0x8000);
    assert_eq!(f32_to_f16(1.0), 0x3c00);
    assert_eq!(f32_to_f16(-2.0), 0xc000);
    assert_eq!(f32_to_f16(0.5), 0x3800);
    assert_eq!(f32_to_f16(65504.0), 0x7bff); // largest finite f16
    assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
    assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfc00);
    assert_eq!(f32_to_f16(1.0e30), 0x7c00); // overflow
    let nan = f32_to_f16(f32::NAN);
    assert_eq!(nan & 0x7c00, 0x7c00);
    assert_ne!(nan & 0x3ff, 0);
    // Subnormals: 2^-24 is the smallest, 2^-25 ties to even (zero),
    // 3*2^-25 = 1.5 ulp ties to even (2 ulp).
    assert_eq!(f32_to_f16(5.960_464_5e-8), 0x0001);
    assert_eq!(f32_to_f16(2.980_232_3e-8), 0x0000);
    assert_eq!(f32_to_f16(8.940_697e-8), 0x0002);
    assert_eq!(f32_to_f16(1.0e-40), 0x0000); // f32 subnormal territory
                                             // Round-to-nearest-even at 1.0 (ulp = 2^-10).
    assert_eq!(f32_to_f16(1.0 + 0.000_488_281_25), 0x3c00); // half ulp -> even
    assert_eq!(f32_to_f16(1.0 + 3.0 * 0.000_488_281_25), 0x3c02);

    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xc000), -2.0);
    assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8);
    assert_eq!(f16_to_f32(0x7bff), 65504.0);
    assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
    assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
    assert!(f16_to_f32(0x7e00).is_nan());
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    // Every finite f16 round-trips exactly.
    for bits in 0..=u16::MAX {
        let v = f16_to_f32(bits);
        if v.is_finite() {
            assert_eq!(f32_to_f16(v), bits, "f16 {bits:#06x}");
        }
    }
}

#[test]
fn q8_0_block_round_trip_error_bound() {
    // Several blocks at very different scales, incl. an all-zero block
    // and a block with one large outlier.
    let mut data = values(32, 0.01, 11);
    data.extend(values(32, 3.0, 22));
    data.extend([0.0; 32]);
    let mut outlier = values(32, 0.001, 33);
    outlier[7] = 12.5;
    data.extend(outlier);
    data.extend(values(64, 1.0, 44));

    let bytes = quantize_q8_0(&data);
    assert_eq!(bytes.len(), 6 * 34);
    // All-zero block is all-zero bytes.
    assert!(bytes[2 * 34..3 * 34].iter().all(|b| *b == 0));
    // Quants never use -128 (scale is max_abs / 127).
    for block in bytes.chunks_exact(34) {
        assert!(block[2..].iter().all(|q| *q as i8 != -128));
    }

    let restored = dequantize_q8_0(&bytes, data.len()).unwrap();
    assert_eq!(restored.len(), data.len());
    for (block_idx, (orig, back)) in data
        .chunks_exact(32)
        .zip(restored.chunks_exact(32))
        .enumerate()
    {
        let scale_bits = u16::from_le_bytes([bytes[block_idx * 34], bytes[block_idx * 34 + 1]]);
        let d = f16_to_f32(scale_bits);
        let max_abs = orig.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        for (o, b) in orig.iter().zip(back) {
            let err = (o - b).abs();
            // Within half a quant step of the stored scale...
            assert!(
                err <= d / 2.0 + 1e-9,
                "block {block_idx}: err {err} > d/2 {}",
                d / 2.0
            );
            // ...i.e. roughly max_abs / 254 (f16 scale rounding aside).
            assert!(
                err <= max_abs / 250.0 + 1e-9,
                "block {block_idx}: err {err}"
            );
        }
    }

    // Trailing partial block: padded on write, trimmed on read.
    let partial = values(40, 1.0, 55);
    let bytes = quantize_q8_0(&partial);
    assert_eq!(bytes.len(), 2 * 34);
    let restored = dequantize_q8_0(&bytes, 40).unwrap();
    assert_eq!(restored.len(), 40);
    for (o, b) in partial.iter().zip(&restored) {
        assert!((o - b).abs() < 0.01);
    }
    assert!(quantize_q8_0(&[]).is_empty());
    assert!(dequantize_q8_0(&[], 0).unwrap().is_empty());
}

#[test]
fn q8_0_corrupt_data_errors() {
    // Wrong byte length for the claimed count.
    assert!(dequantize_q8_0(&[0u8; 33], 32).is_err());
    assert!(dequantize_q8_0(&[0u8; 68], 32).is_err());
    assert!(dequantize_q8_0(&[], 32).is_err());
    // NaN / infinite / negative block scale is corruption, not weights.
    for scale in [0x7e00u16, 0x7c00, 0xbc00] {
        let mut block = vec![0u8; 34];
        block[0..2].copy_from_slice(&scale.to_le_bytes());
        assert!(dequantize_q8_0(&block, 32).is_err(), "scale {scale:#x}");
    }

    // A quantized file truncated inside tensor data errors cleanly.
    let tensors = vec![Param::new("w", vec![64], values(64, 1.0, 66)).unwrap()];
    let bytes = write_gguf_bytes_quantized(&[], &tensors, Quantization::Q8_0).unwrap();
    assert!(parse_gguf_bytes(&bytes[..bytes.len() - 10]).is_err());

    // Corrupting a stored block scale to NaN errors on parse.
    let (infos, data_start) = tensor_infos(&bytes);
    assert_eq!(infos[0].1, 8);
    let mut corrupt = bytes.clone();
    let scale_pos = data_start + infos[0].2;
    corrupt[scale_pos..scale_pos + 2].copy_from_slice(&0x7e00u16.to_le_bytes());
    assert!(parse_gguf_bytes(&corrupt).is_err());

    // A Q8_0 tensor whose element count is not a multiple of 32
    // (type field patched from F32 to Q8_0) is rejected.
    let odd = vec![Param::new("w", vec![48], values(48, 1.0, 77)).unwrap()];
    let mut bytes = write_gguf_bytes_quantized(&[], &odd, Quantization::F32).unwrap();
    let (infos, _) = tensor_infos(&bytes);
    assert_eq!(infos[0].1, 0);
    // Tensor info layout: name string, n_dims, dims, type, offset.
    // The type field sits 12 bytes before the end of the info, which
    // is where data padding begins; find it via the known name.
    let name_pos = bytes
        .windows(1)
        .position(|w| w == b"w")
        .expect("tensor name present");
    let type_pos = name_pos + 1 + 4 + 8; // name, n_dims, one dim
    bytes[type_pos..type_pos + 4].copy_from_slice(&8u32.to_le_bytes());
    assert!(parse_gguf_bytes(&bytes).is_err());
}

#[test]
fn mixed_tensor_sizes_bias_stays_f32() {
    let weight = values(64, 1.0, 101);
    let bias = values(3, 1.0, 102);
    let odd = values(48, 1.0, 103); // not a multiple of 32
    let exact_block = values(32, 1.0, 104);
    let tensors = vec![
        Param::new("layer0.weight", vec![8, 8], weight.clone()).unwrap(),
        Param::new("layer0.bias", vec![3], bias.clone()).unwrap(),
        Param::new("odd.weight", vec![48], odd.clone()).unwrap(),
        Param::new("one.block", vec![32], exact_block.clone()).unwrap(),
    ];
    let bytes = write_gguf_bytes_quantized(&[], &tensors, Quantization::Q8_0).unwrap();

    // On-disk ggml type ids: Q8_0 (8) only for whole-block tensors.
    let (infos, _) = tensor_infos(&bytes);
    let types: Vec<u32> = infos.iter().map(|(_, t, _)| *t).collect();
    assert_eq!(types, vec![8, 0, 0, 8]);

    let file = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(quantization(&file), Some("q8_0"));
    assert_eq!(
        file.metadata.get("mmte.quantization"),
        Some(&MetaValue::Str("q8_0".into()))
    );
    // F32 tensors come back bit-exact; Q8_0 tensors approximately.
    assert_eq!(file.tensors[1].data, bias);
    assert_eq!(file.tensors[2].data, odd);
    for (orig, back) in weight.iter().zip(&file.tensors[0].data) {
        assert!((orig - back).abs() < 0.01);
    }
    for (orig, back) in exact_block.iter().zip(&file.tensors[3].data) {
        assert!((orig - back).abs() < 0.01);
    }
    assert_eq!(file.tensors[0].shape, vec![8, 8]);

    // Plain F32 write: no quantization metadata, all type 0, exact.
    let bytes = write_gguf_bytes_quantized(&[], &tensors, Quantization::F32).unwrap();
    let (infos, _) = tensor_infos(&bytes);
    assert!(infos.iter().all(|(_, t, _)| *t == 0));
    let file = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(quantization(&file), None);
    assert_eq!(file.tensors[0].data, weight);

    // Q8_0 requested but nothing eligible: no metadata claim.
    let small = vec![Param::new("b", vec![3], bias).unwrap()];
    let bytes = write_gguf_bytes_quantized(&[], &small, Quantization::Q8_0).unwrap();
    let file = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(quantization(&file), None);
}

fn sample_mlp(sizes: &[usize]) -> ModelFile {
    let mut params = Vec::new();
    for layer in 0..sizes.len() - 1 {
        let (fan_in, fan_out) = (sizes[layer], sizes[layer + 1]);
        params.push(
            Param::new(
                format!("layer{layer}.weight"),
                vec![fan_in, fan_out],
                values(fan_in * fan_out, 0.6, 1000 + layer as u64),
            )
            .unwrap(),
        );
        params.push(
            Param::new(
                format!("layer{layer}.bias"),
                vec![fan_out],
                values(fan_out, 0.1, 2000 + layer as u64),
            )
            .unwrap(),
        );
    }
    ModelFile {
        sizes: sizes.to_vec(),
        activation: Activation::Tanh,
        classification: true,
        feature_names: (0..sizes[0]).map(|i| format!("x{i}")).collect(),
        label_name: "label".into(),
        class_names: (0..*sizes.last().unwrap())
            .map(|i| format!("class{i}"))
            .collect(),
        output_names: Vec::new(),
        mean: vec![0.0; sizes[0]],
        std: vec![1.0; sizes[0]],
        target_mean: Vec::new(),
        target_std: Vec::new(),
        final_loss: 0.01,
        final_accuracy: Some(0.99),
        params,
    }
}

#[test]
fn mlp_q8_0_save_load_predictions_close_and_smaller() {
    let dir = temp_dir("mlp");
    let model = sample_mlp(&[16, 64, 64, 4]);
    let f32_path = dir.join("model-f32.gguf");
    let q8_path = dir.join("model-q8.gguf");
    save_mlp_gguf(&f32_path, &model).unwrap();
    save_mlp_gguf_quantized(&q8_path, &model, Quantization::Q8_0).unwrap();

    let f32_len = std::fs::metadata(&f32_path).unwrap().len();
    let q8_len = std::fs::metadata(&q8_path).unwrap().len();
    // Weights dominate: Q8_0 tensor data is 34/128 of F32.
    assert!(
        (q8_len as f64) < 0.45 * f32_len as f64,
        "q8 {q8_len} vs f32 {f32_len}"
    );

    let f32_model = mlp_from_gguf(&read_gguf(&f32_path).unwrap()).unwrap();
    let q8_file = read_gguf(&q8_path).unwrap();
    assert_eq!(quantization(&q8_file), Some("q8_0"));
    let q8_model = mlp_from_gguf(&q8_file).unwrap();

    // F32 round-trip is exact; Q8_0 weights are close.
    for (orig, back) in model.params.iter().zip(&f32_model.params) {
        assert_eq!(orig.data, back.data);
    }
    let mut max_weight_err = 0.0f32;
    for (orig, back) in model.params.iter().zip(&q8_model.params) {
        for (o, b) in orig.data.iter().zip(&back.data) {
            max_weight_err = max_weight_err.max((o - b).abs());
        }
    }
    assert!(max_weight_err < 0.01, "max weight err {max_weight_err}");

    // Predictions on a batch of inputs stay close, argmax included.
    let inputs = values(16 * 8, 1.0, 4242);
    let expected = model.to_mlp().unwrap().predict(&inputs, 8).unwrap();
    let actual = q8_model.to_mlp().unwrap().predict(&inputs, 8).unwrap();
    let mut max_pred_err = 0.0f32;
    for (e, a) in expected.iter().zip(&actual) {
        max_pred_err = max_pred_err.max((e - a).abs());
    }
    assert!(max_pred_err < 0.05, "max prediction err {max_pred_err}");
    for row in 0..8 {
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0
        };
        assert_eq!(
            argmax(&expected[row * 4..row * 4 + 4]),
            argmax(&actual[row * 4..row * 4 + 4]),
            "row {row} argmax changed"
        );
    }
}

#[test]
fn text_q8_0_save_load_round_trip() {
    let dir = temp_dir("text");
    let config = GptConfig {
        vocab_size: 257,
        context: 16,
        d_model: 32,
        n_layer: 2,
        n_head: 4,
    };
    let gpt = Gpt::new(config, &mut Rng::new(7)).unwrap();
    let model = TextModelFile {
        config,
        merges: Vec::new(),
        final_loss: 1.5,
        train_tokens: 1234,
        params: gpt.params().to_vec(),
    };
    let f32_path = dir.join("text-f32.gguf");
    let q8_path = dir.join("text-q8.gguf");
    save_text_gguf(&f32_path, &model).unwrap();
    save_text_gguf_quantized(&q8_path, &model, Quantization::Q8_0).unwrap();
    let f32_len = std::fs::metadata(&f32_path).unwrap().len();
    let q8_len = std::fs::metadata(&q8_path).unwrap().len();
    assert!(
        (q8_len as f64) < 0.5 * f32_len as f64,
        "q8 {q8_len} vs f32 {f32_len}"
    );

    let q8_file = read_gguf(&q8_path).unwrap();
    assert_eq!(quantization(&q8_file), Some("q8_0"));
    let restored = text_from_gguf(&q8_file).unwrap();
    assert_eq!(restored.params.len(), model.params.len());
    let mut max_err = 0.0f32;
    for (orig, back) in model.params.iter().zip(&restored.params) {
        assert_eq!(orig.name, back.name);
        assert_eq!(orig.shape, back.shape);
        for (o, b) in orig.data.iter().zip(&back.data) {
            max_err = max_err.max((o - b).abs());
        }
    }
    assert!(max_err < 0.02, "max weight err {max_err}");
    // The dequantized model still runs generation.
    let restored_gpt = restored.to_gpt().unwrap();
    let out = restored_gpt
        .generate(&[72, 101, 108, 108, 111], 5, 0.0, 0, &mut Rng::new(1))
        .unwrap();
    assert!(!out.is_empty());
}

#[test]
fn q4_0_name_and_from_name() {
    assert_eq!(Quantization::Q4_0.name(), "q4_0");
    assert_eq!(Quantization::from_name("q4_0"), Some(Quantization::Q4_0));
    assert_eq!(Quantization::from_name("Q4"), Some(Quantization::Q4_0));
    assert_eq!(Quantization::from_name("q4_1"), None);
}

#[test]
fn q4_0_block_packing_known_values() {
    // max_abs = 7, so the stored scale is exactly d = 1 and integer
    // values in -7..=7 round-trip exactly as nibble = value + 8.
    let mut data = [0.0f32; 32];
    data[0] = 7.0; // nibble 15, low half of byte 0
    data[16] = -7.0; // nibble 1, high half of byte 0
    data[1] = 0.0; // nibble 8
    data[17] = 3.0; // nibble 11
    data[2] = -1.0; // nibble 7
    data[18] = 1.0; // nibble 9
    let bytes = quantize_q4_0(&data);
    assert_eq!(bytes.len(), 18);
    assert_eq!(
        u16::from_le_bytes([bytes[0], bytes[1]]),
        f32_to_f16(1.0),
        "f16 scale d"
    );
    // ggml packing: byte j = nibble[j] | nibble[j + 16] << 4.
    assert_eq!(bytes[2], 0x1f);
    assert_eq!(bytes[3], 0xb8);
    assert_eq!(bytes[4], 0x97);
    assert!(bytes[5..].iter().all(|b| *b == 0x88));
    assert_eq!(dequantize_q4_0(&bytes, 32).unwrap(), data.to_vec());

    // A ggml-written block may carry a negative scale (ggml signs d
    // by the largest-magnitude element): d = -0.5, nibbles 0 and 15
    // dequantize as -0.5 * (0 - 8) = 4 and -0.5 * (15 - 8) = -3.5.
    let mut block = vec![0x88u8; 18];
    block[0..2].copy_from_slice(&f32_to_f16(-0.5).to_le_bytes());
    block[2] = 0xf0;
    let restored = dequantize_q4_0(&block, 32).unwrap();
    assert_eq!(restored[0], 4.0);
    assert_eq!(restored[16], -3.5);
    assert!(restored[1..16].iter().all(|v| *v == 0.0));
    assert!(restored[17..].iter().all(|v| *v == 0.0));
}

#[test]
fn q4_0_block_round_trip_error_bound() {
    // Several blocks at very different scales, incl. an all-zero
    // block and a block with one large outlier.
    let mut data = values(32, 0.01, 11);
    data.extend(values(32, 3.0, 22));
    data.extend([0.0; 32]);
    let mut outlier = values(32, 0.001, 33);
    outlier[7] = 12.5;
    data.extend(outlier);
    data.extend(values(64, 1.0, 44));

    let bytes = quantize_q4_0(&data);
    assert_eq!(bytes.len(), 6 * 18);
    // All-zero block is all-zero bytes.
    assert!(bytes[2 * 18..3 * 18].iter().all(|b| *b == 0));

    let restored = dequantize_q4_0(&bytes, data.len()).unwrap();
    assert_eq!(restored.len(), data.len());
    for (block_idx, (orig, back)) in data
        .chunks_exact(32)
        .zip(restored.chunks_exact(32))
        .enumerate()
    {
        let scale_bits = u16::from_le_bytes([bytes[block_idx * 18], bytes[block_idx * 18 + 1]]);
        let d = f16_to_f32(scale_bits);
        assert!(d >= 0.0, "block {block_idx}: written scale is positive");
        let max_abs = orig.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        for (o, b) in orig.iter().zip(back) {
            let err = (o - b).abs();
            // Within half a quant step of the stored scale...
            assert!(
                err <= d / 2.0 + 1e-9,
                "block {block_idx}: err {err} > d/2 {}",
                d / 2.0
            );
            // ...i.e. roughly max_abs / 14 (f16 scale rounding aside).
            assert!(err <= max_abs / 13.9 + 1e-9, "block {block_idx}: err {err}");
        }
    }

    // Trailing partial block: padded on write, trimmed on read.
    let partial = values(40, 1.0, 55);
    let bytes = quantize_q4_0(&partial);
    assert_eq!(bytes.len(), 2 * 18);
    let restored = dequantize_q4_0(&bytes, 40).unwrap();
    assert_eq!(restored.len(), 40);
    for (o, b) in partial.iter().zip(&restored) {
        assert!((o - b).abs() < 0.1);
    }
    assert!(quantize_q4_0(&[]).is_empty());
    assert!(dequantize_q4_0(&[], 0).unwrap().is_empty());
}

#[test]
fn q4_0_corrupt_data_errors() {
    // Wrong byte length for the claimed count.
    assert!(dequantize_q4_0(&[0u8; 17], 32).is_err());
    assert!(dequantize_q4_0(&[0u8; 36], 32).is_err());
    assert!(dequantize_q4_0(&[], 32).is_err());
    // NaN / infinite block scale is corruption, not weights. (A
    // negative finite scale is legitimate ggml; see packing test.)
    for scale in [0x7e00u16, 0x7c00, 0xfc00] {
        let mut block = vec![0x88u8; 18];
        block[0..2].copy_from_slice(&scale.to_le_bytes());
        assert!(dequantize_q4_0(&block, 32).is_err(), "scale {scale:#x}");
    }

    // A quantized file truncated inside tensor data errors cleanly.
    let tensors = vec![Param::new("w", vec![64], values(64, 1.0, 66)).unwrap()];
    let bytes = write_gguf_bytes_quantized(&[], &tensors, Quantization::Q4_0).unwrap();
    assert!(parse_gguf_bytes(&bytes[..bytes.len() - 10]).is_err());

    // Corrupting a stored block scale to NaN errors on parse.
    let (infos, data_start) = tensor_infos(&bytes);
    assert_eq!(infos[0].1, 2);
    let mut corrupt = bytes.clone();
    let scale_pos = data_start + infos[0].2;
    corrupt[scale_pos..scale_pos + 2].copy_from_slice(&0x7e00u16.to_le_bytes());
    assert!(parse_gguf_bytes(&corrupt).is_err());

    // A Q4_0 tensor whose element count is not a multiple of 32
    // (type field patched from F32 to Q4_0) is rejected, as is an
    // unsupported tensor type.
    let odd = vec![Param::new("w", vec![48], values(48, 1.0, 77)).unwrap()];
    let bytes = write_gguf_bytes_quantized(&[], &odd, Quantization::F32).unwrap();
    let (infos, _) = tensor_infos(&bytes);
    assert_eq!(infos[0].1, 0);
    let name_pos = bytes
        .windows(1)
        .position(|w| w == b"w")
        .expect("tensor name present");
    let type_pos = name_pos + 1 + 4 + 8; // name, n_dims, one dim
    for patched in [2u32, 1] {
        let mut bytes = bytes.clone();
        bytes[type_pos..type_pos + 4].copy_from_slice(&patched.to_le_bytes());
        assert!(
            parse_gguf_bytes(&bytes).is_err(),
            "patched type {patched} must be rejected"
        );
    }
}

#[test]
fn mixed_tensor_sizes_q4_0_bias_stays_f32() {
    let weight = values(64, 1.0, 101);
    let bias = values(3, 1.0, 102);
    let odd = values(48, 1.0, 103); // not a multiple of 32
    let exact_block = values(32, 1.0, 104);
    let tensors = vec![
        Param::new("layer0.weight", vec![8, 8], weight.clone()).unwrap(),
        Param::new("layer0.bias", vec![3], bias.clone()).unwrap(),
        Param::new("odd.weight", vec![48], odd.clone()).unwrap(),
        Param::new("one.block", vec![32], exact_block.clone()).unwrap(),
    ];
    // A caller-supplied mmte.quantization is replaced by the truth.
    let metadata = vec![(
        "mmte.quantization".to_string(),
        MetaValue::Str("q8_0".into()),
    )];
    let bytes = write_gguf_bytes_quantized(&metadata, &tensors, Quantization::Q4_0).unwrap();

    // On-disk ggml type ids: Q4_0 (2) only for whole-block tensors.
    let (infos, _) = tensor_infos(&bytes);
    let types: Vec<u32> = infos.iter().map(|(_, t, _)| *t).collect();
    assert_eq!(types, vec![2, 0, 0, 2]);

    let file = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(quantization(&file), Some("q4_0"));
    assert_eq!(
        file.metadata.get("mmte.quantization"),
        Some(&MetaValue::Str("q4_0".into()))
    );
    // F32 tensors come back bit-exact; Q4_0 tensors approximately
    // (block max_abs <= 1, so error <= ~1/14).
    assert_eq!(file.tensors[1].data, bias);
    assert_eq!(file.tensors[2].data, odd);
    for (orig, back) in weight.iter().zip(&file.tensors[0].data) {
        assert!((orig - back).abs() < 0.1);
    }
    for (orig, back) in exact_block.iter().zip(&file.tensors[3].data) {
        assert!((orig - back).abs() < 0.1);
    }
    assert_eq!(file.tensors[0].shape, vec![8, 8]);

    // Q4_0 requested but nothing eligible: no metadata claim, F32 data.
    let small = vec![Param::new("b", vec![3], bias.clone()).unwrap()];
    let bytes = write_gguf_bytes_quantized(&[], &small, Quantization::Q4_0).unwrap();
    let (infos, _) = tensor_infos(&bytes);
    assert!(infos.iter().all(|(_, t, _)| *t == 0));
    let file = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(quantization(&file), None);
    assert_eq!(file.tensors[0].data, bias);
}

#[test]
fn mlp_q4_0_save_load_predictions_close_and_smaller_than_q8_0() {
    let dir = temp_dir("mlp-q4");
    let model = sample_mlp(&[16, 64, 64, 4]);
    let f32_path = dir.join("model-f32.gguf");
    let q8_path = dir.join("model-q8.gguf");
    let q4_path = dir.join("model-q4.gguf");
    save_mlp_gguf(&f32_path, &model).unwrap();
    save_mlp_gguf_quantized(&q8_path, &model, Quantization::Q8_0).unwrap();
    save_mlp_gguf_quantized(&q4_path, &model, Quantization::Q4_0).unwrap();

    let f32_len = std::fs::metadata(&f32_path).unwrap().len();
    let q8_len = std::fs::metadata(&q8_path).unwrap().len();
    let q4_len = std::fs::metadata(&q4_path).unwrap().len();
    // Weights dominate: Q4_0 tensor data is 18/128 of F32 and
    // 18/34 of Q8_0 (metadata/alignment dilute both ratios).
    assert!(q4_len < q8_len && q8_len < f32_len);
    assert!(
        (q4_len as f64) < 0.30 * f32_len as f64,
        "q4 {q4_len} vs f32 {f32_len}"
    );
    assert!(
        (q4_len as f64) < 0.75 * q8_len as f64,
        "q4 {q4_len} vs q8 {q8_len}"
    );

    let q4_file = read_gguf(&q4_path).unwrap();
    assert_eq!(quantization(&q4_file), Some("q4_0"));
    let q4_model = mlp_from_gguf(&q4_file).unwrap();

    // Weights are close: block max_abs <= 0.6, so error <= ~0.6/14.
    let mut max_weight_err = 0.0f32;
    for (orig, back) in model.params.iter().zip(&q4_model.params) {
        assert_eq!(orig.shape, back.shape);
        for (o, b) in orig.data.iter().zip(&back.data) {
            max_weight_err = max_weight_err.max((o - b).abs());
        }
    }
    assert!(max_weight_err < 0.05, "max weight err {max_weight_err}");

    // Predictions on a batch of inputs stay close to the F32 model.
    let inputs = values(16 * 8, 1.0, 4242);
    let expected = model.to_mlp().unwrap().predict(&inputs, 8).unwrap();
    let actual = q4_model.to_mlp().unwrap().predict(&inputs, 8).unwrap();
    let mut max_pred_err = 0.0f32;
    for (e, a) in expected.iter().zip(&actual) {
        max_pred_err = max_pred_err.max((e - a).abs());
    }
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0
    };
    let argmax_agree = (0..8)
        .filter(|row| {
            argmax(&expected[row * 4..row * 4 + 4]) == argmax(&actual[row * 4..row * 4 + 4])
        })
        .count();
    assert!(max_pred_err < 0.4, "max prediction err {max_pred_err}");
    assert!(argmax_agree >= 6, "argmax agree {argmax_agree}/8");
}

#[test]
fn text_q4_0_save_load_round_trip_smaller_than_q8_0() {
    let dir = temp_dir("text-q4");
    let config = GptConfig {
        vocab_size: 257,
        context: 16,
        d_model: 32,
        n_layer: 2,
        n_head: 4,
    };
    let gpt = Gpt::new(config, &mut Rng::new(7)).unwrap();
    let model = TextModelFile {
        config,
        merges: Vec::new(),
        final_loss: 1.5,
        train_tokens: 1234,
        params: gpt.params().to_vec(),
    };
    let f32_path = dir.join("text-f32.gguf");
    let q8_path = dir.join("text-q8.gguf");
    let q4_path = dir.join("text-q4.gguf");
    save_text_gguf(&f32_path, &model).unwrap();
    save_text_gguf_quantized(&q8_path, &model, Quantization::Q8_0).unwrap();
    save_text_gguf_quantized(&q4_path, &model, Quantization::Q4_0).unwrap();
    let f32_len = std::fs::metadata(&f32_path).unwrap().len();
    let q8_len = std::fs::metadata(&q8_path).unwrap().len();
    let q4_len = std::fs::metadata(&q4_path).unwrap().len();
    assert!(q4_len < q8_len && q8_len < f32_len);
    assert!(
        (q4_len as f64) < 0.35 * f32_len as f64,
        "q4 {q4_len} vs f32 {f32_len}"
    );

    let q4_file = read_gguf(&q4_path).unwrap();
    assert_eq!(quantization(&q4_file), Some("q4_0"));
    let restored = text_from_gguf(&q4_file).unwrap();
    assert_eq!(restored.params.len(), model.params.len());
    let mut max_err = 0.0f32;
    for (orig, back) in model.params.iter().zip(&restored.params) {
        assert_eq!(orig.name, back.name);
        assert_eq!(orig.shape, back.shape);
        for (o, b) in orig.data.iter().zip(&back.data) {
            max_err = max_err.max((o - b).abs());
        }
    }
    assert!(max_err < 0.02, "max weight err {max_err}");
    // The dequantized model still runs generation.
    let restored_gpt = restored.to_gpt().unwrap();
    let out = restored_gpt
        .generate(&[72, 101, 108, 108, 111], 5, 0.0, 0, &mut Rng::new(1))
        .unwrap();
    assert!(!out.is_empty());
}

#[test]
fn image_q4_0_save_load_round_trip() {
    let dir = temp_dir("image-q4");
    let config = CnnConfig {
        input_size: 16,
        channels1: 4,
        channels2: 8,
        num_classes: 3,
    };
    let cnn = Cnn::new(config, &mut Rng::new(9)).unwrap();
    let model = ImageModelFile {
        config,
        class_names: vec!["a".into(), "b".into(), "c".into()],
        final_loss: 0.5,
        final_accuracy: Some(0.9),
        train_images: 100,
        params: cnn.params().to_vec(),
    };
    let f32_path = dir.join("image-f32.gguf");
    let q4_path = dir.join("image-q4.gguf");
    save_image_gguf(&f32_path, &model).unwrap();
    save_image_gguf_quantized(&q4_path, &model, Quantization::Q4_0).unwrap();
    let f32_len = std::fs::metadata(&f32_path).unwrap().len();
    let q4_len = std::fs::metadata(&q4_path).unwrap().len();
    assert!(q4_len < f32_len, "q4 {q4_len} vs f32 {f32_len}");

    let q4_file = read_gguf(&q4_path).unwrap();
    assert_eq!(quantization(&q4_file), Some("q4_0"));
    let restored = image_from_gguf(&q4_file).unwrap();
    assert_eq!(restored.params.len(), model.params.len());
    let mut max_err = 0.0f32;
    for (orig, back) in model.params.iter().zip(&restored.params) {
        assert_eq!(orig.name, back.name);
        assert_eq!(orig.shape, back.shape);
        // Tensors that are not a multiple of 32 (conv1.weight, biases)
        // stay F32 and come back bit-exact.
        if orig.data.len() % 32 != 0 {
            assert_eq!(orig.data, back.data, "{} must stay F32", orig.name);
        }
        for (o, b) in orig.data.iter().zip(&back.data) {
            max_err = max_err.max((o - b).abs());
        }
    }
    assert!(max_err < 0.1, "max weight err {max_err}");
    restored.to_cnn().unwrap();
}
