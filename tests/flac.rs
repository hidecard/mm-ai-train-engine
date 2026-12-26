//! FLAC decoder tests.
//!
//! Fixtures come from two independent sources:
//! 1. A minimal FLAC *encoder* written here in the test (verbatim /
//!    constant / fixed / LPC subframes, Rice + escape residuals,
//!    wasted bits, channel decorrelation), so round-trips assert
//!    exact sample values for every supported subframe type.
//! 2. Real streams produced by ffmpeg 9.1's FLAC encoder (embedded
//!    byte arrays at the bottom of this file), so a shared
//!    encoder/decoder misunderstanding cannot pass unnoticed.

use mm_ai_train_engine::audio::{decode_audio, decode_audio_file};
use mm_ai_train_engine::flac::{decode_flac, MAX_FLAC_FRAMES};

// ------------------------------------------------------------ bit writer

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    bit_len: usize,
}

impl BitWriter {
    fn write_bits(&mut self, value: u64, n: u32) {
        for i in (0..n).rev() {
            if self.bit_len % 8 == 0 {
                self.bytes.push(0);
            }
            let bit = ((value >> i) & 1) as u8;
            let at = self.bit_len / 8;
            self.bytes[at] |= bit << (7 - (self.bit_len % 8));
            self.bit_len += 1;
        }
    }

    fn write_signed(&mut self, value: i64, n: u32) {
        let mask = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
        self.write_bits(value as u64 & mask, n);
    }

    /// Unary code: `zeros` zero bits, then a one bit.
    fn write_unary(&mut self, zeros: u64) {
        for _ in 0..zeros {
            self.write_bits(0, 1);
        }
        self.write_bits(1, 1);
    }

    fn align(&mut self) {
        while self.bit_len % 8 != 0 {
            self.write_bits(0, 1);
        }
    }

    fn append_bytes(&mut self, bytes: &[u8]) {
        self.align();
        self.bytes.extend_from_slice(bytes);
        self.bit_len = self.bytes.len() * 8;
    }
}

fn crc8(bytes: &[u8]) -> u8 {
    let mut crc: u8 = 0;
    for &byte in bytes {
        crc ^= byte;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn crc16(bytes: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &byte in bytes {
        crc ^= (byte as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

// ------------------------------------------------------------ test encoder

#[derive(Clone, Copy)]
enum Param {
    /// Pick a Rice parameter from the partition's residual magnitudes.
    Auto,
    Rice(u32),
    /// Escape code with this many raw bits per residual (0 = zeros).
    Escape(u32),
}

#[derive(Clone)]
struct ResidualSpec {
    /// 0 = 4-bit Rice parameters, 1 = 5-bit.
    method: u32,
    partition_order: u32,
    /// One entry per partition, or a single entry repeated.
    params: Vec<Param>,
}

impl ResidualSpec {
    fn auto() -> Self {
        Self {
            method: 0,
            partition_order: 0,
            params: vec![Param::Auto],
        }
    }
    fn rice(param: u32) -> Self {
        Self {
            method: 0,
            partition_order: 0,
            params: vec![Param::Rice(param)],
        }
    }
    fn escape(raw_bps: u32) -> Self {
        Self {
            method: 0,
            partition_order: 0,
            params: vec![Param::Escape(raw_bps)],
        }
    }
}

enum Kind {
    Constant(i64),
    Verbatim(Vec<i64>),
    Fixed {
        order: usize,
        samples: Vec<i64>,
        residual: ResidualSpec,
    },
    Lpc {
        coefficients: Vec<i64>,
        shift: i64,
        precision: u32,
        samples: Vec<i64>,
        residual: ResidualSpec,
    },
    /// Literal subframe bits `(value, bit_count)`, padding bit and
    /// type included — for crafting malformed subframes.
    Raw(Vec<(u64, u32)>),
}

struct SubSpec {
    wasted: u32,
    kind: Kind,
}

impl SubSpec {
    fn new(kind: Kind) -> Self {
        Self { wasted: 0, kind }
    }
    fn wasted(wasted: u32, kind: Kind) -> Self {
        Self { wasted, kind }
    }
}

fn fixed_predict(order: usize, samples: &[i64], n: usize) -> i128 {
    let x = |back: usize| samples[n - back] as i128;
    match order {
        0 => 0,
        1 => x(1),
        2 => 2 * x(1) - x(2),
        3 => 3 * x(1) - 3 * x(2) + x(3),
        _ => 4 * x(1) - 6 * x(2) + 4 * x(3) - x(4),
    }
}

fn encode_residual(w: &mut BitWriter, residuals: &[i128], order: usize, spec: &ResidualSpec) {
    let blocksize = residuals.len() + order;
    let partitions = 1usize << spec.partition_order;
    assert_eq!(blocksize % partitions, 0, "test fixture partition math");
    let partition_size = blocksize / partitions;
    w.write_bits(spec.method as u64, 2);
    w.write_bits(spec.partition_order as u64, 4);
    let param_bits = if spec.method == 0 { 4 } else { 5 };
    let escape = (1u64 << param_bits) - 1;
    let mut at = 0usize;
    for partition in 0..partitions {
        let count = if partition == 0 {
            partition_size - order
        } else {
            partition_size
        };
        let chunk = &residuals[at..at + count];
        at += count;
        let param = if spec.params.len() == 1 {
            spec.params[0]
        } else {
            spec.params[partition]
        };
        match param {
            Param::Escape(raw_bps) => {
                w.write_bits(escape, param_bits);
                w.write_bits(raw_bps as u64, 5);
                for &r in chunk {
                    if raw_bps == 0 {
                        assert_eq!(r, 0, "escape-zero fixture needs zero residuals");
                    } else {
                        w.write_signed(r as i64, raw_bps);
                    }
                }
            }
            Param::Rice(_) | Param::Auto => {
                let p = match param {
                    Param::Rice(p) => p,
                    _ => {
                        let max_u = chunk
                            .iter()
                            .map(|&r| if r >= 0 { 2 * r } else { -2 * r - 1 })
                            .max()
                            .unwrap_or(0);
                        let bits = if max_u == 0 {
                            0
                        } else {
                            128 - max_u.leading_zeros()
                        };
                        bits.saturating_sub(2).min((1u32 << param_bits) - 2)
                    }
                };
                assert!((p as u64) < escape);
                w.write_bits(p as u64, param_bits);
                for &r in chunk {
                    let u: u128 = if r >= 0 {
                        (2 * r) as u128
                    } else {
                        (-2 * r - 1) as u128
                    };
                    let quotient = u >> p;
                    assert!(quotient < 100_000, "fixture Rice quotient too large");
                    w.write_unary(quotient as u64);
                    if p > 0 {
                        w.write_bits((u & ((1u128 << p) - 1)) as u64, p);
                    }
                }
            }
        }
    }
}

fn encode_subframe(w: &mut BitWriter, spec: &SubSpec, bps: u32) {
    if let Kind::Raw(bits) = &spec.kind {
        for &(value, n) in bits {
            w.write_bits(value, n);
        }
        return;
    }
    let effective = bps - spec.wasted;
    let shift_down = |samples: &[i64]| -> Vec<i64> {
        samples
            .iter()
            .map(|&s| {
                assert_eq!(s & ((1i64 << spec.wasted) - 1), 0, "wasted fixture");
                s >> spec.wasted
            })
            .collect()
    };
    let type_code: u64 = match &spec.kind {
        Kind::Constant(_) => 0,
        Kind::Verbatim(_) => 1,
        Kind::Fixed { order, .. } => 8 + *order as u64,
        Kind::Lpc { coefficients, .. } => 31 + coefficients.len() as u64,
        Kind::Raw(_) => unreachable!(),
    };
    w.write_bits(0, 1); // padding
    w.write_bits(type_code, 6);
    if spec.wasted == 0 {
        w.write_bits(0, 1);
    } else {
        w.write_bits(1, 1);
        w.write_unary((spec.wasted - 1) as u64);
    }
    match &spec.kind {
        Kind::Constant(value) => {
            w.write_signed(shift_down(&[*value])[0], effective);
        }
        Kind::Verbatim(samples) => {
            for s in shift_down(samples) {
                w.write_signed(s, effective);
            }
        }
        Kind::Fixed {
            order,
            samples,
            residual,
        } => {
            let samples = shift_down(samples);
            for &s in &samples[..*order] {
                w.write_signed(s, effective);
            }
            let residuals: Vec<i128> = (*order..samples.len())
                .map(|n| samples[n] as i128 - fixed_predict(*order, &samples, n))
                .collect();
            encode_residual(w, &residuals, *order, residual);
        }
        Kind::Lpc {
            coefficients,
            shift,
            precision,
            samples,
            residual,
        } => {
            let samples = shift_down(samples);
            let order = coefficients.len();
            for &s in &samples[..order] {
                w.write_signed(s, effective);
            }
            w.write_bits((*precision - 1) as u64, 4);
            w.write_signed(*shift, 5);
            for &c in coefficients {
                w.write_signed(c, *precision);
            }
            let residuals: Vec<i128> = (order..samples.len())
                .map(|n| {
                    let sum: i128 = coefficients
                        .iter()
                        .enumerate()
                        .map(|(j, &c)| c as i128 * samples[n - 1 - j] as i128)
                        .sum();
                    let predicted = if *shift >= 0 {
                        sum >> shift
                    } else {
                        sum << (-shift)
                    };
                    samples[n] as i128 - predicted
                })
                .collect();
            encode_residual(w, &residuals, order, residual);
        }
        Kind::Raw(_) => unreachable!(),
    }
}

struct FrameOpts {
    blocksize_code: Option<u32>,
    sample_rate_code: u32,
    sample_rate_extra: Option<u32>,
    sample_size_code: u32,
    coded_number: Vec<u8>,
    blocking_strategy: u32,
}

impl Default for FrameOpts {
    fn default() -> Self {
        Self {
            blocksize_code: None,
            sample_rate_code: 0,
            sample_rate_extra: None,
            sample_size_code: 0,
            coded_number: vec![0],
            blocking_strategy: 0,
        }
    }
}

fn encode_frame(
    blocksize: usize,
    channel_code: u32,
    bps: u32,
    subframes: &[SubSpec],
    opts: &FrameOpts,
) -> Vec<u8> {
    let blocksize_code = opts
        .blocksize_code
        .unwrap_or(if blocksize <= 256 { 6 } else { 7 });
    let mut w = BitWriter::default();
    w.write_bits(0b11_1111_1111_1110, 14);
    w.write_bits(0, 1); // reserved
    w.write_bits(opts.blocking_strategy as u64, 1);
    w.write_bits(blocksize_code as u64, 4);
    w.write_bits(opts.sample_rate_code as u64, 4);
    w.write_bits(channel_code as u64, 4);
    w.write_bits(opts.sample_size_code as u64, 3);
    w.write_bits(0, 1); // reserved
    w.append_bytes(&opts.coded_number);
    match blocksize_code {
        6 => w.write_bits((blocksize - 1) as u64, 8),
        7 => w.write_bits((blocksize - 1) as u64, 16),
        _ => {}
    }
    match opts.sample_rate_code {
        12 => w.write_bits(opts.sample_rate_extra.unwrap() as u64, 8),
        13 | 14 => w.write_bits(opts.sample_rate_extra.unwrap() as u64, 16),
        _ => {}
    }
    w.align();
    let header_crc = crc8(&w.bytes);
    w.append_bytes(&[header_crc]);

    let subframe_bps: Vec<u32> = match channel_code {
        8 | 10 => vec![bps, bps + 1],
        9 => vec![bps + 1, bps],
        _ => vec![bps; subframes.len()],
    };
    for (spec, &sub_bps) in subframes.iter().zip(&subframe_bps) {
        encode_subframe(&mut w, spec, sub_bps);
    }
    w.align();
    let frame_crc = crc16(&w.bytes);
    w.append_bytes(&frame_crc.to_be_bytes());
    w.bytes
}

fn frame(blocksize: usize, channel_code: u32, bps: u32, subframes: &[SubSpec]) -> Vec<u8> {
    encode_frame(
        blocksize,
        channel_code,
        bps,
        subframes,
        &FrameOpts::default(),
    )
}

fn streaminfo(sr: u32, channels: u32, bps: u32, total: u64) -> Vec<u8> {
    let mut b = vec![0u8; 34];
    b[10] = (sr >> 12) as u8;
    b[11] = (sr >> 4) as u8;
    b[12] = (((sr & 0x0F) << 4) | ((channels - 1) << 1) | ((bps - 1) >> 4)) as u8;
    b[13] = ((((bps - 1) & 0x0F) << 4) | ((total >> 32) & 0x0F) as u32) as u8;
    b[14] = (total >> 24) as u8;
    b[15] = (total >> 16) as u8;
    b[16] = (total >> 8) as u8;
    b[17] = total as u8;
    b
}

fn metadata_block(block_type: u8, payload: &[u8], last: bool) -> Vec<u8> {
    let mut out = vec![
        (if last { 0x80 } else { 0 }) | block_type,
        (payload.len() >> 16) as u8,
        (payload.len() >> 8) as u8,
        payload.len() as u8,
    ];
    out.extend_from_slice(payload);
    out
}

/// Assemble a stream: STREAMINFO, extra metadata, then frames.
fn stream(
    sr: u32,
    channels: u32,
    bps: u32,
    total: u64,
    extra_metadata: &[(u8, Vec<u8>)],
    frames: &[Vec<u8>],
) -> Vec<u8> {
    let mut out = b"fLaC".to_vec();
    out.extend(metadata_block(
        0,
        &streaminfo(sr, channels, bps, total),
        extra_metadata.is_empty(),
    ));
    for (i, (block_type, payload)) in extra_metadata.iter().enumerate() {
        out.extend(metadata_block(
            *block_type,
            payload,
            i + 1 == extra_metadata.len(),
        ));
    }
    for f in frames {
        out.extend_from_slice(f);
    }
    out
}

fn mono_stream(bps: u32, subframes: Vec<(usize, SubSpec)>) -> Vec<u8> {
    let total: usize = subframes.iter().map(|(n, _)| n).sum();
    let frames: Vec<Vec<u8>> = subframes
        .iter()
        .map(|(n, spec)| frame(*n, 0, bps, std::slice::from_ref(spec)))
        .collect();
    stream(16_000, 1, bps, total as u64, &[], &frames)
}

/// Expected mono output for per-channel sample rows at `bps`.
fn expected(channels: &[Vec<i64>], bps: u32) -> Vec<f32> {
    let scale = (1u64 << (bps - 1)) as f64;
    (0..channels[0].len())
        .map(|i| {
            let sum: i128 = channels.iter().map(|c| c[i] as i128).sum();
            (sum as f64 / channels.len() as f64 / scale) as f32
        })
        .collect()
}

fn sine(n: usize, amp: f64, step: f64, phase: f64) -> Vec<i64> {
    (0..n)
        .map(|i| (amp * (i as f64 * step + phase).sin()) as i64)
        .collect()
}

fn pseudo_random(n: usize, amp: i64, mut seed: u64) -> Vec<i64> {
    (0..n)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % (2 * amp as u64 + 1)) as i64 - amp
        })
        .collect()
}

// ------------------------------------------------------------ round trips

#[test]
fn verbatim_mono_16_exact_including_extremes() {
    let mut samples = sine(200, 20_000.0, 0.11, 0.0);
    samples[0] = -32_768;
    samples[1] = 32_767;
    samples[2] = 0;
    let bytes = mono_stream(
        16,
        vec![(200, SubSpec::new(Kind::Verbatim(samples.clone())))],
    );
    let audio = decode_flac(&bytes).unwrap();
    assert_eq!(audio.sample_rate, 16_000);
    assert_eq!(audio.channels, 1);
    assert_eq!(audio.samples, expected(&[samples], 16));
    assert_eq!(audio.samples[0], -1.0);
    // The magic dispatch reaches the same decoder.
    assert_eq!(decode_audio(&bytes).unwrap().samples, audio.samples);
}

#[test]
fn constant_and_verbatim_stereo_downmix() {
    let left = vec![12_345i64; 64];
    let right = sine(64, 9_000.0, 0.2, 1.0);
    let bytes = stream(
        44_100,
        2,
        16,
        64,
        &[],
        &[frame(
            64,
            1, // 2 independent channels
            16,
            &[
                SubSpec::new(Kind::Constant(12_345)),
                SubSpec::new(Kind::Verbatim(right.clone())),
            ],
        )],
    );
    let audio = decode_flac(&bytes).unwrap();
    assert_eq!(audio.channels, 2);
    assert_eq!(audio.samples, expected(&[left, right], 16));
}

#[test]
fn fixed_predictors_all_orders_with_partitions() {
    for order in 0..=4usize {
        let samples = sine(256, 15_000.0, 0.07, order as f64);
        let residual = ResidualSpec {
            method: 0,
            partition_order: 2,
            params: vec![
                Param::Rice(6),
                Param::Rice(4),
                Param::Auto,
                Param::Escape(15),
            ],
        };
        let bytes = mono_stream(
            16,
            vec![(
                256,
                SubSpec::new(Kind::Fixed {
                    order,
                    samples: samples.clone(),
                    residual,
                }),
            )],
        );
        let audio = decode_flac(&bytes).unwrap();
        assert_eq!(
            audio.samples,
            expected(&[samples], 16),
            "fixed order {order}"
        );
    }
}

#[test]
fn lpc_subframes_including_negative_shift_and_order_32() {
    // Ordinary LPC, 5-bit Rice parameters, 2 partitions.
    let samples = sine(256, 18_000.0, 0.09, 0.3);
    let bytes = mono_stream(
        16,
        vec![(
            256,
            SubSpec::new(Kind::Lpc {
                coefficients: vec![3_000, -1_500, 500],
                shift: 11,
                precision: 13,
                samples: samples.clone(),
                residual: ResidualSpec {
                    method: 1,
                    partition_order: 1,
                    params: vec![Param::Auto],
                },
            }),
        )],
    );
    assert_eq!(
        decode_flac(&bytes).unwrap().samples,
        expected(&[samples], 16)
    );

    // Negative shift (prediction shifted left), tiny precision.
    let samples = sine(128, 4_000.0, 0.13, 0.0);
    let bytes = mono_stream(
        16,
        vec![(
            128,
            SubSpec::new(Kind::Lpc {
                coefficients: vec![1, -1],
                shift: -1,
                precision: 3,
                samples: samples.clone(),
                residual: ResidualSpec::auto(),
            }),
        )],
    );
    assert_eq!(
        decode_flac(&bytes).unwrap().samples,
        expected(&[samples], 16)
    );

    // Maximum order 32, maximum precision 15.
    let samples = sine(128, 10_000.0, 0.05, 0.0);
    let mut coefficients = vec![0i64; 32];
    coefficients[0] = 16_383;
    coefficients[31] = -100;
    let bytes = mono_stream(
        16,
        vec![(
            128,
            SubSpec::new(Kind::Lpc {
                coefficients,
                shift: 14,
                precision: 15,
                samples: samples.clone(),
                residual: ResidualSpec::auto(),
            }),
        )],
    );
    assert_eq!(
        decode_flac(&bytes).unwrap().samples,
        expected(&[samples], 16)
    );
}

#[test]
fn rice_escape_raw_and_escape_zero_and_param_zero() {
    // Escape with raw 9-bit residuals after a fixed order-1 predictor.
    let samples: Vec<i64> = (0..64).map(|i| (i as i64 % 7) * 31 - 90).collect();
    let bytes = mono_stream(
        16,
        vec![(
            64,
            SubSpec::new(Kind::Fixed {
                order: 1,
                samples: samples.clone(),
                residual: ResidualSpec::escape(9),
            }),
        )],
    );
    assert_eq!(
        decode_flac(&bytes).unwrap().samples,
        expected(&[samples], 16)
    );

    // Escape-zero: constant signal via fixed order 1, zero residuals.
    let samples = vec![-777i64; 48];
    let bytes = mono_stream(
        16,
        vec![(
            48,
            SubSpec::new(Kind::Fixed {
                order: 1,
                samples: samples.clone(),
                residual: ResidualSpec::escape(0),
            }),
        )],
    );
    assert_eq!(
        decode_flac(&bytes).unwrap().samples,
        expected(&[samples], 16)
    );

    // Rice parameter 0: residuals are pure unary.
    let samples: Vec<i64> = (0..64).map(|i| (i as i64 * 3) % 5 - 2).collect();
    let bytes = mono_stream(
        16,
        vec![(
            64,
            SubSpec::new(Kind::Fixed {
                order: 1,
                samples: samples.clone(),
                residual: ResidualSpec::rice(0),
            }),
        )],
    );
    assert_eq!(
        decode_flac(&bytes).unwrap().samples,
        expected(&[samples], 16)
    );
}

#[test]
fn wasted_bits_verbatim_and_fixed() {
    let samples: Vec<i64> = sine(128, 2_000.0, 0.1, 0.0).iter().map(|s| s * 8).collect();
    let bytes = mono_stream(
        16,
        vec![(128, SubSpec::wasted(3, Kind::Verbatim(samples.clone())))],
    );
    assert_eq!(
        decode_flac(&bytes).unwrap().samples,
        expected(&[samples], 16)
    );

    let samples: Vec<i64> = sine(128, 500.0, 0.08, 0.0).iter().map(|s| s * 16).collect();
    let bytes = mono_stream(
        16,
        vec![(
            128,
            SubSpec::wasted(
                4,
                Kind::Fixed {
                    order: 2,
                    samples: samples.clone(),
                    residual: ResidualSpec::auto(),
                },
            ),
        )],
    );
    assert_eq!(
        decode_flac(&bytes).unwrap().samples,
        expected(&[samples], 16)
    );
}

#[test]
fn channel_decorrelation_all_modes() {
    // Left near full scale, right near negative full scale, so the
    // side channel genuinely needs its extra bit. Odd sums exercise
    // the mid-side parity bit.
    let left: Vec<i64> = sine(128, 2_000.0, 0.1, 0.0)
        .iter()
        .map(|s| s + 29_001)
        .collect();
    let right: Vec<i64> = sine(128, 1_500.0, 0.13, 2.0)
        .iter()
        .map(|s| s - 29_000)
        .collect();
    let side: Vec<i64> = left.iter().zip(&right).map(|(l, r)| l - r).collect();
    let mid: Vec<i64> = left.iter().zip(&right).map(|(l, r)| (l + r) >> 1).collect();
    let want = expected(&[left.clone(), right.clone()], 16);

    let fixed = |samples: Vec<i64>| {
        SubSpec::new(Kind::Fixed {
            order: 2,
            samples,
            residual: ResidualSpec::auto(),
        })
    };
    // Left-side (8): subframes are left, side.
    let bytes = stream(
        16_000,
        2,
        16,
        128,
        &[],
        &[frame(
            128,
            8,
            16,
            &[fixed(left.clone()), fixed(side.clone())],
        )],
    );
    assert_eq!(decode_flac(&bytes).unwrap().samples, want, "left-side");
    // Right-side (9): subframes are side, right.
    let bytes = stream(
        16_000,
        2,
        16,
        128,
        &[],
        &[frame(128, 9, 16, &[fixed(side), fixed(right.clone())])],
    );
    assert_eq!(decode_flac(&bytes).unwrap().samples, want, "right-side");
    // Mid-side (10): subframes are mid, side.
    let side: Vec<i64> = left.iter().zip(&right).map(|(l, r)| l - r).collect();
    let bytes = stream(
        16_000,
        2,
        16,
        128,
        &[],
        &[frame(128, 10, 16, &[fixed(mid), fixed(side)])],
    );
    assert_eq!(decode_flac(&bytes).unwrap().samples, want, "mid-side");
}

#[test]
fn bit_depths_8_12_20_24_32() {
    for bps in [8u32, 12, 20, 24, 32] {
        let max = (1i64 << (bps - 1)) - 1;
        let mut samples = pseudo_random(96, max / 3, 0x1234 + bps as u64);
        samples[0] = -(1i64 << (bps - 1));
        samples[1] = max;
        let bytes = mono_stream(
            bps,
            vec![(96, SubSpec::new(Kind::Verbatim(samples.clone())))],
        );
        let audio = decode_flac(&bytes).unwrap();
        assert_eq!(audio.samples, expected(&[samples], bps), "{bps}-bit");
        assert_eq!(audio.samples[0], -1.0, "{bps}-bit full scale");
    }
    // 32-bit through an LPC subframe (side/predictor headroom).
    let samples = sine(128, 1_000_000_000.0, 0.07, 0.0);
    let bytes = mono_stream(
        32,
        vec![(
            128,
            SubSpec::new(Kind::Lpc {
                coefficients: vec![16_000, -8_000],
                shift: 13,
                precision: 15,
                samples: samples.clone(),
                residual: ResidualSpec::auto(),
            }),
        )],
    );
    assert_eq!(
        decode_flac(&bytes).unwrap().samples,
        expected(&[samples], 32)
    );
}

#[test]
fn eight_channels_and_metadata_skipping_and_multiple_frames() {
    // 8 independent channels, verbatim.
    let channels: Vec<Vec<i64>> = (0..8)
        .map(|c| {
            sine(
                32,
                5_000.0 + c as f64 * 100.0,
                0.1 + c as f64 * 0.01,
                c as f64,
            )
        })
        .collect();
    let subframes: Vec<SubSpec> = channels
        .iter()
        .map(|c| SubSpec::new(Kind::Verbatim(c.clone())))
        .collect();
    let bytes = stream(48_000, 8, 16, 32, &[], &[frame(32, 7, 16, &subframes)]);
    let audio = decode_flac(&bytes).unwrap();
    assert_eq!(audio.channels, 8);
    assert_eq!(audio.samples, expected(&channels, 16));

    // Every skippable metadata type present, three frames of
    // different subframe kinds, total declared.
    let a = sine(64, 8_000.0, 0.1, 0.0);
    let b = vec![42i64; 32];
    let c = sine(64, 8_000.0, 0.12, 1.0);
    let bytes = stream(
        22_050,
        1,
        16,
        160,
        &[
            (1, vec![0u8; 100]),                   // PADDING
            (2, b"TESTapplication-data".to_vec()), // APPLICATION
            (3, vec![0u8; 18]),                    // SEEKTABLE
            (4, vec![0u8; 40]),                    // VORBIS_COMMENT
            (5, vec![0u8; 60]),                    // CUESHEET
            (6, vec![0u8; 80]),                    // PICTURE
            (126, vec![7u8; 10]),                  // reserved, skipped
        ],
        &[
            frame(64, 0, 16, &[SubSpec::new(Kind::Verbatim(a.clone()))]),
            frame(32, 0, 16, &[SubSpec::new(Kind::Constant(42))]),
            frame(
                64,
                0,
                16,
                &[SubSpec::new(Kind::Fixed {
                    order: 2,
                    samples: c.clone(),
                    residual: ResidualSpec::auto(),
                })],
            ),
        ],
    );
    let audio = decode_flac(&bytes).unwrap();
    assert_eq!(audio.sample_rate, 22_050);
    let mut want = expected(&[a], 16);
    want.extend(expected(&[b], 16));
    want.extend(expected(&[c], 16));
    assert_eq!(audio.samples, want);

    // Unknown total (0 in STREAMINFO) is accepted.
    let samples = sine(32, 1_000.0, 0.1, 0.0);
    let bytes = stream(
        16_000,
        1,
        16,
        0,
        &[],
        &[frame(
            32,
            0,
            16,
            &[SubSpec::new(Kind::Verbatim(samples.clone()))],
        )],
    );
    assert_eq!(
        decode_flac(&bytes).unwrap().samples,
        expected(&[samples], 16)
    );
}

#[test]
fn explicit_header_codes() {
    // Blocksize code 1 (=192), sample-rate code 5 (=16 kHz),
    // sample-size code 4 (=16 bit), two-byte coded number,
    // variable blocking strategy.
    let samples = sine(192, 9_000.0, 0.06, 0.0);
    let opts = FrameOpts {
        blocksize_code: Some(1),
        sample_rate_code: 5,
        sample_size_code: 4,
        coded_number: vec![0xC2, 0x80],
        blocking_strategy: 1,
        ..FrameOpts::default()
    };
    let bytes = stream(
        16_000,
        1,
        16,
        192,
        &[],
        &[encode_frame(
            192,
            0,
            16,
            &[SubSpec::new(Kind::Verbatim(samples.clone()))],
            &opts,
        )],
    );
    assert_eq!(
        decode_flac(&bytes).unwrap().samples,
        expected(&[samples], 16)
    );

    // Sample-rate extra codes: 12 (8-bit x1000), 13 (16-bit),
    // 14 (16-bit x10).
    for (sr, code, extra) in [
        (32_000u32, 12u32, 32u32),
        (11_025, 13, 11_025),
        (44_100, 14, 4_410),
    ] {
        let samples = sine(32, 1_000.0, 0.1, 0.0);
        let opts = FrameOpts {
            sample_rate_code: code,
            sample_rate_extra: Some(extra),
            ..FrameOpts::default()
        };
        let bytes = stream(
            sr,
            1,
            16,
            32,
            &[],
            &[encode_frame(
                32,
                0,
                16,
                &[SubSpec::new(Kind::Verbatim(samples.clone()))],
                &opts,
            )],
        );
        let audio = decode_flac(&bytes).unwrap();
        assert_eq!(audio.sample_rate, sr, "sr code {code}");
        assert_eq!(audio.samples, expected(&[samples], 16));
    }
}

// ------------------------------------------------------------ real ffmpeg

#[test]
fn ffmpeg_mono16_lpc_exact() {
    let audio = decode_flac(FFMPEG_MONO16).unwrap();
    assert_eq!(audio.sample_rate, 16_000);
    assert_eq!(audio.channels, 1);
    let want: Vec<f32> = FFMPEG_MONO16_EXPECTED
        .iter()
        .map(|&s| (s as f64 / 32_768.0) as f32)
        .collect();
    assert_eq!(audio.samples, want);
}

#[test]
fn ffmpeg_stereo_mid_side_exact_downmix() {
    let audio = decode_flac(FFMPEG_STEREO_MID_SIDE).unwrap();
    assert_eq!(audio.sample_rate, 16_000);
    assert_eq!(audio.channels, 2);
    let want: Vec<f32> = FFMPEG_STEREO_MID_SIDE_EXPECTED
        .chunks_exact(2)
        .map(|lr| ((lr[0] as f64 + lr[1] as f64) / 2.0 / 32_768.0) as f32)
        .collect();
    assert_eq!(audio.samples, want);
}

#[test]
fn ffmpeg_mono24_exact() {
    let audio = decode_flac(FFMPEG_MONO24).unwrap();
    assert_eq!(audio.sample_rate, 16_000);
    assert_eq!(audio.channels, 1);
    let want: Vec<f32> = FFMPEG_MONO24_EXPECTED
        .iter()
        .map(|&s| (s as f64 / 8_388_608.0) as f32)
        .collect();
    assert_eq!(audio.samples, want);
}

// ------------------------------------------------------------ dispatch

#[test]
fn decode_audio_dispatch_and_file() {
    // Minimal 16-bit mono WAV built by hand.
    let mut wav = Vec::new();
    let data: Vec<u8> = [0i16, 16_384, -16_384, 32_767]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    wav.extend(b"RIFF");
    wav.extend((36 + data.len() as u32).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes()); // PCM
    wav.extend(1u16.to_le_bytes()); // channels
    wav.extend(16_000u32.to_le_bytes());
    wav.extend(32_000u32.to_le_bytes());
    wav.extend(2u16.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend((data.len() as u32).to_le_bytes());
    wav.extend(&data);
    let audio = decode_audio(&wav).unwrap();
    assert_eq!(audio.samples.len(), 4);
    assert_eq!(audio.samples[1], 0.5);

    assert!(decode_audio(b"NOPE....").is_err());
    assert!(decode_audio(b"fL").is_err());
    assert!(decode_audio(b"").is_err());

    // decode_audio_file dispatches on magic, not extension: a FLAC
    // file works under its real name and WAV bytes work under .flac.
    let dir = std::env::temp_dir().join(format!("mmte-flac-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let flac_path = dir.join("clip.flac");
    std::fs::write(&flac_path, FFMPEG_MONO16).unwrap();
    let audio = decode_audio_file(&flac_path).unwrap();
    assert_eq!(audio.samples.len(), FFMPEG_MONO16_EXPECTED.len());
    let misnamed = dir.join("actually-wav.flac");
    std::fs::write(&misnamed, &wav).unwrap();
    assert_eq!(decode_audio_file(&misnamed).unwrap().samples.len(), 4);
    assert!(decode_audio_file(&dir.join("missing.flac")).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------------------ malformed

fn valid_small_stream() -> Vec<u8> {
    let samples = sine(64, 10_000.0, 0.1, 0.0);
    mono_stream(
        16,
        vec![(
            64,
            SubSpec::new(Kind::Fixed {
                order: 2,
                samples,
                residual: ResidualSpec::auto(),
            }),
        )],
    )
}

#[test]
fn malformed_inputs_error_never_panic() {
    let valid = valid_small_stream();

    // Bad / unsupported magic.
    assert!(decode_flac(b"").is_err());
    assert!(decode_flac(b"fLa").is_err());
    assert!(decode_flac(b"NOPE....").is_err());
    let ogg = decode_flac(b"OggS....").unwrap_err().to_string();
    assert!(ogg.contains("Ogg"), "{ogg}");
    let id3 = decode_flac(b"ID3\x03....").unwrap_err().to_string();
    assert!(id3.contains("ID3"), "{id3}");

    // Metadata problems.
    let mut not_streaminfo = b"fLaC".to_vec();
    not_streaminfo.extend(metadata_block(1, &[0u8; 10], true));
    assert!(decode_flac(&not_streaminfo).is_err());
    let mut duplicate = b"fLaC".to_vec();
    duplicate.extend(metadata_block(0, &streaminfo(16_000, 1, 16, 0), false));
    duplicate.extend(metadata_block(0, &streaminfo(16_000, 1, 16, 0), true));
    assert!(decode_flac(&duplicate).is_err());
    let mut bad_type = b"fLaC".to_vec();
    bad_type.extend(metadata_block(0, &streaminfo(16_000, 1, 16, 0), false));
    bad_type.extend(metadata_block(127, &[0u8; 4], true));
    assert!(decode_flac(&bad_type).is_err());
    let mut truncated_meta = b"fLaC".to_vec();
    truncated_meta.extend([0x80, 0x00, 0x10, 0x00]); // declares 4096 bytes
    truncated_meta.extend([0u8; 10]);
    assert!(decode_flac(&truncated_meta).is_err());
    // Metadata only, no frames.
    let no_frames = stream(16_000, 1, 16, 0, &[], &[]);
    assert!(decode_flac(&no_frames).is_err());
    // STREAMINFO length wrong.
    let mut short_info = b"fLaC".to_vec();
    short_info.extend(metadata_block(0, &[0u8; 20], true));
    assert!(decode_flac(&short_info).is_err());

    // STREAMINFO field validation + sample cap, rejected up front.
    for (sr, ch, bps) in [
        (0, 1, 16),
        (16_000, 1, 3),
        (16_000, 1, 33),
        (900_000, 1, 16),
    ] {
        let bytes = stream(
            sr,
            ch,
            bps,
            0,
            &[],
            &[frame(4, 0, 16, &[SubSpec::new(Kind::Constant(0))])],
        );
        assert!(decode_flac(&bytes).is_err(), "sr={sr} ch={ch} bps={bps}");
    }
    let over_cap = stream(16_000, 1, 16, MAX_FLAC_FRAMES as u64 + 1, &[], &[]);
    let err = decode_flac(&over_cap).unwrap_err().to_string();
    assert!(err.contains("limit"), "{err}");

    // CRC-8: flip the coded-number byte (frame starts at 42:
    // 4 marker + 38 STREAMINFO block; coded number is header byte 4).
    let mut bad_crc8 = valid.clone();
    bad_crc8[42 + 4] ^= 0x01;
    let err = decode_flac(&bad_crc8).unwrap_err().to_string();
    assert!(err.contains("CRC-8"), "{err}");
    // CRC-16: flip the final byte.
    let mut bad_crc16 = valid.clone();
    *bad_crc16.last_mut().unwrap() ^= 0x01;
    let err = decode_flac(&bad_crc16).unwrap_err().to_string();
    assert!(err.contains("CRC-16"), "{err}");
    // Corrupt a subframe byte: CRC-16 must catch it.
    let mut corrupt = valid.clone();
    corrupt[60] ^= 0x40;
    assert!(decode_flac(&corrupt).is_err());

    // Truncation at every length, and trailing garbage.
    for len in 0..valid.len() {
        assert!(decode_flac(&valid[..len]).is_err(), "truncated to {len}");
    }
    let mut trailing = valid.clone();
    trailing.extend([0xFF, 0xFF, 0xFF, 0xFF]);
    assert!(decode_flac(&trailing).is_err());
    let mut trailing_one = valid.clone();
    trailing_one.push(0);
    assert!(decode_flac(&trailing_one).is_err());

    // Declared total does not match decoded total.
    let samples = sine(32, 1_000.0, 0.1, 0.0);
    let bytes = stream(
        16_000,
        1,
        16,
        33,
        &[],
        &[frame(32, 0, 16, &[SubSpec::new(Kind::Verbatim(samples))])],
    );
    assert!(decode_flac(&bytes).is_err());

    // Frame/STREAMINFO mismatches: channels, sample rate, bit depth.
    let bytes = stream(
        16_000,
        2,
        16,
        32,
        &[],
        &[frame(32, 0, 16, &[SubSpec::new(Kind::Constant(0))])],
    );
    assert!(decode_flac(&bytes).is_err(), "channel mismatch");
    let opts = FrameOpts {
        sample_rate_code: 5, // 16 kHz frame in a 44.1 kHz stream
        ..FrameOpts::default()
    };
    let bytes = stream(
        44_100,
        1,
        16,
        32,
        &[],
        &[encode_frame(
            32,
            0,
            16,
            &[SubSpec::new(Kind::Constant(0))],
            &opts,
        )],
    );
    assert!(decode_flac(&bytes).is_err(), "sample-rate mismatch");
    let opts = FrameOpts {
        sample_size_code: 4, // 16-bit frame in a 24-bit stream
        ..FrameOpts::default()
    };
    let bytes = stream(
        16_000,
        1,
        24,
        32,
        &[],
        &[encode_frame(
            32,
            0,
            24,
            &[SubSpec::new(Kind::Constant(0))],
            &opts,
        )],
    );
    assert!(decode_flac(&bytes).is_err(), "bit-depth mismatch");

    // Reserved header codes.
    for opts in [
        FrameOpts {
            blocksize_code: Some(0),
            ..FrameOpts::default()
        },
        FrameOpts {
            sample_rate_code: 15,
            ..FrameOpts::default()
        },
        FrameOpts {
            sample_size_code: 3,
            ..FrameOpts::default()
        },
        FrameOpts {
            sample_size_code: 7,
            ..FrameOpts::default()
        },
        FrameOpts {
            coded_number: vec![0xFF],
            ..FrameOpts::default()
        },
        FrameOpts {
            coded_number: vec![0xC2, 0x20],
            ..FrameOpts::default()
        },
    ] {
        let bytes = stream(
            16_000,
            1,
            16,
            32,
            &[],
            &[encode_frame(
                32,
                0,
                16,
                &[SubSpec::new(Kind::Constant(0))],
                &opts,
            )],
        );
        assert!(decode_flac(&bytes).is_err(), "reserved header code");
    }
    // Reserved channel assignment 11.
    let bytes = stream(
        16_000,
        2,
        16,
        32,
        &[],
        &[frame(
            32,
            11,
            16,
            &[
                SubSpec::new(Kind::Constant(0)),
                SubSpec::new(Kind::Constant(0)),
            ],
        )],
    );
    assert!(decode_flac(&bytes).is_err(), "reserved channel assignment");

    // Reserved subframe type, wasted bits eating the whole sample,
    // bad LPC precision, impossible residual partitions.
    let raw_cases: Vec<Vec<(u64, u32)>> = vec![
        vec![(0, 1), (2, 6), (0, 1)],                  // reserved type 2
        vec![(0, 1), (13, 6), (0, 1)],                 // reserved type 13
        vec![(1, 1), (1, 6), (0, 1)],                  // padding bit set
        vec![(0, 1), (1, 6), (1, 1), (0, 20), (1, 1)], // wasted >= bps
        // LPC order 1, warmup 0, precision code 0b1111:
        vec![(0, 1), (32, 6), (0, 1), (0, 16), (0x0F, 4)],
        // FIXED order 4, warmups, residual method 0 partition order 3
        // (partition size 2 < order 4) in a 16-sample block:
        vec![(0, 1), (12, 6), (0, 1), (0, 64), (0, 2), (3, 4)],
        // FIXED order 0, residual coding method 2 (reserved):
        vec![(0, 1), (8, 6), (0, 1), (2, 2), (0, 4)],
    ];
    for bits in raw_cases {
        let bytes = stream(
            16_000,
            1,
            16,
            16,
            &[],
            &[frame(16, 0, 16, &[SubSpec::new(Kind::Raw(bits))])],
        );
        assert!(decode_flac(&bytes).is_err(), "raw malformed subframe");
    }
}

#[test]
fn partition_order_not_dividing_blocksize_errors() {
    // Hand-craft: FIXED order 1 in a 100-sample block, residual
    // partition order 3 (100 % 8 != 0). The decoder must reject
    // before reading any Rice parameter.
    let bits = vec![
        (0, 1),  // padding
        (9, 6),  // FIXED order 1
        (0, 1),  // no wasted bits
        (0, 16), // warmup sample
        (0, 2),  // residual method 0
        (3, 4),  // partition order 3
    ];
    let bytes = stream(
        16_000,
        1,
        16,
        100,
        &[],
        &[frame(100, 0, 16, &[SubSpec::new(Kind::Raw(bits))])],
    );
    let err = decode_flac(&bytes).unwrap_err().to_string();
    assert!(err.contains("partition"), "{err}");
}

#[test]
fn deterministic_mutations_never_panic() {
    let valid = valid_small_stream();
    for at in 0..valid.len() {
        for xor in [0x01u8, 0x40, 0x80, 0xFF] {
            let mut mutated = valid.clone();
            mutated[at] ^= xor;
            // Ok or Err are both acceptable; a panic is not.
            let _ = decode_flac(&mutated);
            let _ = decode_audio(&mutated);
        }
    }
    // Random garbage with a FLAC marker.
    let mut seed = 0x9E37_79B9u64;
    for _ in 0..200 {
        let mut garbage = b"fLaC".to_vec();
        for _ in 0..120 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            garbage.push(seed as u8);
        }
        let _ = decode_flac(&garbage);
    }
}

// ------------------------------------------------------------ ffmpeg fixtures
//
// Provenance: generated 2026-12-26 with ffmpeg 9.1 (`ffmpeg -i in.wav
// -c:a flac`, stereo fixture additionally `-ch_mode mid_side`) from
// synthetic sine WAVs at 16 kHz:
//   mono16: 192 samples, int(12000*sin(0.11i) + 3000*sin(0.031i))
//   stereo: 192 frames, L=int(10000*sin(0.09i)),
//           R=int(7000*sin(0.13i + 1))
//   mono24: 128 samples, int(3000000*sin(0.17i) + 500000*sin(0.043i))
// The 8192-byte PADDING metadata block ffmpeg appends was stripped
// (and the last-metadata flag moved to the VORBIS_COMMENT block);
// every frame byte is exactly as ffmpeg wrote it. The *_EXPECTED
// arrays are the original integer samples fed to the encoder.

const FFMPEG_MONO16: &[u8] = &[
    0x66, 0x4c, 0x61, 0x43, 0x00, 0x00, 0x00, 0x22, 0x00, 0xc0, 0x00, 0xc0, 0x00, 0x00, 0x9a, 0x00,
    0x00, 0x9a, 0x03, 0xe8, 0x00, 0xf0, 0x00, 0x00, 0x00, 0xc0, 0xd6, 0xb5, 0x5d, 0x2b, 0x5b, 0x53,
    0x14, 0x44, 0x17, 0x63, 0xdd, 0x43, 0x46, 0xa8, 0xeb, 0xa3, 0x84, 0x00, 0x00, 0x2e, 0x0d, 0x00,
    0x00, 0x00, 0x4c, 0x61, 0x76, 0x66, 0x36, 0x33, 0x2e, 0x31, 0x36, 0x2e, 0x31, 0x30, 0x30, 0x01,
    0x00, 0x00, 0x00, 0x15, 0x00, 0x00, 0x00, 0x65, 0x6e, 0x63, 0x6f, 0x64, 0x65, 0x72, 0x3d, 0x4c,
    0x61, 0x76, 0x66, 0x36, 0x33, 0x2e, 0x31, 0x36, 0x2e, 0x31, 0x30, 0x30, 0xff, 0xf8, 0x15, 0x08,
    0x00, 0x40, 0x4e, 0x00, 0x00, 0x05, 0x82, 0x0a, 0xf4, 0x10, 0x47, 0x15, 0x6a, 0x1a, 0x4f, 0x1e,
    0xe8, 0x23, 0x27, 0xe6, 0x30, 0x53, 0x88, 0xaa, 0xc0, 0x8e, 0xd8, 0x01, 0xb1, 0x5d, 0xce, 0x02,
    0x1b, 0x3f, 0x1d, 0x88, 0x65, 0x38, 0xa6, 0x10, 0x42, 0x04, 0x61, 0x18, 0x8d, 0x93, 0x60, 0x25,
    0xd4, 0x8c, 0xcf, 0x29, 0x14, 0xae, 0x63, 0x18, 0x41, 0x0e, 0x45, 0x14, 0x49, 0xcf, 0x12, 0xf3,
    0xcb, 0x38, 0xb3, 0xc8, 0xa3, 0xc8, 0x3d, 0xe7, 0xb8, 0xc7, 0x94, 0xe7, 0x08, 0xc2, 0x63, 0x46,
    0xfa, 0xbc, 0x39, 0x77, 0x2a, 0x9c, 0xa7, 0x72, 0x9d, 0x5c, 0x8b, 0x4b, 0x0a, 0x8e, 0xdc, 0x95,
    0x89, 0x10, 0x88, 0x6c, 0x34, 0x11, 0x18, 0x85, 0x1a, 0xec, 0xf9, 0xd5, 0x4a, 0x2a, 0x6f, 0xff,
    0x45, 0x14, 0xd5, 0x4d, 0x75, 0x5b, 0x55, 0x17, 0x6d, 0x56, 0xfe, 0xff, 0x5b, 0xea, 0xfb, 0x44,
    0x85, 0x14, 0x55, 0x2a, 0xac, 0x56, 0x53, 0x17, 0x36, 0x64, 0x64, 0x13, 0x11, 0x18, 0x44, 0x82,
    0xc9, 0x90, 0xe6, 0x66, 0x1d, 0x9f,
];
const FFMPEG_MONO16_EXPECTED: &[i32] = &[
    0, 1410, 2804, 4167, 5482, 6735, 7912, 8999, 9985, 10858, 11609, 12230, 12715, 13057, 13255,
    13307, 13213, 12975, 12597, 12085, 11445, 10686, 9818, 8852, 7801, 6679, 5499, 4276, 3027,
    1767, 511, -723, -1921, -3069, -4151, -5154, -6065, -6873, -7567, -8139, -8581, -8888, -9056,
    -9082, -8966, -8709, -8313, -7784, -7128, -6352, -5467, -4481, -3409, -2261, -1053, 200, 1484,
    2784, 4082, 5364, 6613, 7815, 8953, 10015, 10986, 11856, 12612, 13245, 13747, 14112, 14335,
    14412, 14341, 14124, 13761, 13257, 12617, 11849, 10960, 9960, 8862, 7676, 6418, 5101, 3740,
    2352, 951, -446, -1823, -3165, -4457, -5683, -6829, -7884, -8835, -9671, -10385, -10967,
    -11412, -11715, -11875, -11889, -11760, -11489, -11081, -10541, -9878, -9101, -8219, -7245,
    -6191, -5071, -3899, -2692, -1463, -230, 992, 2188, 3341, 4438, 5464, 6406, 7251, 7988, 8609,
    9103, 9465, 9690, 9773, 9714, 9513, 9170, 8690, 8078, 7340, 6485, 5523, 4465, 3323, 2111, 843,
    -466, -1802, -3148, -4487, -5805, -7085, -8313, -9472, -10551, -11535, -12413, -13174, -13810,
    -14312, -14674, -14892, -14963, -14887, -14663, -14294, -13785, -13142, -12371, -11483, -10486,
    -9394, -8218, -6973, -5673, -4333, -2969, -1597, -233, 1106, 2407, 3654, 4832, 5928, 6929,
    7824, 8602, 9256, 9778, 10163, 10406, 10507, 10464, 10278, 9954, 9496, 8910,
];

const FFMPEG_STEREO_MID_SIDE: &[u8] = &[
    0x66, 0x4c, 0x61, 0x43, 0x00, 0x00, 0x00, 0x22, 0x00, 0xc0, 0x00, 0xc0, 0x00, 0x01, 0x1d, 0x00,
    0x01, 0x1d, 0x03, 0xe8, 0x02, 0xf0, 0x00, 0x00, 0x00, 0xc0, 0x28, 0xd7, 0x28, 0xa8, 0xf9, 0xc6,
    0xeb, 0x7c, 0x8b, 0xd1, 0x7f, 0x5f, 0x4e, 0x3c, 0xd9, 0x33, 0x84, 0x00, 0x00, 0x2e, 0x0d, 0x00,
    0x00, 0x00, 0x4c, 0x61, 0x76, 0x66, 0x36, 0x33, 0x2e, 0x31, 0x36, 0x2e, 0x31, 0x30, 0x30, 0x01,
    0x00, 0x00, 0x00, 0x15, 0x00, 0x00, 0x00, 0x65, 0x6e, 0x63, 0x6f, 0x64, 0x65, 0x72, 0x3d, 0x4c,
    0x61, 0x76, 0x66, 0x36, 0x33, 0x2e, 0x31, 0x36, 0x2e, 0x31, 0x30, 0x30, 0xff, 0xf8, 0x15, 0xa8,
    0x00, 0x58, 0x4e, 0x0b, 0x81, 0x0e, 0x1e, 0x10, 0x83, 0x12, 0xa8, 0x14, 0x88, 0x16, 0x1f, 0x17,
    0x6a, 0x18, 0x66, 0xe6, 0x30, 0x46, 0x87, 0xc2, 0xc7, 0xca, 0xc2, 0xa9, 0xd7, 0xbd, 0x98, 0xe2,
    0x4d, 0xff, 0x08, 0x04, 0x44, 0x23, 0x31, 0x10, 0x4c, 0x36, 0x11, 0x08, 0x42, 0x11, 0x0d, 0x98,
    0x94, 0xd5, 0x3a, 0x3e, 0x7a, 0xae, 0xee, 0x73, 0x94, 0xe2, 0x9b, 0x5a, 0xd5, 0xbd, 0x2f, 0xf6,
    0xa7, 0xff, 0x6e, 0xf2, 0xfa, 0xb9, 0x48, 0x21, 0x8c, 0x31, 0xc7, 0x30, 0x51, 0x06, 0x1c, 0x51,
    0x07, 0x10, 0x63, 0x98, 0x47, 0x11, 0x48, 0x8e, 0x93, 0x9d, 0x95, 0xea, 0xd2, 0xf5, 0x92, 0xb2,
    0x49, 0x7b, 0x49, 0x59, 0x29, 0x25, 0x2b, 0xf4, 0xde, 0xdc, 0x4c, 0x22, 0x55, 0x4c, 0xc5, 0x21,
    0x4c, 0x41, 0x1c, 0xe5, 0x31, 0x0a, 0x21, 0x08, 0x22, 0x08, 0x86, 0x64, 0x64, 0x44, 0x46, 0x99,
    0xa6, 0x6e, 0x4e, 0x99, 0x48, 0xec, 0xe4, 0x3c, 0xaf, 0x0f, 0x85, 0x87, 0x57, 0x39, 0x5c, 0xe9,
    0xde, 0x8f, 0xef, 0x56, 0x47, 0xb3, 0xdb, 0xdf, 0x0d, 0xf2, 0x74, 0xfa, 0xdd, 0xfe, 0x55, 0xbf,
    0xa7, 0x5c, 0xc6, 0x71, 0xb0, 0x5f, 0x13, 0xc9, 0xeb, 0x2a, 0x18, 0xfd, 0xe2, 0x6c, 0x26, 0x87,
    0xe4, 0xe0, 0x08, 0x31, 0x82, 0x30, 0x62, 0x10, 0x68, 0x66, 0x4b, 0xaf, 0x8f, 0x5c, 0xfc, 0x55,
    0x70, 0xbc, 0x75, 0x38, 0xf0, 0x2e, 0x0a, 0x82, 0xc5, 0xcb, 0x19, 0xc4, 0x52, 0x42, 0x26, 0x1b,
    0x84, 0xe1, 0xa8, 0xcc, 0x84, 0x64, 0x23, 0x63, 0x51, 0x23, 0x66, 0xc9, 0x9a, 0x22, 0x52, 0x54,
    0x45, 0x19, 0xf1, 0x0a, 0x31, 0xc8, 0xa9, 0xe7, 0xf7, 0xbc, 0x75, 0x7a, 0x57, 0xe7, 0xc2, 0xd3,
    0xda, 0xeb, 0x9d, 0x1c, 0x95, 0xb3, 0x31, 0x98, 0x81, 0x08, 0x60, 0xc4, 0x18, 0x21, 0x82, 0x08,
    0x31, 0x02, 0x08, 0x43, 0x19, 0x9b, 0x26, 0xd3, 0xae, 0x16, 0x1c, 0xae, 0x51, 0x4e, 0x72, 0x8a,
    0x51, 0x54, 0xe5, 0x2d, 0x3a, 0xf9, 0x68, 0x29, 0x22,
];
const FFMPEG_STEREO_MID_SIDE_EXPECTED: &[i32] = &[
    0, 5890, 898, 6330, 1790, 6664, 2667, 6885, 3522, 6990, 4349, 6978, 5141, 6847, 5891, 6601,
    6593, 6243, 7242, 5780, 7833, 5219, 8360, 4571, 8819, 3845, 9207, 3054, 9520, 2212, 9757, 1332,
    9914, 430, 9991, -478, 9987, -1379, 9903, -2257, 9738, -3097, 9494, -3885, 9174, -4607, 8779,
    -5251, 8313, -5807, 7780, -6264, 7184, -6616, 6530, -6857, 5823, -6981, 5069, -6988, 4273,
    -6877, 3443, -6649, 2586, -6310, 1707, -5864, 815, -5319, -84, -4684, -982, -3970, -1872,
    -3190, -2748, -2355, -3601, -1481, -4425, -581, -5213, 327, -5959, 1231, -6656, 2114, -7300,
    2961, -7885, 3758, -8406, 4492, -8858, 5150, -9239, 5721, -9546, 6196, -9775, 6565, -9925,
    6825, -9994, 6969, -9983, 6995, -9891, 6903, -9719, 6695, -9468, 6374, -9140, 5945, -8739,
    5416, -8266, 4795, -7727, 4094, -7125, 3323, -6466, 2497, -5754, 1628, -4996, 732, -4197, -176,
    -3364, -1082, -2504, -1969, -1624, -2823, -731, -3630, 168, -4375, 1066, -5046, 1955, -5633,
    2828, -6124, 3679, -6512, 4500, -6789, 5284, -6953, 6026, -6999, 6719, -6927, 7357, -6738,
    7936, -6435, 8451, -6023, 8897, -5510, 9271, -4904, 9570, -4216, 9792, -3456, 9935, -2637,
    9997, -1775, 9978, -882, 9878, 25, 9698, 932, 9440, 1824, 9106, 2684, 8697, 3500, 8219, 4256,
    7674, 4940, 7066, 5542, 6402, 6049, 5685, 6455, 4923, 6751, 4121, 6934, 3285, 6999, 2423, 6947,
    1541, 6777, 647, 6493, -252, 6099, -1149, 5602, -2037, 5011, -2909, 4335, -3757, 3586, -4575,
    2777, -5356, 1920, -6093, 1031, -6781, 125, -7414, -782, -7987, -1677, -8495, -2544, -8935,
    -3368, -9302, -4135, -9595, -4832, -9809, -5448, -9944, -5972, -9998, -6395, -9972, -6710,
    -9865, -6911, -9678, -6997, -9412, -6964, -9071, -6813, -8656, -6548, -8171, -6172, -7619,
    -5692, -7006, -5115, -6337, -4453, -5616, -3715, -4850, -2915, -4044, -2065, -3206, -1181,
    -2341, -276, -1458, 632, -563, 1530, 336, 2403, 1233, 3235, 2120, 4012, 2989, 4722, 3835, 5352,
    4649, 5891, 5426, 6332, 6159, 6665, 6842, 6886, 7470, 6991, 8037, 6977, 8540, 6846, 8973, 6600,
    9333, 6242, 9618, 5778, 9825, 5217, 9952, 4568, 9999, 3842, 9965, 3051, 9851, 2209, 9656, 1329,
    9383, 427, 9035, -481, 8613, -1382, 8122, -2260, 7565, -3100, 6946, -3887, 6272, -4609, 5546,
    -5253, 4776, -5808, 3967, -6266, 3126, -6617, 2259, -6857, 1375, -6981, 479, -6988, -420,
    -6876, -1316, -6648, -2202, -6309, -3069, -5862, -3912, -5317, -4724, -4682, -5497, -3968,
    -6225, -3187, -6903, -2352, -7526, -1477, -8087, -578, -8583, 330, -9009, 1234, -9363, 2117,
    -9641, 2964, -9840, 3761, -9960, 4494,
];

const FFMPEG_MONO24: &[u8] = &[
    0x66, 0x4c, 0x61, 0x43, 0x00, 0x00, 0x00, 0x22, 0x00, 0x80, 0x00, 0x80, 0x00, 0x01, 0x05, 0x00,
    0x01, 0x05, 0x03, 0xe8, 0x01, 0x70, 0x00, 0x00, 0x00, 0x80, 0x44, 0xbe, 0x29, 0xf1, 0x61, 0xbf,
    0x56, 0x9e, 0x85, 0xd1, 0x71, 0x98, 0x76, 0x66, 0x22, 0xbc, 0x84, 0x00, 0x00, 0x2e, 0x0d, 0x00,
    0x00, 0x00, 0x4c, 0x61, 0x76, 0x66, 0x36, 0x33, 0x2e, 0x31, 0x36, 0x2e, 0x31, 0x30, 0x30, 0x01,
    0x00, 0x00, 0x00, 0x15, 0x00, 0x00, 0x00, 0x65, 0x6e, 0x63, 0x6f, 0x64, 0x65, 0x72, 0x3d, 0x4c,
    0x61, 0x76, 0x66, 0x36, 0x33, 0x2e, 0x31, 0x36, 0x2e, 0x31, 0x30, 0x30, 0xff, 0xf8, 0x65, 0x0c,
    0x00, 0x7f, 0x24, 0x4e, 0x00, 0x00, 0x00, 0x08, 0x12, 0x90, 0x0f, 0xeb, 0xd0, 0x17, 0x54, 0x14,
    0x1e, 0x16, 0xf3, 0x24, 0x04, 0xc2, 0x28, 0xf3, 0xf9, 0x2c, 0xc2, 0x60, 0xe6, 0x31, 0x23, 0x82,
    0x56, 0xd3, 0x22, 0xaf, 0xb9, 0xfe, 0xed, 0x4f, 0xa2, 0xd6, 0xbe, 0x88, 0x20, 0xc7, 0x59, 0x9a,
    0x28, 0x5a, 0x21, 0x29, 0x6f, 0x3e, 0x69, 0xaa, 0xcd, 0xd2, 0xc6, 0x84, 0x5c, 0xd1, 0x6a, 0xd7,
    0x6d, 0xdb, 0xc0, 0xdd, 0x8e, 0xcd, 0x34, 0xa5, 0x90, 0xcc, 0x49, 0xaa, 0x11, 0x97, 0x8f, 0x25,
    0x26, 0xd8, 0xc5, 0x93, 0xbf, 0x04, 0xc6, 0x8b, 0xf6, 0x1c, 0x5e, 0x10, 0x30, 0x13, 0x6e, 0x15,
    0xd8, 0x17, 0x80, 0x18, 0x2e, 0x18, 0x12, 0x16, 0xf6, 0x15, 0x04, 0x12, 0x38, 0x3d, 0x48, 0x69,
    0xb8, 0xac, 0xc1, 0x06, 0x46, 0xb2, 0x95, 0x1c, 0xfa, 0xf6, 0x71, 0xa8, 0xe9, 0x07, 0xda, 0x6a,
    0xe2, 0x97, 0x75, 0x3d, 0xef, 0xfb, 0x4f, 0xfe, 0xff, 0xa7, 0xec, 0x7e, 0x8a, 0xea, 0xae, 0xf7,
    0x34, 0x59, 0x84, 0xec, 0xcf, 0x2e, 0x69, 0xaf, 0x6f, 0x4a, 0x23, 0x70, 0xa3, 0x72, 0xce, 0x8b,
    0xeb, 0x30, 0xd0, 0xc1, 0x32, 0xe2, 0x8a, 0x90, 0x24, 0xc5, 0xed, 0xad, 0x4f, 0x57, 0x3a, 0x0e,
    0xd5, 0x35, 0xd9, 0x3a, 0x24, 0xab, 0x8c, 0xb9, 0xb6, 0x48, 0xdc, 0xb9, 0x59, 0xb6, 0xd3, 0xe1,
    0xe2, 0x3c, 0x22, 0x7a, 0x22, 0x9d, 0x62, 0xa2, 0x22, 0x8b, 0xe2, 0x58, 0xa2, 0x0c, 0xe7, 0x53,
    0xcc, 0xca, 0x95, 0x63, 0x21, 0x8e, 0xdf, 0xda, 0xe1, 0xe9, 0x1c, 0xf6, 0x3f, 0x28, 0x35, 0x65,
    0x91, 0x0c, 0x21, 0x24, 0xb9, 0x38, 0x49, 0xe0, 0x4d, 0x12, 0x3e, 0x50, 0x19, 0x96, 0x5d, 0x84,
    0xf3, 0xbb, 0xde, 0x94, 0x91, 0xd6, 0x97, 0x6b, 0xcd, 0xef, 0xb2, 0x57, 0x25, 0x7d, 0x40, 0x6a,
    0x66,
];
const FFMPEG_MONO24_EXPECTED: &[i32] = &[
    0, 529040, 1043408, 1528852, 1971955, 2360514, 2683897, 2933344, 3102221, 3186209, 3183429,
    3094494, 2922488, 2672882, 2353370, 1973650, 1545139, 1080647, 594007, 99671, -387702, -853673,
    -1284440, -1667234, -1990689, -2245172, -2423060, -2518958, -2529859, -2455230, -2297026,
    -2059635, -1749752, -1376188, -949611, -482246, 12484, 520341, 1026686, 1516894, 1976784,
    2393024, 2753514, 3047739, 3267068, 3405007, 3457383, 3422470, 3301032, 3096306, 2813910,
    2461678, 2049438, 1588725, 1092456, 574551, 49536, -467873, -963201, -1422620, -1833356,
    -2184051, -2465092, -2668887, -2790080, -2825710, -2775290, -2640825, -2426747, -2139793,
    -1788804, -1384473, -939033, -465906, 20688, 506142, 975879, 1415780, 1812589, 2154296,
    2430486, 2632637, 2754371, 2791636, 2742825, 2608822, 2392979, 2101021, 1740878, 1322463,
    857380, 358598, -159926, -683653, -1197871, -1688125, -2140631, -2542674, -2882972, -3152002,
    -3342275, -3448548, -3467979, -3400205, -3247354, -3013983, -2706947, -2335199, -1909533,
    -1442273, -946919, -437753, 70566, 563433, 1026710, 1447137, 1812716, 2113051, 2339653,
    2486185, 2548636, 2525448, 2417550, 2228338, 1963572, 1631212, 1241188, 805110,
];
