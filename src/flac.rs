//! Native FLAC decoder, implemented from scratch on std only (no
//! external crates), producing the same mono [`WavAudio`] as the WAV
//! decoder in [`crate::audio`] so the log-mel pipeline consumes either
//! format unchanged.
//!
//! ## Supported subset (honest scope)
//!
//! - Native FLAC streams only: the `fLaC` marker, a leading STREAMINFO
//!   metadata block, then frames back to back until end of input.
//!   Other metadata blocks (PADDING, APPLICATION, SEEKTABLE,
//!   VORBIS_COMMENT, CUESHEET, PICTURE, reserved types) are skipped by
//!   length, never interpreted. Ogg-encapsulated FLAC (`OggS`) and
//!   ID3-prefixed files are rejected with a clear error.
//! - Frames: blocksize codes 1..=15 (including the 8/16-bit extra
//!   forms), sample-rate codes 0..=14 (including the extra forms),
//!   sample-size codes 0/1/2/4/5/6, UTF-8-style coded frame/sample
//!   numbers (validated for shape, value unused), both blocking
//!   strategies.
//! - Channel assignments: 1..=8 independent channels plus the three
//!   stereo decorrelations (left-side, right-side, mid-side). Output
//!   is downmixed to mono by averaging, exactly like WAV.
//! - Bits per sample 4..=32 from STREAMINFO (so 8/16/24/32 all work;
//!   the side channel of a decorrelated pair is decoded at
//!   `bps + 1`, up to 33 bits). Samples are signed and normalised by
//!   `2^(bps-1)`, so full-scale negative is exactly `-1.0`.
//! - Subframes: CONSTANT, VERBATIM, FIXED (orders 0..=4) and LPC
//!   (orders 1..=32, coefficient precision 1..=15, signed shift
//!   including negative), each with optional wasted-bits-per-sample.
//! - Residuals: Rice coding with 4-bit and 5-bit parameters, any
//!   partition order, and the escape code (raw signed residuals, or
//!   all-zero residuals when the escape bits-per-sample is 0).
//! - Integrity: the frame-header CRC-8 and the whole-frame CRC-16 are
//!   both verified; a mismatch is an error, never silently decoded.
//!   The STREAMINFO MD5 is *not* verified, and there is no seeking,
//!   no partial/streaming decode and no resync — frames must follow
//!   the metadata exactly, and trailing bytes after the last frame
//!   are an error.
//! - Consistency: every frame's channel count, sample rate and bits
//!   per sample must match STREAMINFO (explicit frame-header codes
//!   that disagree are rejected), and when STREAMINFO carries a
//!   non-zero total-sample count the decoded total must match it.
//!
//! ## Caps and malformed input
//!
//! Same caps as WAV: at most [`MAX_FLAC_BYTES`] input bytes and
//! [`MAX_FLAC_FRAMES`] decoded frames (mono samples after downmix),
//! checked before the allocation they would drive (a STREAMINFO total
//! over the cap is rejected up front). Predictor/residual arithmetic
//! is done in `i128` and every reconstructed sample is range-checked
//! against its subframe bit depth, so corrupt streams produce a
//! descriptive [`Error`](crate::error::Error) — never a panic, an
//! overflow or an unbounded allocation. Rice unary quotients are
//! bounded by the input length itself.

use crate::audio::{WavAudio, MAX_CHANNELS, MAX_SAMPLE_RATE, MAX_WAV_BYTES, MAX_WAV_FRAMES};
use crate::error::{Error, Result};

/// Largest accepted FLAC input, bytes (same 256 MiB cap as WAV).
pub const MAX_FLAC_BYTES: usize = MAX_WAV_BYTES;
/// Largest accepted decoded frame count (mono samples after downmix):
/// 64M, same as WAV.
pub const MAX_FLAC_FRAMES: usize = MAX_WAV_FRAMES;

/// Decoded FLAC audio. This is the WAV decoder's output struct reused
/// verbatim (mono f32 samples, source sample rate and channel count),
/// so feature extraction and prediction need no format branch.
pub type FlacAudio = WavAudio;

/// The STREAMINFO fields this decoder acts on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlacStreamInfo {
    pub sample_rate: u32,
    /// Source channel count, 1..=8 (before downmix to mono).
    pub channels: u16,
    /// Bits per sample, 4..=32.
    pub bits_per_sample: u16,
    /// Total inter-channel samples declared by the encoder, or `None`
    /// when STREAMINFO carries 0 ("unknown"). When present, decoding
    /// verifies the stream really contains exactly this many.
    pub total_samples: Option<u64>,
}

fn flac_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::ShapeMismatch(msg.into()))
}

/// CRC-8 with polynomial x^8 + x^2 + x + 1 (0x07), initial value 0 —
/// the FLAC frame-header checksum.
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

/// CRC-16 with polynomial x^16 + x^15 + x^2 + 1 (0x8005), initial
/// value 0 — the FLAC whole-frame checksum.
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

/// MSB-first bit reader over the whole input. Every read is bounds
/// checked; running off the end is a truncation error.
struct BitReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8], byte_pos: usize) -> Self {
        Self {
            bytes,
            bit_pos: byte_pos * 8,
        }
    }

    fn byte_pos(&self) -> usize {
        self.bit_pos.div_ceil(8)
    }

    fn align_to_byte(&mut self) {
        self.bit_pos = self.byte_pos() * 8;
    }

    fn read_bit(&mut self) -> Result<u32> {
        Ok(self.read_bits(1)? as u32)
    }

    /// Read `n` (<= 36) bits as an unsigned value.
    fn read_bits(&mut self, n: u32) -> Result<u64> {
        debug_assert!(n <= 36);
        let mut value: u64 = 0;
        for _ in 0..n {
            let byte = self.bytes.get(self.bit_pos / 8).ok_or_else(|| {
                Error::ShapeMismatch("flac: unexpected end of input (truncated frame)".into())
            })?;
            let bit = (byte >> (7 - (self.bit_pos % 8))) & 1;
            value = (value << 1) | bit as u64;
            self.bit_pos += 1;
        }
        Ok(value)
    }

    /// Read `n` (1..=33) bits as a two's-complement signed value.
    fn read_signed(&mut self, n: u32) -> Result<i64> {
        debug_assert!((1..=33).contains(&n));
        let raw = self.read_bits(n)? as i64;
        if raw & (1i64 << (n - 1)) != 0 {
            Ok(raw - (1i64 << n))
        } else {
            Ok(raw)
        }
    }

    /// Read a unary code: count of zero bits before the terminating
    /// one bit (the Rice quotient). Scans whole zero bytes at a time;
    /// the count is bounded by the input length, and hitting the end
    /// of input is a truncation error.
    fn read_unary(&mut self) -> Result<u64> {
        let mut count: u64 = 0;
        loop {
            let byte = *self.bytes.get(self.bit_pos / 8).ok_or_else(|| {
                Error::ShapeMismatch("flac: unexpected end of input inside a Rice quotient".into())
            })?;
            let offset = self.bit_pos % 8;
            if offset == 0 && byte == 0 {
                count += 8;
                self.bit_pos += 8;
                continue;
            }
            // Mask off bits already consumed in this byte.
            let masked = byte & (0xFFu16 >> offset) as u8;
            if masked == 0 {
                count += (8 - offset) as u64;
                self.bit_pos += 8 - offset;
                continue;
            }
            let zeros = masked.leading_zeros() as usize - offset;
            count += zeros as u64;
            self.bit_pos += zeros + 1; // zeros plus the terminating 1
            return Ok(count);
        }
    }
}

fn parse_streaminfo(block: &[u8]) -> Result<FlacStreamInfo> {
    debug_assert_eq!(block.len(), 34);
    // Layout: min/max blocksize (2+2), min/max frame size (3+3),
    // sample rate (20 bits), channels-1 (3), bps-1 (5),
    // total samples (36), MD5 (16 bytes, not verified).
    let sample_rate =
        ((block[10] as u32) << 12) | ((block[11] as u32) << 4) | (block[12] as u32 >> 4);
    let channels = (((block[12] >> 1) & 0x07) + 1) as u16;
    let bits_per_sample = ((((block[12] & 0x01) as u16) << 4) | (block[13] as u16 >> 4)) + 1;
    let total = (((block[13] & 0x0F) as u64) << 32)
        | ((block[14] as u64) << 24)
        | ((block[15] as u64) << 16)
        | ((block[16] as u64) << 8)
        | block[17] as u64;

    if sample_rate == 0 || sample_rate > MAX_SAMPLE_RATE {
        return flac_err(format!(
            "flac: unsupported sample rate {sample_rate} in STREAMINFO \
             (must be 1..={MAX_SAMPLE_RATE})"
        ));
    }
    if channels == 0 || channels > MAX_CHANNELS {
        return flac_err(format!(
            "flac: unsupported channel count {channels} in STREAMINFO \
             (must be 1..={MAX_CHANNELS})"
        ));
    }
    if !(4..=32).contains(&bits_per_sample) {
        return flac_err(format!(
            "flac: unsupported bits per sample {bits_per_sample} in STREAMINFO (must be 4..=32)"
        ));
    }
    let total_samples = if total == 0 { None } else { Some(total) };
    if let Some(total) = total_samples {
        if total > MAX_FLAC_FRAMES as u64 {
            return flac_err(format!(
                "flac: STREAMINFO declares {total} samples, limit is {MAX_FLAC_FRAMES}"
            ));
        }
    }
    Ok(FlacStreamInfo {
        sample_rate,
        channels,
        bits_per_sample,
        total_samples,
    })
}

/// How the (up to) two subframes of a frame map to channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChannelMode {
    Independent,
    LeftSide,
    RightSide,
    MidSide,
}

struct FrameHeader {
    blocksize: usize,
    mode: ChannelMode,
    /// Number of subframes in the frame.
    subframes: usize,
}

/// Parse and validate one frame header starting at `start`, leaving
/// the reader positioned at the first subframe.
fn parse_frame_header(
    bytes: &[u8],
    start: usize,
    info: &FlacStreamInfo,
    reader: &mut BitReader<'_>,
) -> Result<FrameHeader> {
    let sync = reader.read_bits(14)?;
    if sync != 0b11_1111_1111_1110 {
        return flac_err(format!(
            "flac: bad frame sync at byte {start} (expected a frame header; \
             trailing garbage or a corrupt stream?)"
        ));
    }
    if reader.read_bit()? != 0 {
        return flac_err("flac: frame header reserved bit is set");
    }
    let _blocking_strategy = reader.read_bit()?;
    let blocksize_code = reader.read_bits(4)? as u32;
    let sample_rate_code = reader.read_bits(4)? as u32;
    let channel_code = reader.read_bits(4)? as u32;
    let sample_size_code = reader.read_bits(3)? as u32;
    if reader.read_bit()? != 0 {
        return flac_err("flac: frame header reserved bit (after sample size) is set");
    }

    // Coded frame/sample number: FLAC's extended UTF-8. The value is
    // not needed to decode, but its shape must be valid to find the
    // fields that follow.
    let first = reader.read_bits(8)? as u8;
    if first >= 0x80 {
        let leading_ones = first.leading_ones();
        if !(2..=7).contains(&leading_ones) {
            return flac_err(format!(
                "flac: invalid coded frame/sample number lead byte {first:#04x}"
            ));
        }
        for _ in 1..leading_ones {
            let cont = reader.read_bits(8)? as u8;
            if cont & 0xC0 != 0x80 {
                return flac_err(format!(
                    "flac: invalid coded frame/sample number continuation byte {cont:#04x}"
                ));
            }
        }
    }

    let blocksize = match blocksize_code {
        0 => return flac_err("flac: reserved blocksize code 0 in frame header"),
        1 => 192,
        2..=5 => 576usize << (blocksize_code - 2),
        6 => reader.read_bits(8)? as usize + 1,
        7 => reader.read_bits(16)? as usize + 1,
        _ => 256usize << (blocksize_code - 8), // 8..=15
    };
    let sample_rate = match sample_rate_code {
        0 => info.sample_rate,
        1 => 88_200,
        2 => 176_400,
        3 => 192_000,
        4 => 8_000,
        5 => 16_000,
        6 => 22_050,
        7 => 24_000,
        8 => 32_000,
        9 => 44_100,
        10 => 48_000,
        11 => 96_000,
        12 => reader.read_bits(8)? as u32 * 1_000,
        13 => reader.read_bits(16)? as u32,
        14 => reader.read_bits(16)? as u32 * 10,
        _ => return flac_err("flac: invalid sample-rate code 15 in frame header"),
    };
    let (mode, subframes) = match channel_code {
        0..=7 => (ChannelMode::Independent, channel_code as usize + 1),
        8 => (ChannelMode::LeftSide, 2),
        9 => (ChannelMode::RightSide, 2),
        10 => (ChannelMode::MidSide, 2),
        other => {
            return flac_err(format!(
                "flac: reserved channel assignment {other} in frame header"
            ))
        }
    };
    let bits_per_sample = match sample_size_code {
        0 => info.bits_per_sample,
        1 => 8,
        2 => 12,
        4 => 16,
        5 => 20,
        6 => 24,
        other => {
            return flac_err(format!(
                "flac: reserved sample-size code {other} in frame header"
            ))
        }
    };

    // Header CRC-8 covers everything from the sync code up to (not
    // including) the CRC byte itself. The header is byte-aligned
    // here by construction.
    let crc_at = reader.byte_pos();
    let stored_crc = reader.read_bits(8)? as u8;
    let computed_crc = crc8(&bytes[start..crc_at]);
    if stored_crc != computed_crc {
        return flac_err(format!(
            "flac: frame header CRC-8 mismatch at byte {start} \
             (stored {stored_crc:#04x}, computed {computed_crc:#04x})"
        ));
    }

    if subframes != info.channels as usize {
        return flac_err(format!(
            "flac: frame has {subframes} channels, STREAMINFO declares {}",
            info.channels
        ));
    }
    if sample_rate != info.sample_rate {
        return flac_err(format!(
            "flac: frame sample rate {sample_rate} does not match \
             STREAMINFO sample rate {}",
            info.sample_rate
        ));
    }
    if bits_per_sample != info.bits_per_sample {
        return flac_err(format!(
            "flac: frame bits per sample {bits_per_sample} does not match \
             STREAMINFO bits per sample {}",
            info.bits_per_sample
        ));
    }

    Ok(FrameHeader {
        blocksize,
        mode,
        subframes,
    })
}

/// Range-check a reconstructed sample against its effective bit
/// depth, converting `i128` predictor arithmetic back to `i64`.
fn check_sample(value: i128, effective_bps: u32) -> Result<i64> {
    let min = -(1i128 << (effective_bps - 1));
    let max = (1i128 << (effective_bps - 1)) - 1;
    if value < min || value > max {
        return flac_err(format!(
            "flac: reconstructed sample {value} is outside the \
             {effective_bps}-bit range [{min}, {max}] (corrupt stream)"
        ));
    }
    Ok(value as i64)
}

/// Decode the residual section of a FIXED/LPC subframe: `blocksize -
/// order` signed residuals.
fn decode_residual(
    reader: &mut BitReader<'_>,
    blocksize: usize,
    order: usize,
) -> Result<Vec<i128>> {
    if order > blocksize {
        return flac_err(format!(
            "flac: predictor order {order} exceeds blocksize {blocksize}"
        ));
    }
    let method = reader.read_bits(2)?;
    let param_bits = match method {
        0 => 4,
        1 => 5,
        other => return flac_err(format!("flac: reserved residual coding method {other}")),
    };
    let partition_order = reader.read_bits(4)? as u32;
    let partitions = 1usize << partition_order;
    if blocksize % partitions != 0 {
        return flac_err(format!(
            "flac: blocksize {blocksize} is not divisible by the \
             {partitions} residual partitions"
        ));
    }
    let partition_size = blocksize / partitions;
    if partition_size < order {
        return flac_err(format!(
            "flac: residual partition size {partition_size} is smaller \
             than predictor order {order}"
        ));
    }
    let escape = (1u64 << param_bits) - 1;
    let mut residual = Vec::with_capacity(blocksize - order);
    for partition in 0..partitions {
        let count = if partition == 0 {
            partition_size - order
        } else {
            partition_size
        };
        let param = reader.read_bits(param_bits)?;
        if param == escape {
            // Escape: raw signed residuals at a stated bit depth,
            // or all zeros when that depth is 0.
            let raw_bps = reader.read_bits(5)? as u32;
            for _ in 0..count {
                if raw_bps == 0 {
                    residual.push(0);
                } else {
                    residual.push(reader.read_signed(raw_bps)? as i128);
                }
            }
        } else {
            for _ in 0..count {
                let quotient = reader.read_unary()?;
                let remainder = if param > 0 {
                    reader.read_bits(param as u32)?
                } else {
                    0
                };
                // Quotient is bounded by the input length and param
                // by 30, so this fits comfortably in u128.
                let unsigned = ((quotient as u128) << param) | remainder as u128;
                // Zig-zag: even -> u/2, odd -> -(u+1)/2.
                let signed = if unsigned % 2 == 0 {
                    (unsigned / 2) as i128
                } else {
                    -(((unsigned + 1) / 2) as i128)
                };
                residual.push(signed);
            }
        }
    }
    debug_assert_eq!(residual.len(), blocksize - order);
    Ok(residual)
}

/// Decode one subframe of `blocksize` samples at `bps` bits
/// (including any wasted bits, which are shifted back in).
fn decode_subframe(reader: &mut BitReader<'_>, blocksize: usize, bps: u32) -> Result<Vec<i64>> {
    if reader.read_bit()? != 0 {
        return flac_err("flac: subframe padding bit is set");
    }
    let subframe_type = reader.read_bits(6)? as u32;
    let mut wasted = 0u32;
    if reader.read_bit()? != 0 {
        // Unary: wasted = (zero bits before the terminating 1) + 1.
        loop {
            wasted += 1;
            if wasted >= bps {
                return flac_err(format!(
                    "flac: wasted bits per sample {wasted} leaves no \
                     signal bits in a {bps}-bit subframe"
                ));
            }
            if reader.read_bit()? != 0 {
                break;
            }
        }
    }
    let effective_bps = bps - wasted;

    let mut samples: Vec<i64> = Vec::with_capacity(blocksize);
    match subframe_type {
        0 => {
            // CONSTANT: one sample repeated for the whole block.
            let value = reader.read_signed(effective_bps)?;
            samples.resize(blocksize, value);
        }
        1 => {
            // VERBATIM: raw signed samples.
            for _ in 0..blocksize {
                samples.push(reader.read_signed(effective_bps)?);
            }
        }
        8..=12 => {
            // FIXED predictor, order 0..=4.
            let order = (subframe_type - 8) as usize;
            for _ in 0..order {
                samples.push(reader.read_signed(effective_bps)?);
            }
            let residual = decode_residual(reader, blocksize, order)?;
            for (i, &r) in residual.iter().enumerate() {
                let n = order + i;
                let x = |back: usize| samples[n - back] as i128;
                let predicted: i128 = match order {
                    0 => 0,
                    1 => x(1),
                    2 => 2 * x(1) - x(2),
                    3 => 3 * x(1) - 3 * x(2) + x(3),
                    _ => 4 * x(1) - 6 * x(2) + 4 * x(3) - x(4),
                };
                samples.push(check_sample(predicted + r, effective_bps)?);
            }
        }
        32..=63 => {
            // LPC, order 1..=32.
            let order = (subframe_type - 31) as usize;
            for _ in 0..order {
                samples.push(reader.read_signed(effective_bps)?);
            }
            let precision_code = reader.read_bits(4)?;
            if precision_code == 0x0F {
                return flac_err("flac: invalid LPC coefficient precision code 0b1111");
            }
            let precision = precision_code as u32 + 1;
            let shift = reader.read_signed(5)?;
            let mut coefficients = Vec::with_capacity(order);
            for _ in 0..order {
                coefficients.push(reader.read_signed(precision)? as i128);
            }
            let residual = decode_residual(reader, blocksize, order)?;
            for (i, &r) in residual.iter().enumerate() {
                let n = order + i;
                let mut sum: i128 = 0;
                for (j, &coeff) in coefficients.iter().enumerate() {
                    sum += coeff * samples[n - 1 - j] as i128;
                }
                // Arithmetic shift; a negative shift shifts left.
                // |sum| <= 32 * 2^14 * 2^32 = 2^53, so shifting left
                // by up to 16 cannot overflow i128.
                let predicted = if shift >= 0 {
                    sum >> shift
                } else {
                    sum << (-shift)
                };
                samples.push(check_sample(predicted + r, effective_bps)?);
            }
        }
        other => return flac_err(format!("flac: reserved subframe type {other:#08b}")),
    }

    if wasted > 0 {
        for sample in &mut samples {
            *sample <<= wasted;
        }
    }
    Ok(samples)
}

/// Decode a native FLAC stream from memory into mono f32 samples.
///
/// See the module docs for the supported subset and caps. Malformed,
/// truncated or unsupported input is an `Err` with a descriptive
/// message — this never panics on bad input.
pub fn decode_flac(bytes: &[u8]) -> Result<FlacAudio> {
    if bytes.len() > MAX_FLAC_BYTES {
        return flac_err(format!(
            "flac: input too large ({} bytes, limit {MAX_FLAC_BYTES})",
            bytes.len()
        ));
    }
    if bytes.len() < 4 {
        return flac_err(format!(
            "flac: file too short ({} bytes, need at least the 4-byte fLaC marker)",
            bytes.len()
        ));
    }
    match &bytes[0..4] {
        b"fLaC" => {}
        b"OggS" => {
            return flac_err(
                "flac: Ogg-encapsulated FLAC is not supported (native fLaC streams only)",
            )
        }
        b"ID3\x03" | b"ID3\x04" | b"ID3\x02" => {
            return flac_err("flac: ID3-prefixed FLAC is not supported (native fLaC streams only)")
        }
        other => {
            return flac_err(format!(
                "flac: not a FLAC stream (magic {:?}, expected \"fLaC\")",
                String::from_utf8_lossy(other)
            ))
        }
    }

    // Metadata blocks: STREAMINFO first, the rest skipped by length.
    let mut pos = 4usize;
    let mut info: Option<FlacStreamInfo> = None;
    loop {
        if pos + 4 > bytes.len() {
            return flac_err("flac: truncated metadata block header");
        }
        let last = bytes[pos] & 0x80 != 0;
        let block_type = bytes[pos] & 0x7F;
        let length = ((bytes[pos + 1] as usize) << 16)
            | ((bytes[pos + 2] as usize) << 8)
            | bytes[pos + 3] as usize;
        let start = pos + 4;
        if length > bytes.len() - start {
            return flac_err(format!(
                "flac: truncated metadata block type {block_type} \
                 (declares {length} bytes, only {} remain)",
                bytes.len() - start
            ));
        }
        match (info.is_none(), block_type) {
            (true, 0) => {
                if length != 34 {
                    return flac_err(format!(
                        "flac: STREAMINFO block is {length} bytes, must be 34"
                    ));
                }
                info = Some(parse_streaminfo(&bytes[start..start + 34])?);
            }
            (true, other) => {
                return flac_err(format!(
                    "flac: first metadata block is type {other}, must be STREAMINFO (0)"
                ))
            }
            (false, 0) => return flac_err("flac: duplicate STREAMINFO block"),
            (false, 127) => return flac_err("flac: invalid metadata block type 127"),
            (false, _) => {} // Skipped by length, never interpreted.
        }
        pos = start + length;
        if last {
            break;
        }
    }
    let info = info.expect("first metadata block checked above");
    if pos >= bytes.len() {
        return flac_err("flac: stream contains metadata but no audio frames");
    }

    let bps = info.bits_per_sample as u32;
    let scale = (1u64 << (bps - 1)) as f64;
    let mut samples: Vec<f32> = Vec::new();
    if let Some(total) = info.total_samples {
        samples.reserve(total as usize);
    }

    while pos < bytes.len() {
        let frame_start = pos;
        let mut reader = BitReader::new(bytes, pos);
        let header = parse_frame_header(bytes, frame_start, &info, &mut reader)?;
        if samples.len() + header.blocksize > MAX_FLAC_FRAMES {
            return flac_err(format!(
                "flac: too many samples (over {MAX_FLAC_FRAMES} frames)"
            ));
        }

        // Subframe bit depths: the side channel of a decorrelated
        // pair carries one extra bit.
        let subframe_bps: Vec<u32> = match header.mode {
            ChannelMode::Independent => vec![bps; header.subframes],
            ChannelMode::LeftSide | ChannelMode::MidSide => vec![bps, bps + 1],
            ChannelMode::RightSide => vec![bps + 1, bps],
        };
        let mut channels: Vec<Vec<i64>> = Vec::with_capacity(header.subframes);
        for &sub_bps in &subframe_bps {
            channels.push(decode_subframe(&mut reader, header.blocksize, sub_bps)?);
        }

        // Frame footer: pad to a byte boundary, then CRC-16 over the
        // whole frame from the sync code.
        reader.align_to_byte();
        let crc_at = reader.byte_pos();
        if crc_at + 2 > bytes.len() {
            return flac_err("flac: truncated frame (missing CRC-16 footer)");
        }
        let stored_crc = ((bytes[crc_at] as u16) << 8) | bytes[crc_at + 1] as u16;
        let computed_crc = crc16(&bytes[frame_start..crc_at]);
        if stored_crc != computed_crc {
            return flac_err(format!(
                "flac: frame CRC-16 mismatch at byte {frame_start} \
                 (stored {stored_crc:#06x}, computed {computed_crc:#06x})"
            ));
        }
        pos = crc_at + 2;

        // Undo channel decorrelation and downmix to mono.
        for i in 0..header.blocksize {
            let mut sum: i128 = 0;
            match header.mode {
                ChannelMode::Independent => {
                    for channel in &channels {
                        sum += channel[i] as i128;
                    }
                }
                ChannelMode::LeftSide => {
                    let left = channels[0][i] as i128;
                    let right = left - channels[1][i] as i128;
                    check_sample(right, bps)?;
                    sum = left + right;
                }
                ChannelMode::RightSide => {
                    let right = channels[1][i] as i128;
                    let left = right + channels[0][i] as i128;
                    check_sample(left, bps)?;
                    sum = left + right;
                }
                ChannelMode::MidSide => {
                    let side = channels[1][i] as i128;
                    // The low bit of side is the parity bit lost when
                    // the encoder averaged left and right.
                    let mid = ((channels[0][i] as i128) << 1) | (side & 1);
                    let left = (mid + side) / 2;
                    let right = (mid - side) / 2;
                    check_sample(left, bps)?;
                    check_sample(right, bps)?;
                    sum = left + right;
                }
            }
            let mono = sum as f64 / info.channels as f64 / scale;
            samples.push(mono as f32);
        }
    }

    if samples.is_empty() {
        return flac_err("flac: stream contains no audio samples");
    }
    if let Some(total) = info.total_samples {
        if samples.len() as u64 != total {
            return flac_err(format!(
                "flac: STREAMINFO declares {total} samples but the \
                 stream decoded {} (truncated or corrupt)",
                samples.len()
            ));
        }
    }

    Ok(WavAudio {
        samples,
        sample_rate: info.sample_rate,
        channels: info.channels,
    })
}

/// Read a FLAC file from disk and decode it. The size cap is checked
/// from file metadata before the file is read into memory.
pub fn decode_flac_file(path: &std::path::Path) -> Result<FlacAudio> {
    let meta = std::fs::metadata(path)?;
    if meta.len() > MAX_FLAC_BYTES as u64 {
        return flac_err(format!(
            "flac: {} too large ({} bytes, limit {MAX_FLAC_BYTES})",
            path.display(),
            meta.len()
        ));
    }
    let bytes = std::fs::read(path)?;
    decode_flac(&bytes)
}
