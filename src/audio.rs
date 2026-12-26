//! Audio classification: own WAV decoder, own FFT, log-mel features and
//! an MLP classifier head. Std only, no external crates, like the rest of
//! the engine.
//!
//! Pipeline:
//!
//! ```text
//! WAV bytes --decode_wav--> mono f32 samples
//!           --extract_features--> [f32; FEATURE_DIM]  (log-mel mean+std)
//!           --AudioClassifier--> class probabilities
//! ```
//!
//! ## WAV support ([`decode_wav`])
//!
//! RIFF/WAVE, little-endian. PCM integer 8/16/24/32-bit and IEEE float
//! 32/64-bit, 1..=8 channels downmixed to mono by averaging, `fmt `
//! chunks of 16/18/40 bytes (including WAVE_FORMAT_EXTENSIBLE with a PCM
//! or float SubFormat), unknown chunks (`LIST`, `fact`, `bext`, `JUNK`,
//! ...) skipped including their odd-size pad byte, `data` before `fmt `
//! tolerated. Compressed formats (ADPCM, a-law, MP3-in-WAV, ...),
//! big-endian RIFX and RF64 are rejected with a clear error, never a
//! panic. Decoded samples are normalised to roughly `[-1, 1]`: integer
//! formats are scaled by their full-scale value, float samples are
//! clamped to `[-1, 1]`, and non-finite float samples become `0.0`.
//!
//! Caps, in the same spirit as the 64M-pixel cap in `image`/`png`/`jpeg`:
//! at most [`MAX_WAV_BYTES`] input bytes and [`MAX_WAV_FRAMES`] frames
//! (mono samples after downmix), so a tiny corrupt header cannot demand
//! unbounded allocation.
//!
//! ## Features ([`extract_features`])
//!
//! Sample-rate aware, no resampling: a ~25 ms frame every ~10 ms
//! ([`FRAME_MS`] / [`HOP_MS`], scaled by the actual sample rate), Hann
//! window, zero-padded to the next power of two, own iterative radix-2
//! FFT ([`fft`]), power spectrum through a [`MEL_BINS`]-bin triangular
//! mel filterbank from [`MEL_FMIN_HZ`] to Nyquist (HTK mel scale,
//! Slaney-style area normalisation), natural log of each bin energy
//! (floored, so silence is finite). The per-frame log-mel vectors are
//! aggregated as mean + population standard deviation over time, giving
//! a fixed [`FEATURE_DIM`] = 80 vector for any clip length. Very short
//! (or empty) audio is zero-padded to a single frame. For very long
//! audio the hop is scaled up so at most [`MAX_FEATURE_FRAMES`] frames
//! are analysed, spread over the whole clip.
//!
//! Because frame/hop/filterbank all scale with the sample rate, the
//! same sound recorded at e.g. 16 kHz and 44.1 kHz lands in (nearly)
//! the same mel bins; no resampler is needed. The training sample rate
//! is still stored on the classifier ([`AudioClassifier::sample_rate`])
//! so exporters can record what the model was trained on.
//!
//! ## Classifier ([`AudioClassifier`])
//!
//! An [`crate::nn::Mlp`] (ReLU hidden layers, linear logits) trained
//! with AdamW + softmax cross-entropy through the existing
//! [`crate::data`]/[`crate::train`] machinery — deterministic for a
//! fixed seed. Input features are standardised with the training set's
//! per-dimension mean/std, stored on the model
//! ([`AudioClassifier::feature_mean`] / [`AudioClassifier::feature_std`])
//! and applied inside `predict_proba`; an exporter (e.g. GGUF) must
//! store those two vectors alongside the weights, or the exported model
//! will see unstandardised features.
//!
//! Weight exposure for export: [`AudioClassifier::layers`] returns, per
//! layer, `(weight, bias)` where `weight` is row-major `[in][out]`
//! (`weight[i][j]` connects input `i` to output `j`, i.e.
//! `y[j] = sum_i x[i] * weight[i][j] + bias[j]`, then ReLU on every
//! layer except the last). [`AudioClassifier::from_parts`] rebuilds a
//! classifier from exactly those parts (GGUF/checkpoint import).

use crate::data::{DataLoader, Dataset};
use crate::error::{Error, Result};
use crate::nn::{Activation, Mlp};
use crate::optim::AdamW;
use crate::rng::Rng;
use crate::train::train_epoch_classification;

/// Number of mel filterbank bins per frame.
pub const MEL_BINS: usize = 40;
/// Fixed feature-vector length: mel mean (40) + mel std-dev (40).
pub const FEATURE_DIM: usize = MEL_BINS * 2;
/// Lowest mel filterbank frequency, Hz.
pub const MEL_FMIN_HZ: f32 = 20.0;
/// Analysis frame length, milliseconds (scaled by sample rate).
pub const FRAME_MS: u32 = 25;
/// Hop between analysis frames, milliseconds (scaled by sample rate).
pub const HOP_MS: u32 = 10;
/// Most frames analysed per clip; the hop grows beyond this so the
/// frames still span the whole clip (see module docs).
pub const MAX_FEATURE_FRAMES: usize = 20_000;
/// Largest accepted WAV input, bytes (256 MiB).
pub const MAX_WAV_BYTES: usize = 256 * 1024 * 1024;
/// Largest accepted frame count (mono samples after downmix): 64M,
/// matching the 64M-pixel image cap. ~22 minutes at 48 kHz.
pub const MAX_WAV_FRAMES: usize = 64 * 1024 * 1024;
/// Most channels accepted (downmixed to mono).
pub const MAX_CHANNELS: u16 = 8;
/// Highest accepted sample rate, Hz.
pub const MAX_SAMPLE_RATE: u32 = 768_000;

fn audio_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::ShapeMismatch(msg.into()))
}

/// Decoded WAV audio: mono f32 samples in roughly `[-1, 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct WavAudio {
    /// Mono samples (multi-channel input is averaged down to mono).
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    /// Channel count of the source file (before downmix).
    pub channels: u16,
}

impl WavAudio {
    /// Clip length in seconds (`0.0` if the sample rate is 0, which
    /// [`decode_wav`] never produces).
    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.samples.len() as f64 / self.sample_rate as f64
        }
    }
}

fn read_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Parsed `fmt ` chunk.
struct Fmt {
    /// 1 = PCM integer, 3 = IEEE float (extensible already resolved).
    format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
}

fn parse_fmt(chunk: &[u8]) -> Result<Fmt> {
    if chunk.len() < 16 {
        return audio_err(format!(
            "wav: fmt chunk too short ({} bytes, need at least 16)",
            chunk.len()
        ));
    }
    let mut format = read_u16(chunk, 0);
    let channels = read_u16(chunk, 2);
    let sample_rate = read_u32(chunk, 4);
    let block_align = read_u16(chunk, 12);
    let bits_per_sample = read_u16(chunk, 14);

    if format == 0xFFFE {
        // WAVE_FORMAT_EXTENSIBLE: the real format is the first two
        // bytes of the SubFormat GUID at offset 24.
        if chunk.len() < 40 {
            return audio_err(format!(
                "wav: extensible fmt chunk too short ({} bytes, need 40)",
                chunk.len()
            ));
        }
        format = read_u16(chunk, 24);
    }
    match format {
        1 | 3 => {}
        other => {
            return audio_err(format!(
                "wav: unsupported audio format {other} (only PCM=1 and IEEE float=3; \
                 compressed WAV is not supported)"
            ))
        }
    }
    if channels == 0 || channels > MAX_CHANNELS {
        return audio_err(format!(
            "wav: unsupported channel count {channels} (must be 1..={MAX_CHANNELS})"
        ));
    }
    if sample_rate == 0 || sample_rate > MAX_SAMPLE_RATE {
        return audio_err(format!(
            "wav: unsupported sample rate {sample_rate} (must be 1..={MAX_SAMPLE_RATE})"
        ));
    }
    let supported_bits: &[u16] = if format == 1 {
        &[8, 16, 24, 32]
    } else {
        &[32, 64]
    };
    if !supported_bits.contains(&bits_per_sample) {
        return audio_err(format!(
            "wav: unsupported bits per sample {bits_per_sample} for format {format} \
             (supported: {supported_bits:?})"
        ));
    }
    let frame_bytes = channels as usize * (bits_per_sample as usize / 8);
    if block_align != 0 && block_align as usize != frame_bytes {
        return audio_err(format!(
            "wav: block_align {block_align} does not match {channels} channels x \
             {bits_per_sample} bits ({frame_bytes} bytes per frame)"
        ));
    }
    Ok(Fmt {
        format,
        channels,
        sample_rate,
        bits_per_sample,
    })
}

/// One sample value (already downmixed/clamped) from raw little-endian
/// bytes. `raw.len()` is exactly `bits_per_sample / 8`.
fn convert_sample(fmt: &Fmt, raw: &[u8]) -> f64 {
    match (fmt.format, fmt.bits_per_sample) {
        (1, 8) => (raw[0] as f64 - 128.0) / 128.0,
        (1, 16) => i16::from_le_bytes([raw[0], raw[1]]) as f64 / 32768.0,
        (1, 24) => {
            let v = (raw[0] as i32) | ((raw[1] as i32) << 8) | ((raw[2] as i32) << 16);
            // Sign-extend from bit 23.
            let v = if v & 0x0080_0000 != 0 {
                v - 0x0100_0000
            } else {
                v
            };
            v as f64 / 8_388_608.0
        }
        (1, 32) => i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as f64 / 2_147_483_648.0,
        (3, 32) => {
            let v = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as f64;
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        }
        (3, 64) => {
            let v = f64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]);
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        }
        // parse_fmt rejects every other combination before we get here.
        _ => 0.0,
    }
}

/// Decode a WAV file from memory into mono f32 samples.
///
/// See the module docs for supported formats and caps. Malformed,
/// truncated or unsupported input is an `Err` with a descriptive
/// message — this never panics on bad input.
pub fn decode_wav(bytes: &[u8]) -> Result<WavAudio> {
    if bytes.len() > MAX_WAV_BYTES {
        return audio_err(format!(
            "wav: input too large ({} bytes, limit {MAX_WAV_BYTES})",
            bytes.len()
        ));
    }
    if bytes.len() < 12 {
        return audio_err(format!(
            "wav: file too short ({} bytes, need at least a 12-byte RIFF header)",
            bytes.len()
        ));
    }
    match &bytes[0..4] {
        b"RIFF" => {}
        b"RIFX" => return audio_err("wav: big-endian RIFX is not supported"),
        b"RF64" => return audio_err("wav: RF64 is not supported"),
        other => {
            return audio_err(format!(
                "wav: not a RIFF file (magic {:?})",
                String::from_utf8_lossy(other)
            ))
        }
    }
    if &bytes[8..12] != b"WAVE" {
        return audio_err(format!(
            "wav: RIFF form type is {:?}, expected \"WAVE\"",
            String::from_utf8_lossy(&bytes[8..12])
        ));
    }
    // The RIFF size field is deliberately ignored: writers in the wild
    // leave it 0 or 0xFFFFFFFF for streamed files. Chunk sizes are
    // checked against the actual input instead.

    let mut fmt: Option<Fmt> = None;
    let mut data: Option<&[u8]> = None;
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = read_u32(bytes, pos + 4) as usize;
        let start = pos + 8;
        if size > bytes.len() - start {
            return audio_err(format!(
                "wav: truncated {:?} chunk (declares {size} bytes, only {} remain)",
                String::from_utf8_lossy(id),
                bytes.len() - start
            ));
        }
        let chunk = &bytes[start..start + size];
        match id {
            b"fmt " => {
                if fmt.is_some() {
                    return audio_err("wav: duplicate fmt chunk");
                }
                fmt = Some(parse_fmt(chunk)?);
            }
            b"data" => {
                if data.is_some() {
                    return audio_err("wav: duplicate data chunk");
                }
                data = Some(chunk);
            }
            _ => {} // Unknown chunk (LIST/fact/bext/JUNK/...): skip.
        }
        // Chunks are word-aligned: odd sizes carry one pad byte.
        pos = start + size + (size & 1);
    }

    let fmt = match fmt {
        Some(fmt) => fmt,
        None => return audio_err("wav: missing fmt chunk"),
    };
    let data = match data {
        Some(data) => data,
        None => return audio_err("wav: missing data chunk"),
    };

    let bytes_per_sample = fmt.bits_per_sample as usize / 8;
    let frame_bytes = fmt.channels as usize * bytes_per_sample;
    if data.len() % frame_bytes != 0 {
        return audio_err(format!(
            "wav: data chunk ({} bytes) is not a whole number of {frame_bytes}-byte frames",
            data.len()
        ));
    }
    let frames = data.len() / frame_bytes;
    if frames == 0 {
        return audio_err("wav: data chunk contains no audio samples");
    }
    if frames > MAX_WAV_FRAMES {
        return audio_err(format!(
            "wav: too many samples ({frames} frames, limit {MAX_WAV_FRAMES})"
        ));
    }

    let channels = fmt.channels as usize;
    let mut samples = Vec::with_capacity(frames);
    for frame in 0..frames {
        let base = frame * frame_bytes;
        let mut sum = 0.0f64;
        for ch in 0..channels {
            let at = base + ch * bytes_per_sample;
            sum += convert_sample(&fmt, &data[at..at + bytes_per_sample]);
        }
        samples.push((sum / channels as f64) as f32);
    }

    Ok(WavAudio {
        samples,
        sample_rate: fmt.sample_rate,
        channels: fmt.channels,
    })
}

/// Read a WAV file from disk and decode it. The size cap is checked
/// from file metadata before the file is read into memory.
pub fn decode_wav_file(path: &std::path::Path) -> Result<WavAudio> {
    let meta = std::fs::metadata(path)?;
    if meta.len() > MAX_WAV_BYTES as u64 {
        return audio_err(format!(
            "wav: {} too large ({} bytes, limit {MAX_WAV_BYTES})",
            path.display(),
            meta.len()
        ));
    }
    let bytes = std::fs::read(path)?;
    decode_wav(&bytes)
}

/// Decode WAV or FLAC audio from memory, dispatching on the magic
/// bytes (`RIFF`/`RIFX`/`RF64` -> [`decode_wav`], `fLaC` ->
/// [`crate::flac::decode_flac`]). Both return the same [`WavAudio`]
/// mono struct, so callers need no format branch.
pub fn decode_audio(bytes: &[u8]) -> Result<WavAudio> {
    if bytes.len() < 4 {
        return audio_err(format!(
            "audio: file too short ({} bytes, need at least a 4-byte magic)",
            bytes.len()
        ));
    }
    match &bytes[0..4] {
        b"fLaC" => crate::flac::decode_flac(bytes),
        b"RIFF" | b"RIFX" | b"RF64" => decode_wav(bytes),
        other => audio_err(format!(
            "audio: unsupported format (magic {:?}); only WAV and FLAC are supported",
            String::from_utf8_lossy(other)
        )),
    }
}

/// Read a WAV or FLAC file from disk and decode it, dispatching on
/// the magic bytes rather than the extension (so `.flac` training
/// files and prediction inputs work wherever `.wav` did). The size
/// cap is checked from file metadata before reading.
pub fn decode_audio_file(path: &std::path::Path) -> Result<WavAudio> {
    let meta = std::fs::metadata(path)?;
    if meta.len() > MAX_WAV_BYTES as u64 {
        return audio_err(format!(
            "audio: {} too large ({} bytes, limit {MAX_WAV_BYTES})",
            path.display(),
            meta.len()
        ));
    }
    let bytes = std::fs::read(path)?;
    decode_audio(&bytes)
}

/// In-place iterative radix-2 FFT (decimation in time, bit-reversal
/// permutation), implemented from scratch.
///
/// `re`/`im` are the real/imaginary parts; on return they hold the
/// DFT `X[k] = sum_n x[n] * exp(-2*pi*i*k*n/N)`. Length must be a
/// non-zero power of two and both slices the same length.
pub fn fft(re: &mut [f32], im: &mut [f32]) -> Result<()> {
    let n = re.len();
    if n == 0 || !n.is_power_of_two() {
        return audio_err(format!("fft: length {n} is not a non-zero power of two"));
    }
    if im.len() != n {
        return audio_err(format!(
            "fft: real length {n} != imaginary length {}",
            im.len()
        ));
    }
    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    // Butterfly stages.
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let angle = -2.0 * std::f64::consts::PI / len as f64;
        let (wlen_re, wlen_im) = (angle.cos() as f32, angle.sin() as f32);
        for start in (0..n).step_by(len) {
            let (mut w_re, mut w_im) = (1.0f32, 0.0f32);
            for k in 0..half {
                let (a, b) = (start + k, start + k + half);
                let t_re = w_re * re[b] - w_im * im[b];
                let t_im = w_re * im[b] + w_im * re[b];
                re[b] = re[a] - t_re;
                im[b] = im[a] - t_im;
                re[a] += t_re;
                im[a] += t_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
        }
        len <<= 1;
    }
    Ok(())
}

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10f64.powf(mel / 2595.0) - 1.0)
}

/// Sparse triangular mel filterbank: per mel bin, `(first_fft_bin,
/// weights)` over consecutive FFT bins `0..=fft_size/2`.
fn mel_filterbank(sample_rate: u32, fft_size: usize) -> Vec<(usize, Vec<f32>)> {
    let nyquist = sample_rate as f64 / 2.0;
    let fmin = (MEL_FMIN_HZ as f64).min(nyquist * 0.5);
    let mel_min = hz_to_mel(fmin);
    let mel_max = hz_to_mel(nyquist);
    // MEL_BINS + 2 edge/centre points, evenly spaced in mel.
    let points: Vec<f64> = (0..MEL_BINS + 2)
        .map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * i as f64 / (MEL_BINS + 1) as f64))
        .collect();
    let bin_hz = sample_rate as f64 / fft_size as f64;
    let max_bin = fft_size / 2;
    let mut filters = Vec::with_capacity(MEL_BINS);
    for m in 0..MEL_BINS {
        let (left, centre, right) = (points[m], points[m + 1], points[m + 2]);
        // Slaney-style area normalisation so wide high-frequency
        // filters do not dominate narrow low-frequency ones.
        let norm = 2.0 / (right - left).max(1e-9);
        let first = ((left / bin_hz).floor() as usize).min(max_bin);
        let last = ((right / bin_hz).ceil() as usize).min(max_bin);
        let mut weights = Vec::with_capacity(last + 1 - first);
        for bin in first..=last {
            let hz = bin as f64 * bin_hz;
            let w = if hz <= centre {
                (hz - left) / (centre - left).max(1e-9)
            } else {
                (right - hz) / (right - centre).max(1e-9)
            };
            weights.push((w.clamp(0.0, 1.0) * norm) as f32);
        }
        filters.push((first, weights));
    }
    filters
}

/// Extract the fixed-length log-mel feature vector for mono samples.
///
/// Always returns exactly [`FEATURE_DIM`] finite values: silence and
/// empty/short input are zero-padded, non-finite samples are treated
/// as 0. `sample_rate` 0 falls back to 16 kHz and rates outside
/// 1..=192 kHz are clamped for the analysis geometry (the frame/hop/
/// filterbank scale with the rate; see module docs).
pub fn extract_features(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    let sr = if sample_rate == 0 {
        16_000
    } else {
        sample_rate.clamp(1_000, 192_000)
    };
    let frame_len = ((sr as u64 * FRAME_MS as u64) / 1000).max(16) as usize;
    let mut hop = ((sr as u64 * HOP_MS as u64) / 1000).max(1) as usize;
    // Cap the frame count on very long clips by widening the hop, so
    // the analysed frames still span the whole clip.
    if samples.len() > frame_len {
        let frames = (samples.len() - frame_len) / hop + 1;
        if frames > MAX_FEATURE_FRAMES {
            hop *= frames.div_ceil(MAX_FEATURE_FRAMES);
        }
    }
    let fft_size = frame_len.next_power_of_two();
    let filters = mel_filterbank(sr, fft_size);

    // Hann window.
    let window: Vec<f32> = (0..frame_len)
        .map(|i| {
            let phase = 2.0 * std::f64::consts::PI * i as f64 / (frame_len - 1).max(1) as f64;
            (0.5 - 0.5 * phase.cos()) as f32
        })
        .collect();

    // Welford online mean/variance: exact zero variance for constant
    // (e.g. silent) input, unlike sum-of-squares cancellation.
    let mut mean = vec![0.0f64; MEL_BINS];
    let mut m2 = vec![0.0f64; MEL_BINS];
    let mut frame_count = 0usize;
    let mut re = vec![0.0f32; fft_size];
    let mut im = vec![0.0f32; fft_size];

    let mut start = 0usize;
    loop {
        for v in re.iter_mut().chain(im.iter_mut()) {
            *v = 0.0;
        }
        for i in 0..frame_len {
            let sample = samples.get(start + i).copied().unwrap_or(0.0);
            let sample = if sample.is_finite() { sample } else { 0.0 };
            re[i] = sample * window[i];
        }
        // fft_size is a power of two and re/im match, so this cannot
        // fail; ignore the Result rather than unwrap on principle.
        let _ = fft(&mut re, &mut im);
        // Power spectrum, scaled by fft_size so levels are roughly
        // independent of the analysis size.
        let power: Vec<f64> = (0..=fft_size / 2)
            .map(|k| (re[k] as f64 * re[k] as f64 + im[k] as f64 * im[k] as f64) / fft_size as f64)
            .collect();
        for (m, (first, weights)) in filters.iter().enumerate() {
            let mut energy = 0.0f64;
            for (offset, &w) in weights.iter().enumerate() {
                energy += power[first + offset] * w as f64;
            }
            // Floor keeps silence finite: ln(1e-10) ~= -23.03.
            let log_energy = (energy + 1e-10).ln();
            let count = (frame_count + 1) as f64;
            let delta = log_energy - mean[m];
            mean[m] += delta / count;
            m2[m] += delta * (log_energy - mean[m]);
        }
        frame_count += 1;
        if start + frame_len >= samples.len() {
            break;
        }
        start += hop;
    }

    let n = frame_count as f64;
    let mut features = Vec::with_capacity(FEATURE_DIM);
    for m in 0..MEL_BINS {
        features.push(mean[m] as f32);
    }
    for m in 0..MEL_BINS {
        features.push((m2[m] / n).max(0.0).sqrt() as f32);
    }
    features
}

/// Outcome of [`AudioClassifier::train`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainReport {
    /// Mean softmax cross-entropy over the final epoch.
    pub final_loss: f64,
    /// Training-set accuracy after the final epoch, `0.0..=1.0`.
    pub accuracy: f32,
    /// Epochs actually run.
    pub epochs: usize,
}

/// Log-mel MLP audio classifier. See module docs for the feature
/// pipeline, standardisation and weight layout.
#[derive(Debug, Clone)]
pub struct AudioClassifier {
    model: Mlp,
    classes: Vec<String>,
    /// Cached `(weight [in][out], bias)` per layer, kept in sync with
    /// `model` so [`AudioClassifier::layers`] can lend it out.
    layers: Vec<(Vec<Vec<f32>>, Vec<f32>)>,
    feature_mean: Vec<f32>,
    feature_std: Vec<f32>,
    /// Sample rate the training audio was recorded at; 0 = unknown.
    sample_rate: u32,
}

impl AudioClassifier {
    /// Train on pre-extracted feature rows (normally [`FEATURE_DIM`]
    /// wide, from [`extract_features`]; any consistent width works).
    ///
    /// `hidden` lists hidden layer widths (`&[]` = linear softmax
    /// regression, e.g. `&[64]` or `&[128, 64]`). Training is AdamW +
    /// softmax cross-entropy, batch size 32, seeded shuffling —
    /// deterministic for a fixed `seed`. Features are standardised
    /// with the training mean/std (stored on the model).
    pub fn train(
        features: &[Vec<f32>],
        labels: &[usize],
        classes: Vec<String>,
        hidden: &[usize],
        epochs: usize,
        lr: f32,
        seed: u64,
    ) -> Result<(Self, TrainReport)> {
        Self::train_inner(features, labels, classes, hidden, epochs, lr, seed, 0)
    }

    /// [`AudioClassifier::train`], also recording the sample rate the
    /// training audio was recorded at (export metadata; feature
    /// extraction itself is sample-rate aware, so no resampling is
    /// implied). Prefer this when the rate is known.
    #[allow(clippy::too_many_arguments)]
    pub fn train_at_sample_rate(
        features: &[Vec<f32>],
        labels: &[usize],
        classes: Vec<String>,
        hidden: &[usize],
        epochs: usize,
        lr: f32,
        seed: u64,
        sample_rate: u32,
    ) -> Result<(Self, TrainReport)> {
        Self::train_inner(
            features,
            labels,
            classes,
            hidden,
            epochs,
            lr,
            seed,
            sample_rate,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn train_inner(
        features: &[Vec<f32>],
        labels: &[usize],
        classes: Vec<String>,
        hidden: &[usize],
        epochs: usize,
        lr: f32,
        seed: u64,
        sample_rate: u32,
    ) -> Result<(Self, TrainReport)> {
        if classes.len() < 2 {
            return audio_err(format!(
                "audio classifier: need at least 2 classes, got {}",
                classes.len()
            ));
        }
        if features.is_empty() {
            return audio_err("audio classifier: no training samples");
        }
        if features.len() != labels.len() {
            return audio_err(format!(
                "audio classifier: {} feature rows but {} labels",
                features.len(),
                labels.len()
            ));
        }
        let input_dim = features[0].len();
        if input_dim == 0 {
            return audio_err("audio classifier: feature rows are empty");
        }
        if features.iter().any(|row| row.len() != input_dim) {
            return audio_err(format!(
                "audio classifier: ragged feature rows, expected width {input_dim}"
            ));
        }
        if features
            .iter()
            .any(|row| row.iter().any(|v| !v.is_finite()))
        {
            return audio_err("audio classifier: feature rows contain non-finite values");
        }
        if let Some(&label) = labels.iter().find(|&&label| label >= classes.len()) {
            return Err(Error::InvalidLabel {
                label,
                num_classes: classes.len(),
            });
        }
        if hidden.contains(&0) {
            return audio_err(format!(
                "audio classifier: hidden layer widths must be non-zero: {hidden:?}"
            ));
        }
        if epochs == 0 {
            return audio_err("audio classifier: epochs must be at least 1");
        }
        if !lr.is_finite() || lr <= 0.0 || lr > 10.0 {
            return audio_err(format!(
                "audio classifier: learning rate must be finite and in (0, 10], got {lr}"
            ));
        }

        // Per-dimension standardisation statistics.
        let n = features.len() as f64;
        let mut feature_mean = vec![0.0f32; input_dim];
        let mut feature_std = vec![1.0f32; input_dim];
        for d in 0..input_dim {
            let mean = features.iter().map(|row| row[d] as f64).sum::<f64>() / n;
            let variance = features
                .iter()
                .map(|row| (row[d] as f64 - mean).powi(2))
                .sum::<f64>()
                / n;
            feature_mean[d] = mean as f32;
            // Floor: a near-constant dimension must not amplify noise.
            feature_std[d] = (variance.sqrt() as f32).max(1e-4);
        }
        let standardised: Vec<Vec<f32>> = features
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(d, &v)| (v - feature_mean[d]) / feature_std[d])
                    .collect()
            })
            .collect();

        let mut sizes = vec![input_dim];
        sizes.extend_from_slice(hidden);
        sizes.push(classes.len());
        let mut rng = Rng::new(seed);
        let mut model = Mlp::new(&sizes, Activation::Relu, &mut rng)?;
        let dataset = Dataset::classification(standardised, labels.to_vec())?;
        let mut loader = DataLoader::new(dataset, 32, true, seed ^ 0xA0D1_05EE_D5EED)?;
        let mut optimizer = AdamW::new(lr).with_weight_decay(0.0001);
        let mut final_loss = f64::NAN;
        for _ in 0..epochs {
            final_loss = train_epoch_classification(&mut model, &mut loader, &mut optimizer)?;
        }

        let mut classifier = Self {
            layers: layers_from_model(&model),
            model,
            classes,
            feature_mean,
            feature_std,
            sample_rate,
        };
        let correct = features
            .iter()
            .zip(labels)
            .filter(|(row, &label)| classifier.predict(row) == label)
            .count();
        let report = TrainReport {
            final_loss,
            accuracy: correct as f32 / features.len() as f32,
            epochs,
        };
        // Keep the cache honest if predict ever mutates (it does not).
        classifier.layers = layers_from_model(&classifier.model);
        Ok((classifier, report))
    }

    /// Rebuild a classifier from exported parts (GGUF/checkpoint
    /// import): the exact inverse of [`AudioClassifier::layers`] +
    /// [`AudioClassifier::feature_mean`] / [`AudioClassifier::feature_std`].
    ///
    /// `layers` is `(weight, bias)` per layer with `weight` row-major
    /// `[in][out]`; consecutive layers must chain, and the last
    /// layer's output width must equal `classes.len()`. Empty
    /// `feature_mean`/`feature_std` mean "no standardisation"
    /// (zeros/ones); otherwise they must match the input width and
    /// std entries must be positive. All values must be finite.
    pub fn from_parts(
        classes: Vec<String>,
        layers: Vec<(Vec<Vec<f32>>, Vec<f32>)>,
        feature_mean: Vec<f32>,
        feature_std: Vec<f32>,
        sample_rate: u32,
    ) -> Result<Self> {
        if classes.len() < 2 {
            return audio_err(format!(
                "audio classifier: need at least 2 classes, got {}",
                classes.len()
            ));
        }
        if layers.is_empty() {
            return audio_err("audio classifier: no layers");
        }
        let mut sizes = Vec::with_capacity(layers.len() + 1);
        for (index, (weight, bias)) in layers.iter().enumerate() {
            if weight.is_empty() || bias.is_empty() {
                return audio_err(format!(
                    "audio classifier: layer {index} has empty weight or bias"
                ));
            }
            if weight.iter().any(|row| row.len() != bias.len()) {
                return audio_err(format!(
                    "audio classifier: layer {index} weight rows must all be {} wide (bias width)",
                    bias.len()
                ));
            }
            if weight
                .iter()
                .flatten()
                .chain(bias.iter())
                .any(|v| !v.is_finite())
            {
                return audio_err(format!(
                    "audio classifier: layer {index} contains non-finite values"
                ));
            }
            if index == 0 {
                sizes.push(weight.len());
            } else if *sizes.last().unwrap() != weight.len() {
                return audio_err(format!(
                    "audio classifier: layer {index} expects {} inputs, previous layer outputs {}",
                    weight.len(),
                    sizes.last().unwrap()
                ));
            }
            sizes.push(bias.len());
        }
        if *sizes.last().unwrap() != classes.len() {
            return audio_err(format!(
                "audio classifier: output width {} != {} classes",
                sizes.last().unwrap(),
                classes.len()
            ));
        }
        let input_dim = sizes[0];
        let feature_mean = if feature_mean.is_empty() {
            vec![0.0; input_dim]
        } else if feature_mean.len() == input_dim && feature_mean.iter().all(|v| v.is_finite()) {
            feature_mean
        } else {
            return audio_err(format!(
                "audio classifier: feature_mean must be empty or {input_dim} finite values"
            ));
        };
        let feature_std = if feature_std.is_empty() {
            vec![1.0; input_dim]
        } else if feature_std.len() == input_dim
            && feature_std.iter().all(|v| v.is_finite() && *v > 0.0)
        {
            feature_std
        } else {
            return audio_err(format!(
                "audio classifier: feature_std must be empty or {input_dim} positive finite values"
            ));
        };

        let mut model = Mlp::new(&sizes, Activation::Relu, &mut Rng::new(0))?;
        for (layer, (weight, bias)) in layers.iter().enumerate() {
            let params = model.params_mut();
            let (head, tail) = params.split_at_mut(layer * 2 + 1);
            let weight_param = &mut head[layer * 2];
            let bias_param = &mut tail[0];
            for (i, row) in weight.iter().enumerate() {
                let out = row.len();
                weight_param.data[i * out..(i + 1) * out].copy_from_slice(row);
            }
            bias_param.data.copy_from_slice(bias);
        }
        Ok(Self {
            model,
            classes,
            layers,
            feature_mean,
            feature_std,
            sample_rate,
        })
    }

    /// Class names, in label order.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    pub fn num_classes(&self) -> usize {
        self.classes.len()
    }

    /// Feature width the model expects (normally [`FEATURE_DIM`]).
    pub fn input_dim(&self) -> usize {
        self.model.input_dim()
    }

    /// Hidden layer widths (`[]` = linear model).
    pub fn hidden_sizes(&self) -> Vec<usize> {
        let sizes = self.model.sizes();
        sizes[1..sizes.len() - 1].to_vec()
    }

    /// Hidden activation name, for export metadata. Always `"relu"`.
    pub fn activation_name(&self) -> &'static str {
        self.model.activation().name()
    }

    /// Sample rate the training audio was recorded at; 0 = unknown.
    /// Feature extraction is sample-rate aware, so this is metadata,
    /// not a resampling requirement.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn set_sample_rate(&mut self, sample_rate: u32) {
        self.sample_rate = sample_rate;
    }

    /// Per-dimension feature mean subtracted before the MLP.
    /// Exporters must store this with the weights.
    pub fn feature_mean(&self) -> &[f32] {
        &self.feature_mean
    }

    /// Per-dimension feature std-dev divided out before the MLP.
    /// Exporters must store this with the weights.
    pub fn feature_std(&self) -> &[f32] {
        &self.feature_std
    }

    /// `(weight, bias)` per layer, `weight` row-major `[in][out]`:
    /// `y[j] = sum_i x[i] * weight[i][j] + bias[j]`, ReLU after every
    /// layer except the last. `x` here is the *standardised* feature
    /// vector (see [`AudioClassifier::feature_mean`]).
    pub fn layers(&self) -> &[(Vec<Vec<f32>>, Vec<f32>)] {
        &self.layers
    }

    /// The underlying MLP, for exporters that prefer flat params
    /// (`params()[2*i]` = layer `i` weight `[in, out]` row-major,
    /// `params()[2*i+1]` = its bias).
    pub fn mlp(&self) -> &Mlp {
        &self.model
    }

    /// Class probabilities for one feature row. Standardisation is
    /// applied internally. A row of the wrong width (or containing
    /// non-finite values) yields uniform probabilities instead of
    /// panicking; use [`AudioClassifier::predict_proba_checked`] to
    /// surface that as an error.
    pub fn predict_proba(&self, features: &[f32]) -> Vec<f32> {
        match self.predict_proba_checked(features) {
            Ok(probs) => probs,
            Err(_) => vec![1.0 / self.classes.len() as f32; self.classes.len()],
        }
    }

    /// [`AudioClassifier::predict_proba`] with input validation.
    pub fn predict_proba_checked(&self, features: &[f32]) -> Result<Vec<f32>> {
        if features.len() != self.input_dim() {
            return audio_err(format!(
                "audio classifier: expected {} features, got {}",
                self.input_dim(),
                features.len()
            ));
        }
        if features.iter().any(|v| !v.is_finite()) {
            return audio_err("audio classifier: features contain non-finite values");
        }
        let standardised: Vec<f32> = features
            .iter()
            .enumerate()
            .map(|(d, &v)| (v - self.feature_mean[d]) / self.feature_std[d])
            .collect();
        let logits = self.model.predict(&standardised, 1)?;
        Ok(softmax(&logits))
    }

    /// Most likely class index for one feature row (0 on bad input,
    /// matching [`AudioClassifier::predict_proba`]'s uniform fallback).
    pub fn predict(&self, features: &[f32]) -> usize {
        let probs = self.predict_proba(features);
        probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(index, _)| index)
            .unwrap_or(0)
    }

    /// Class probabilities for decoded audio: extract features at the
    /// clip's own sample rate, then predict.
    pub fn predict_wav(&self, audio: &WavAudio) -> Vec<f32> {
        self.predict_proba(&extract_features(&audio.samples, audio.sample_rate))
    }
}

fn layers_from_model(model: &Mlp) -> Vec<(Vec<Vec<f32>>, Vec<f32>)> {
    model
        .layers()
        .iter()
        .map(|layer| {
            let weight = &model.params()[layer.weight_idx];
            let bias = &model.params()[layer.bias_idx];
            let rows = (0..layer.in_features)
                .map(|i| weight.data[i * layer.out_features..(i + 1) * layer.out_features].to_vec())
                .collect();
            (rows, bias.data.clone())
        })
        .collect()
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max).exp()).collect();
    let total: f32 = exps.iter().sum();
    if total > 0.0 && total.is_finite() {
        exps.iter().map(|&v| v / total).collect()
    } else {
        vec![1.0 / logits.len() as f32; logits.len()]
    }
}
