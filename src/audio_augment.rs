//! Audio data augmentation for the classifier: own std-only
//! implementations over mono `f32` samples (nominally in `-1.0..=1.0`,
//! as produced by [`crate::audio::decode_audio`]).
//!
//! Ops: additive white Gaussian noise at a target SNR, gain in dB,
//! time stretch (WSOLA-lite overlap-add), pitch shift (resample +
//! time stretch back, so duration is preserved), and time shift
//! (delay/advance with silence fill). Every op clamps its output to
//! `-1.0..=1.0`, so augmented samples can be fed to
//! [`crate::audio::extract_features`] exactly like originals.
//!
//! [`augment_samples`] applies a deterministic random combination of
//! the ops under an [`AudioAugmentConfig`]: magnitudes are drawn
//! uniformly from the configured ranges with the crate [`Rng`], so the
//! same seed always produces the same output. This mirrors the image
//! augmentation in [`crate::augment`].
//!
//! Honest quality limits (augmentation-grade, not studio-grade):
//! - Time stretch is WSOLA-lite: Hann-windowed overlap-add with a
//!   waveform-similarity search, no phase vocoder. It preserves pitch
//!   approximately and sounds reasonable for factors in `0.5..=2.0`,
//!   but transients can smear/repeat and very periodic low tones can
//!   warble. Clips shorter than one analysis window (~25 ms) fall back
//!   to linear resampling, which does *not* preserve pitch.
//! - Pitch shift resamples by linear interpolation (with a box
//!   pre-filter when decimating) and stretches back. There is no
//!   proper anti-alias filter, so shifting up can alias high-frequency
//!   content, and formants move with the pitch (chipmunk effect).
//! - Noise is white and stationary; it does not model room/reverb or
//!   coloured background noise.

use crate::audio::MAX_SAMPLE_RATE;
use crate::error::{shape_err, Result};
use crate::rng::Rng;

/// Hard cap on input (and output) length in samples, so a stray config
/// or clip cannot allocate without bound. 16M samples is ~5.5 minutes
/// at 48 kHz / ~16 minutes at 16 kHz — far beyond a training clip.
pub const MAX_AUGMENT_SAMPLES: usize = 16 * 1024 * 1024;

/// Augmentation settings. Ranges are `(low, high)` bounds: each call
/// draws uniformly inside the range, so e.g. `gain_db_range: (-6.0,
/// 6.0)` applies a gain drawn from `-6..=6` dB.
///
/// An identity range (`(0.0, 0.0)` gain/pitch, `(1.0, 1.0)` stretch,
/// `time_shift_ms: 0.0`, `noise_snr_db: None`) disables that op.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioAugmentConfig {
    /// Add white Gaussian noise at this signal-to-noise ratio in dB
    /// (measured against the gained signal, applied last), or `None`
    /// for no noise. Must be in `-10.0..=60.0`. Lower = noisier;
    /// 20 dB is mild, 10 dB is clearly audible.
    pub noise_snr_db: Option<f32>,
    /// Gain range in dB, drawn uniformly per call. Both bounds must be
    /// in `-24.0..=24.0` with `low <= high`.
    pub gain_db_range: (f32, f32),
    /// Time-stretch factor range (`> 1.0` = longer/slower, `< 1.0` =
    /// shorter/faster), drawn uniformly per call. Both bounds must be
    /// in `0.5..=2.0` with `low <= high`.
    pub time_stretch_range: (f32, f32),
    /// Pitch-shift range in semitones (positive = higher), drawn
    /// uniformly per call. Both bounds must be in `-12.0..=12.0` with
    /// `low <= high`.
    pub pitch_semitones_range: (f32, f32),
    /// Maximum absolute time shift in milliseconds: the shift is drawn
    /// uniformly from `-time_shift_ms..=time_shift_ms` (positive =
    /// delayed, vacated samples are silence). Must be in `0.0..=5000.0`.
    pub time_shift_ms: f32,
    /// Default seed for the augmentation RNG. [`augment_samples`]
    /// takes an explicit seed parameter (so a caller can derive a
    /// per-clip seed, e.g. `config.seed + clip_index`); this field is
    /// the stored default to pass when no per-clip seed is needed.
    pub seed: u64,
}

impl Default for AudioAugmentConfig {
    /// Sensible defaults for small classification datasets: 20 dB SNR
    /// noise, +/-6 dB gain, 0.9-1.1x stretch, +/-2 semitones pitch,
    /// up to 100 ms shift.
    fn default() -> Self {
        Self {
            noise_snr_db: Some(20.0),
            gain_db_range: (-6.0, 6.0),
            time_stretch_range: (0.9, 1.1),
            pitch_semitones_range: (-2.0, 2.0),
            time_shift_ms: 100.0,
            seed: 42,
        }
    }
}

impl AudioAugmentConfig {
    /// Reject out-of-range settings instead of silently producing a
    /// degenerate or unbounded clip.
    pub fn validate(&self) -> Result<()> {
        if let Some(snr) = self.noise_snr_db {
            if !snr.is_finite() || !(-10.0..=60.0).contains(&snr) {
                return shape_err(format!(
                    "audio augment noise_snr_db {snr} out of range -10.0..=60.0"
                ));
            }
        }
        for (name, range, lo, hi) in [
            ("gain_db_range", self.gain_db_range, -24.0, 24.0),
            ("time_stretch_range", self.time_stretch_range, 0.5, 2.0),
            (
                "pitch_semitones_range",
                self.pitch_semitones_range,
                -12.0,
                12.0,
            ),
        ] {
            let (low, high) = range;
            if !low.is_finite() || !high.is_finite() || low > high || low < lo || high > hi {
                return shape_err(format!(
                    "audio augment {name} ({low}, {high}) must satisfy {lo} <= low <= high <= {hi}"
                ));
            }
        }
        if !self.time_shift_ms.is_finite() || !(0.0..=5000.0).contains(&self.time_shift_ms) {
            return shape_err(format!(
                "audio augment time_shift_ms {} out of range 0.0..=5000.0",
                self.time_shift_ms
            ));
        }
        Ok(())
    }
}

fn check_samples(samples: &[f32], op: &str) -> Result<()> {
    if samples.is_empty() {
        return shape_err(format!("audio augment {op}: empty input"));
    }
    if samples.len() > MAX_AUGMENT_SAMPLES {
        return shape_err(format!(
            "audio augment {op}: {} samples exceeds cap {MAX_AUGMENT_SAMPLES}",
            samples.len()
        ));
    }
    if let Some(i) = samples.iter().position(|s| !s.is_finite()) {
        return shape_err(format!(
            "audio augment {op}: non-finite sample at index {i}"
        ));
    }
    Ok(())
}

fn check_sample_rate(sample_rate: u32, op: &str) -> Result<()> {
    if sample_rate == 0 || sample_rate > MAX_SAMPLE_RATE {
        return shape_err(format!(
            "audio augment {op}: sample_rate {sample_rate} out of range 1..={MAX_SAMPLE_RATE}"
        ));
    }
    Ok(())
}

fn clamped(samples: Vec<f32>) -> Vec<f32> {
    samples.into_iter().map(|s| s.clamp(-1.0, 1.0)).collect()
}

/// Add white Gaussian noise at `snr_db` decibels signal-to-noise ratio
/// (signal power / noise power), drawing from `rng`. The generated
/// noise is renormalized to the exact target RMS before mixing, so the
/// measured SNR matches the request closely (the final clamp to
/// `-1.0..=1.0` can shift it slightly on near-full-scale signals).
///
/// Errors on empty/oversized/non-finite input, `snr_db` outside
/// `-20.0..=80.0`, or a silent signal (SNR is undefined with no signal
/// power to measure against).
pub fn add_noise_snr(samples: &[f32], snr_db: f32, rng: &mut Rng) -> Result<Vec<f32>> {
    check_samples(samples, "add_noise_snr")?;
    if !snr_db.is_finite() || !(-20.0..=80.0).contains(&snr_db) {
        return shape_err(format!(
            "audio augment add_noise_snr: snr_db {snr_db} out of range -20.0..=80.0"
        ));
    }
    let signal_power =
        samples.iter().map(|&s| s as f64 * s as f64).sum::<f64>() / samples.len() as f64;
    if signal_power <= 0.0 {
        return shape_err(
            "audio augment add_noise_snr: silent signal, SNR is undefined".to_string(),
        );
    }
    let noise_power = signal_power / 10f64.powf(snr_db as f64 / 10.0);
    let target_std = noise_power.sqrt();
    let noise: Vec<f32> = (0..samples.len()).map(|_| rng.normal()).collect();
    // Renormalize the drawn noise to the exact target RMS so short
    // clips do not drift from the requested SNR by sampling luck.
    let drawn_rms =
        (noise.iter().map(|&n| n as f64 * n as f64).sum::<f64>() / noise.len() as f64).sqrt();
    let scale = if drawn_rms > 0.0 {
        (target_std / drawn_rms) as f32
    } else {
        target_std as f32
    };
    Ok(clamped(
        samples
            .iter()
            .zip(&noise)
            .map(|(&s, &n)| s + n * scale)
            .collect(),
    ))
}

/// Scale amplitude by `gain_db` decibels (`10^(gain_db/20)`), clamping
/// to `-1.0..=1.0`. `0.0` is the identity. Errors on
/// empty/oversized/non-finite input or `gain_db` outside `-48.0..=48.0`.
pub fn apply_gain_db(samples: &[f32], gain_db: f32) -> Result<Vec<f32>> {
    check_samples(samples, "apply_gain_db")?;
    if !gain_db.is_finite() || !(-48.0..=48.0).contains(&gain_db) {
        return shape_err(format!(
            "audio augment apply_gain_db: gain_db {gain_db} out of range -48.0..=48.0"
        ));
    }
    let factor = 10f32.powf(gain_db / 20.0);
    Ok(clamped(samples.iter().map(|&s| s * factor).collect()))
}

/// Linear-interpolation resample by `step` input samples per output
/// sample (`step > 1` shortens/raises pitch, `step < 1` lengthens/
/// lowers pitch). When decimating (`step > 1`) each output is the box
/// average over its input span — a crude anti-alias pre-filter, not a
/// proper one. Assumes validated input and a finite positive step.
fn resample_step(samples: &[f32], step: f64) -> Vec<f32> {
    let out_len = ((samples.len() as f64 / step).round() as usize).max(1);
    if step > 1.0 {
        // Prefix sums for O(1) box averages.
        let mut prefix = Vec::with_capacity(samples.len() + 1);
        prefix.push(0.0f64);
        for &s in samples {
            prefix.push(prefix.last().unwrap() + s as f64);
        }
        (0..out_len)
            .map(|i| {
                let start = (i as f64 * step).floor() as usize;
                let end = (((i + 1) as f64 * step).ceil() as usize)
                    .min(samples.len())
                    .max(start + 1);
                ((prefix[end] - prefix[start]) / (end - start) as f64) as f32
            })
            .collect()
    } else {
        let last = samples.len() - 1;
        (0..out_len)
            .map(|i| {
                let pos = i as f64 * step;
                let i0 = (pos.floor() as usize).min(last);
                let i1 = (i0 + 1).min(last);
                let frac = (pos - i0 as f64) as f32;
                samples[i0] * (1.0 - frac) + samples[i1] * frac
            })
            .collect()
    }
}

/// WSOLA-lite time stretch. Assumes validated input, `factor` in
/// `0.5..=2.0` and `factor != 1.0`; output length is exactly
/// `round(len * factor)`.
fn wsola_stretch(samples: &[f32], sample_rate: u32, factor: f32) -> Vec<f32> {
    let out_len = ((samples.len() as f64 * factor as f64).round() as usize).max(1);
    // ~25 ms analysis window, clamped so very low/high rates still get
    // a usable window.
    let window = ((sample_rate / 40) as usize).clamp(128, 1024);
    if samples.len() < window {
        // Too short for overlap-add: linear resampling (pitch is not
        // preserved on this fallback; see module docs).
        let mut out = resample_step(samples, 1.0 / factor as f64);
        out.resize(out_len, 0.0);
        out.truncate(out_len);
        return clamped(out);
    }
    let hop = window / 4;
    let tolerance = hop;
    // Correlate over the head of the overlap region (where the new
    // frame's Hann weight rises), capped to bound the search cost.
    let corr_len = (window - hop).min(384);
    // Zero-pad so candidate frames near the end index safely.
    let mut padded = vec![0.0f32; samples.len() + window + tolerance + hop];
    padded[..samples.len()].copy_from_slice(samples);
    // Prefix sums of squares for O(1) candidate energies.
    let mut energy_prefix = Vec::with_capacity(padded.len() + 1);
    energy_prefix.push(0.0f64);
    for &s in &padded {
        energy_prefix.push(energy_prefix.last().unwrap() + s as f64 * s as f64);
    }
    let hann: Vec<f32> = (0..window)
        .map(|i| {
            let phase = 2.0 * std::f64::consts::PI * i as f64 / window as f64;
            (0.5 - 0.5 * phase.cos()) as f32
        })
        .collect();

    let mut out = vec![0.0f32; out_len + window];
    let mut weight = vec![0.0f32; out_len + window];
    let mut prev_analysis: Option<usize> = None;
    let mut frame = 0usize;
    let mut synth_pos = 0usize;
    while synth_pos < out_len {
        let nominal = (frame as f64 * hop as f64 / factor as f64).round() as i64;
        let analysis = match prev_analysis {
            None => 0,
            Some(prev) => {
                // Natural continuation of the previous frame: what the
                // overlap region would contain if playback simply
                // continued. Pick the candidate offset whose start
                // best matches it (normalized cross-correlation).
                let reference = prev + hop;
                let ref_energy = energy_prefix[reference + corr_len] - energy_prefix[reference];
                let mut best = nominal.max(0) as usize;
                let mut best_score = f64::MIN;
                for delta in -(tolerance as i64)..=(tolerance as i64) {
                    let cand = nominal + delta;
                    if cand < 0 {
                        continue;
                    }
                    let cand = cand as usize;
                    let dot: f32 = padded[reference..reference + corr_len]
                        .iter()
                        .zip(&padded[cand..cand + corr_len])
                        .map(|(&a, &b)| a * b)
                        .sum();
                    let cand_energy = energy_prefix[cand + corr_len] - energy_prefix[cand];
                    let denom = (ref_energy * cand_energy).sqrt();
                    let score = if denom > 0.0 { dot as f64 / denom } else { 0.0 };
                    if score > best_score {
                        best_score = score;
                        best = cand;
                    }
                }
                best
            }
        };
        for i in 0..window {
            out[synth_pos + i] += hann[i] * padded[analysis + i];
            weight[synth_pos + i] += hann[i];
        }
        prev_analysis = Some(analysis);
        frame += 1;
        synth_pos += hop;
    }
    let out: Vec<f32> = (0..out_len)
        .map(|i| {
            if weight[i] > 1e-4 {
                out[i] / weight[i]
            } else {
                0.0
            }
        })
        .collect();
    clamped(out)
}

/// Time-stretch by `factor` (`> 1.0` longer/slower, `< 1.0`
/// shorter/faster) with pitch approximately preserved, via WSOLA-lite
/// overlap-add (see module docs for quality limits). Output length is
/// exactly `round(len * factor)`; `1.0` is the identity (clamped).
///
/// Errors on empty/oversized/non-finite input, an invalid sample
/// rate, `factor` outside `0.5..=2.0`, or an output that would exceed
/// [`MAX_AUGMENT_SAMPLES`].
pub fn time_stretch(samples: &[f32], sample_rate: u32, factor: f32) -> Result<Vec<f32>> {
    check_samples(samples, "time_stretch")?;
    check_sample_rate(sample_rate, "time_stretch")?;
    if !factor.is_finite() || !(0.5..=2.0).contains(&factor) {
        return shape_err(format!(
            "audio augment time_stretch: factor {factor} out of range 0.5..=2.0"
        ));
    }
    let out_len = (samples.len() as f64 * factor as f64).round() as usize;
    if out_len > MAX_AUGMENT_SAMPLES {
        return shape_err(format!(
            "audio augment time_stretch: output {out_len} samples exceeds cap {MAX_AUGMENT_SAMPLES}"
        ));
    }
    if factor == 1.0 {
        return Ok(clamped(samples.to_vec()));
    }
    Ok(wsola_stretch(samples, sample_rate, factor))
}

/// Pitch-shift by `semitones` (positive = higher) while preserving
/// duration: resample by `2^(semitones/12)`, then time-stretch back by
/// the same ratio. The returned length is exactly the input length
/// (the stretched result is truncated / zero-padded by the few samples
/// of rounding drift). `0.0` is the identity (clamped). See module
/// docs for aliasing/formant limits.
///
/// Errors on empty/oversized/non-finite input, an invalid sample
/// rate, or `semitones` outside `-12.0..=12.0`.
pub fn pitch_shift(samples: &[f32], sample_rate: u32, semitones: f32) -> Result<Vec<f32>> {
    check_samples(samples, "pitch_shift")?;
    check_sample_rate(sample_rate, "pitch_shift")?;
    if !semitones.is_finite() || !(-12.0..=12.0).contains(&semitones) {
        return shape_err(format!(
            "audio augment pitch_shift: semitones {semitones} out of range -12.0..=12.0"
        ));
    }
    if semitones == 0.0 {
        return Ok(clamped(samples.to_vec()));
    }
    let ratio = 2f64.powf(semitones as f64 / 12.0);
    let resampled = resample_step(samples, ratio);
    // ratio is in 0.5..=2.0 for semitones in -12..=12, matching the
    // stretch factor cap; the intermediate length is at most 2x the
    // (already capped) input, so call the core directly.
    let mut out = wsola_stretch(&resampled, sample_rate, ratio as f32);
    out.resize(samples.len(), 0.0);
    out.truncate(samples.len());
    Ok(clamped(out))
}

/// Shift in time by `shift_ms` milliseconds (positive = delayed /
/// moved later, negative = advanced / moved earlier). Length is
/// preserved: vacated samples are silence, samples shifted past the
/// far edge are cropped. A shift at least the clip length yields
/// silence. Output is clamped to `-1.0..=1.0`.
///
/// Errors on empty/oversized/non-finite input, an invalid sample
/// rate, or `shift_ms` outside `-60000.0..=60000.0`.
pub fn time_shift(samples: &[f32], sample_rate: u32, shift_ms: f32) -> Result<Vec<f32>> {
    check_samples(samples, "time_shift")?;
    check_sample_rate(sample_rate, "time_shift")?;
    if !shift_ms.is_finite() || !(-60_000.0..=60_000.0).contains(&shift_ms) {
        return shape_err(format!(
            "audio augment time_shift: shift_ms {shift_ms} out of range -60000.0..=60000.0"
        ));
    }
    let shift = (shift_ms as f64 * sample_rate as f64 / 1000.0).round() as i64;
    let len = samples.len() as i64;
    let out: Vec<f32> = (0..len)
        .map(|i| {
            let src = i - shift;
            if (0..len).contains(&src) {
                samples[src as usize]
            } else {
                0.0
            }
        })
        .collect();
    Ok(clamped(out))
}

/// Produce one randomly augmented copy of `samples` under `config`,
/// seeded by `seed` (pass `config.seed` for the stored default, or a
/// per-clip derivation such as `config.seed + clip_index`). The same
/// `(samples, sample_rate, config, seed)` always produces the same
/// output.
///
/// Magnitudes are drawn in a fixed order — pitch, stretch, shift,
/// gain (one draw each, even for identity ranges, so toggling one op
/// does not reshuffle the others), then the noise stream — and applied
/// in that order, with noise last so its SNR is measured against the
/// final signal. Noise is skipped if the signal is silent at that
/// point (SNR undefined; [`add_noise_snr`] errors instead). Output
/// length is `round(len * drawn_stretch_factor)`; samples are clamped
/// to `-1.0..=1.0`.
///
/// Errors if the config is out of range or the input is
/// empty/oversized/non-finite or the sample rate is invalid.
pub fn augment_samples(
    samples: &[f32],
    sample_rate: u32,
    config: &AudioAugmentConfig,
    seed: u64,
) -> Result<Vec<f32>> {
    config.validate()?;
    check_samples(samples, "augment_samples")?;
    check_sample_rate(sample_rate, "augment_samples")?;

    let mut rng = Rng::new(seed);
    let semitones = rng.uniform(
        config.pitch_semitones_range.0,
        config.pitch_semitones_range.1,
    );
    let factor = rng.uniform(config.time_stretch_range.0, config.time_stretch_range.1);
    let shift_ms = rng.uniform(-config.time_shift_ms, config.time_shift_ms);
    let gain_db = rng.uniform(config.gain_db_range.0, config.gain_db_range.1);

    let mut out = samples.to_vec();
    if semitones.abs() > 1e-6 {
        out = pitch_shift(&out, sample_rate, semitones)?;
    }
    if (factor - 1.0).abs() > 1e-6 {
        out = time_stretch(&out, sample_rate, factor)?;
    }
    if shift_ms.abs() > 1e-6 {
        out = time_shift(&out, sample_rate, shift_ms)?;
    }
    if gain_db.abs() > 1e-6 {
        out = apply_gain_db(&out, gain_db)?;
    }
    if let Some(snr_db) = config.noise_snr_db {
        if out.iter().any(|&s| s != 0.0) {
            out = add_noise_snr(&out, snr_db, &mut rng)?;
        }
    }
    Ok(clamped(out))
}
