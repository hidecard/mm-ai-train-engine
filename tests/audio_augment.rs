//! Audio augmentation tests: determinism, measured noise SNR, stretch
//! length/pitch behaviour, pitch-shift frequency movement, gain,
//! shift, invalid-input errors, and a classifier sanity check
//! (training on augmented tones generalises to clean and held-out
//! augmented tones).

use mm_ai_train_engine::audio::{extract_features, fft, AudioClassifier};
use mm_ai_train_engine::audio_augment::{
    add_noise_snr, apply_gain_db, augment_samples, pitch_shift, time_shift, time_stretch,
    AudioAugmentConfig, MAX_AUGMENT_SAMPLES,
};
use mm_ai_train_engine::rng::Rng;

const SR: u32 = 16_000;

fn tone(freq: f32, amp: f32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| amp * (2.0 * std::f32::consts::PI * freq * i as f32 / SR as f32).sin())
        .collect()
}

/// Dominant frequency via the crate FFT over the first power-of-two
/// block (Hann-windowed to keep sidelobes down).
fn dominant_freq(samples: &[f32]) -> f32 {
    let n = samples.len().next_power_of_two().min(16_384);
    let mut re = vec![0.0f32; n];
    let mut im = vec![0.0f32; n];
    for i in 0..n.min(samples.len()) {
        let phase = 2.0 * std::f32::consts::PI * i as f32 / (n - 1) as f32;
        re[i] = samples[i] * (0.5 - 0.5 * phase.cos());
    }
    fft(&mut re, &mut im).unwrap();
    let mut best_bin = 1usize;
    let mut best_mag = 0.0f32;
    for bin in 1..n / 2 {
        let mag = re[bin] * re[bin] + im[bin] * im[bin];
        if mag > best_mag {
            best_mag = mag;
            best_bin = bin;
        }
    }
    best_bin as f32 * SR as f32 / n as f32
}

fn power(samples: &[f32]) -> f64 {
    samples.iter().map(|&s| s as f64 * s as f64).sum::<f64>() / samples.len() as f64
}

/// Config with every op off; tests enable one op at a time.
fn off() -> AudioAugmentConfig {
    AudioAugmentConfig {
        noise_snr_db: None,
        gain_db_range: (0.0, 0.0),
        time_stretch_range: (1.0, 1.0),
        pitch_semitones_range: (0.0, 0.0),
        time_shift_ms: 0.0,
        seed: 42,
    }
}

#[test]
fn default_config_is_valid_and_identity_config_is_identity() {
    AudioAugmentConfig::default().validate().unwrap();
    let input = tone(440.0, 0.5, 4_000);
    let out = augment_samples(&input, SR, &off(), 7).unwrap();
    assert_eq!(out, input);
}

#[test]
fn augment_is_deterministic_per_seed() {
    let input = tone(440.0, 0.5, 16_000);
    let config = AudioAugmentConfig::default();
    let a = augment_samples(&input, SR, &config, 123).unwrap();
    let b = augment_samples(&input, SR, &config, 123).unwrap();
    assert_eq!(a, b, "same seed must reproduce exactly");
    let c = augment_samples(&input, SR, &config, 124).unwrap();
    assert_ne!(a, c, "different seed should differ");
    assert!(a.iter().all(|s| (-1.0..=1.0).contains(s)));
    // Length follows the drawn stretch factor in 0.9..=1.1.
    assert!(
        (14_400..=17_600).contains(&a.len()),
        "augmented len {}",
        a.len()
    );
}

#[test]
fn noise_snr_matches_request() {
    let input = tone(440.0, 0.5, 16_000);
    for snr_db in [10.0f32, 20.0, 30.0] {
        let out = add_noise_snr(&input, snr_db, &mut Rng::new(99)).unwrap();
        assert_eq!(out.len(), input.len());
        let noise: Vec<f32> = out.iter().zip(&input).map(|(o, i)| o - i).collect();
        let measured = 10.0 * (power(&input) / power(&noise)).log10();
        assert!(
            (measured - snr_db as f64).abs() < 1.0,
            "requested {snr_db} dB, measured {measured:.2} dB"
        );
    }
    // Deterministic for a fixed RNG seed, different across seeds.
    let a = add_noise_snr(&input, 15.0, &mut Rng::new(1)).unwrap();
    let b = add_noise_snr(&input, 15.0, &mut Rng::new(1)).unwrap();
    let c = add_noise_snr(&input, 15.0, &mut Rng::new(2)).unwrap();
    assert_eq!(a, b);
    assert_ne!(a, c);
}

#[test]
fn gain_scales_and_clamps() {
    let input = tone(440.0, 0.25, 4_000);
    let peak = |v: &[f32]| v.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    let up = apply_gain_db(&input, 6.0).unwrap();
    assert!((peak(&up) - 0.25 * 10f32.powf(6.0 / 20.0)).abs() < 0.01);
    let down = apply_gain_db(&input, -6.0).unwrap();
    assert!((peak(&down) - 0.25 * 10f32.powf(-6.0 / 20.0)).abs() < 0.01);
    assert_eq!(apply_gain_db(&input, 0.0).unwrap(), input);
    let loud = apply_gain_db(&tone(440.0, 0.9, 4_000), 24.0).unwrap();
    assert!(loud.iter().all(|s| (-1.0..=1.0).contains(s)));
    assert!((peak(&loud) - 1.0).abs() < 1e-6, "gain must clamp at 1.0");
}

#[test]
fn stretch_length_ratio_and_pitch_preserved() {
    let input = tone(440.0, 0.5, 16_000);
    for factor in [0.5f32, 0.75, 1.5, 2.0] {
        let out = time_stretch(&input, SR, factor).unwrap();
        let expected = (input.len() as f32 * factor).round() as usize;
        assert_eq!(out.len(), expected, "factor {factor}");
        assert!(out
            .iter()
            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
        let freq = dominant_freq(&out);
        assert!(
            (freq - 440.0).abs() < 25.0,
            "factor {factor}: dominant freq {freq:.1} Hz, expected ~440"
        );
    }
    assert_eq!(time_stretch(&input, SR, 1.0).unwrap(), input);
    // Short clip (< one analysis window) uses the resample fallback but
    // still honours the length ratio and stays bounded.
    let short = tone(440.0, 0.5, 100);
    let out = time_stretch(&short, SR, 1.5).unwrap();
    assert_eq!(out.len(), 150);
    assert!(out
        .iter()
        .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
}

#[test]
fn pitch_shift_preserves_duration_and_moves_frequency() {
    let input = tone(440.0, 0.5, 16_384);
    assert!((dominant_freq(&input) - 440.0).abs() < 5.0);

    let up = pitch_shift(&input, SR, 12.0).unwrap();
    assert_eq!(up.len(), input.len(), "duration must be preserved");
    let freq = dominant_freq(&up);
    assert!(
        (freq - 880.0).abs() < 30.0,
        "+12 st: {freq:.1} Hz, want ~880"
    );

    let down = pitch_shift(&input, SR, -12.0).unwrap();
    assert_eq!(down.len(), input.len());
    let freq = dominant_freq(&down);
    assert!(
        (freq - 220.0).abs() < 20.0,
        "-12 st: {freq:.1} Hz, want ~220"
    );

    let two = pitch_shift(&input, SR, 2.0).unwrap();
    assert_eq!(two.len(), input.len());
    let expected = 440.0 * 2f32.powf(2.0 / 12.0);
    let freq = dominant_freq(&two);
    assert!(
        (freq - expected).abs() < 25.0,
        "+2 st: {freq:.1} Hz, want ~{expected:.1}"
    );
    assert_eq!(pitch_shift(&input, SR, 0.0).unwrap(), input);
}

#[test]
fn time_shift_moves_impulse_and_fills_silence() {
    let mut input = vec![0.0f32; 1_000];
    input[500] = 0.8;
    // 10 ms at 16 kHz = 160 samples later.
    let delayed = time_shift(&input, SR, 10.0).unwrap();
    assert_eq!(delayed.len(), input.len());
    assert_eq!(delayed[660], 0.8);
    assert!(delayed[..660].iter().all(|&s| s == 0.0));
    // 10 ms earlier.
    let advanced = time_shift(&input, SR, -10.0).unwrap();
    assert_eq!(advanced[340], 0.8);
    assert!(advanced[341..].iter().all(|&s| s == 0.0));
    // Shift beyond the clip: silence, same length.
    let gone = time_shift(&input, SR, 1_000.0).unwrap();
    assert!(gone.iter().all(|&s| s == 0.0));
    assert_eq!(time_shift(&input, SR, 0.0).unwrap(), input);
}

#[test]
fn classifier_trained_on_augmented_tones_generalizes() {
    // The point of augmentation: a classifier trained only on
    // augmented copies (default config: noise/gain/stretch/pitch/
    // shift) still recognises clean tones and held-out augmented
    // copies drawn with unseen seeds.
    let config = AudioAugmentConfig::default();
    let tones = [tone(440.0, 0.5, 16_000), tone(880.0, 0.5, 16_000)];
    let mut features = Vec::new();
    let mut labels = Vec::new();
    for (label, base) in tones.iter().enumerate() {
        for copy in 0..12u64 {
            let augmented =
                augment_samples(base, SR, &config, 100 + label as u64 * 1000 + copy).unwrap();
            let row = extract_features(&augmented, SR);
            assert!(row.iter().all(|v| v.is_finite()));
            features.push(row);
            labels.push(label);
        }
    }
    let (classifier, report) = AudioClassifier::train_at_sample_rate(
        &features,
        &labels,
        vec!["low".to_string(), "high".to_string()],
        &[32],
        200,
        0.01,
        42,
        SR,
    )
    .unwrap();
    assert!(report.accuracy > 0.9, "train accuracy {}", report.accuracy);
    for (label, base) in tones.iter().enumerate() {
        assert_eq!(
            classifier.predict(&extract_features(base, SR)),
            label,
            "clean tone {label} misclassified"
        );
        for copy in 0..4u64 {
            let held_out =
                augment_samples(base, SR, &config, 50_000 + label as u64 * 1000 + copy).unwrap();
            assert_eq!(
                classifier.predict(&extract_features(&held_out, SR)),
                label,
                "held-out augmented copy {copy} of tone {label} misclassified"
            );
        }
    }
}

#[test]
fn invalid_inputs_are_errors() {
    let input = tone(440.0, 0.5, 1_000);
    let empty: &[f32] = &[];
    assert!(apply_gain_db(empty, 3.0).is_err());
    assert!(add_noise_snr(empty, 20.0, &mut Rng::new(1)).is_err());
    assert!(time_stretch(empty, SR, 1.5).is_err());
    assert!(pitch_shift(empty, SR, 2.0).is_err());
    assert!(time_shift(empty, SR, 10.0).is_err());
    assert!(augment_samples(empty, SR, &off(), 1).is_err());

    // Non-finite samples and bad sample rates.
    let mut bad = input.clone();
    bad[10] = f32::NAN;
    assert!(apply_gain_db(&bad, 3.0).is_err());
    assert!(time_stretch(&input, 0, 1.5).is_err());
    assert!(pitch_shift(&input, 0, 2.0).is_err());
    assert!(time_shift(&input, 0, 10.0).is_err());
    assert!(augment_samples(&input, 0, &off(), 1).is_err());

    // Out-of-range op parameters.
    assert!(apply_gain_db(&input, f32::NAN).is_err());
    assert!(apply_gain_db(&input, 100.0).is_err());
    assert!(add_noise_snr(&input, f32::NAN, &mut Rng::new(1)).is_err());
    assert!(add_noise_snr(&input, 100.0, &mut Rng::new(1)).is_err());
    assert!(time_stretch(&input, SR, 0.0).is_err());
    assert!(time_stretch(&input, SR, 3.0).is_err());
    assert!(time_stretch(&input, SR, f32::NAN).is_err());
    assert!(pitch_shift(&input, SR, 13.0).is_err());
    assert!(pitch_shift(&input, SR, -13.0).is_err());
    assert!(time_shift(&input, SR, f32::INFINITY).is_err());

    // Silence has no SNR to measure against.
    let silence = vec![0.0f32; 1_000];
    assert!(add_noise_snr(&silence, 20.0, &mut Rng::new(1)).is_err());
    // ...but augment_samples skips noise on silence instead of failing.
    let noisy = AudioAugmentConfig {
        noise_snr_db: Some(20.0),
        ..off()
    };
    assert_eq!(augment_samples(&silence, SR, &noisy, 1).unwrap(), silence);

    // Oversized input hits the cap before any processing.
    let huge = vec![0.0f32; MAX_AUGMENT_SAMPLES + 1];
    assert!(apply_gain_db(&huge, 3.0).is_err());
}

#[test]
fn invalid_configs_are_errors() {
    let input = tone(440.0, 0.5, 1_000);
    for config in [
        AudioAugmentConfig {
            noise_snr_db: Some(100.0),
            ..off()
        },
        AudioAugmentConfig {
            gain_db_range: (6.0, -6.0), // low > high
            ..off()
        },
        AudioAugmentConfig {
            gain_db_range: (-30.0, 0.0),
            ..off()
        },
        AudioAugmentConfig {
            time_stretch_range: (0.1, 1.0),
            ..off()
        },
        AudioAugmentConfig {
            time_stretch_range: (1.0, 4.0),
            ..off()
        },
        AudioAugmentConfig {
            pitch_semitones_range: (-24.0, 0.0),
            ..off()
        },
        AudioAugmentConfig {
            time_shift_ms: -1.0,
            ..off()
        },
        AudioAugmentConfig {
            time_shift_ms: f32::NAN,
            ..off()
        },
    ] {
        assert!(config.validate().is_err(), "{config:?}");
        assert!(augment_samples(&input, SR, &config, 1).is_err());
    }
}
