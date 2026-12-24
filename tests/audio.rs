//! Audio core: WAV decoding, FFT, log-mel features, classifier training.

use mm_ai_train_engine::audio::{
    decode_wav, extract_features, fft, AudioClassifier, FEATURE_DIM, MEL_BINS,
};

// ---------- WAV encode helper (test-only writer) ----------

fn chunk(id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(id);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        out.push(0); // word-alignment pad
    }
    out
}

fn fmt_chunk(format: u16, channels: u16, sample_rate: u32, bits: u16) -> Vec<u8> {
    let block_align = channels * (bits / 8);
    let mut payload = Vec::new();
    payload.extend_from_slice(&format.to_le_bytes());
    payload.extend_from_slice(&channels.to_le_bytes());
    payload.extend_from_slice(&sample_rate.to_le_bytes());
    payload.extend_from_slice(&(sample_rate * block_align as u32).to_le_bytes());
    payload.extend_from_slice(&block_align.to_le_bytes());
    payload.extend_from_slice(&bits.to_le_bytes());
    chunk(b"fmt ", &payload)
}

fn wav(chunks: Vec<Vec<u8>>) -> Vec<u8> {
    let body: Vec<u8> = chunks.concat();
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(4 + body.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(&body);
    out
}

fn encode_i16(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

#[test]
fn wav_16bit_stereo_downmixes_to_mono() {
    // Frames: (16384, -16384) -> 0, (32767, 32767) -> ~1, (-32768, 0) -> -0.5
    let data = encode_i16(&[16384, -16384, 32767, 32767, -32768, 0]);
    let bytes = wav(vec![fmt_chunk(1, 2, 44_100, 16), chunk(b"data", &data)]);
    let audio = decode_wav(&bytes).unwrap();
    assert_eq!(audio.sample_rate, 44_100);
    assert_eq!(audio.channels, 2);
    assert_eq!(audio.samples.len(), 3);
    assert!(audio.samples[0].abs() < 1e-6, "{:?}", audio.samples);
    assert!((audio.samples[1] - 1.0).abs() < 0.001);
    assert!((audio.samples[2] + 0.5).abs() < 1e-6);
}

#[test]
fn wav_8bit_unsigned_pcm() {
    let data = vec![0u8, 128, 255, 64];
    let bytes = wav(vec![fmt_chunk(1, 1, 8_000, 8), chunk(b"data", &data)]);
    let audio = decode_wav(&bytes).unwrap();
    assert_eq!(audio.channels, 1);
    assert!((audio.samples[0] + 1.0).abs() < 1e-6);
    assert!(audio.samples[1].abs() < 1e-6);
    assert!((audio.samples[2] - 127.0 / 128.0).abs() < 1e-6);
    assert!((audio.samples[3] + 0.5).abs() < 1e-6);
}

#[test]
fn wav_24bit_pcm_sign_extends() {
    let mut data = Vec::new();
    for v in [0i32, 4_194_304, -4_194_304, -8_388_608, 8_388_607] {
        data.extend_from_slice(&v.to_le_bytes()[..3]);
    }
    let bytes = wav(vec![fmt_chunk(1, 1, 48_000, 24), chunk(b"data", &data)]);
    let audio = decode_wav(&bytes).unwrap();
    assert!(audio.samples[0].abs() < 1e-6);
    assert!((audio.samples[1] - 0.5).abs() < 1e-6);
    assert!((audio.samples[2] + 0.5).abs() < 1e-6);
    assert!((audio.samples[3] + 1.0).abs() < 1e-6);
    assert!((audio.samples[4] - 1.0).abs() < 0.001);
}

#[test]
fn wav_32bit_int_and_float() {
    let data: Vec<u8> = [0i32, 1_073_741_824, -2_147_483_648]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let bytes = wav(vec![fmt_chunk(1, 1, 16_000, 32), chunk(b"data", &data)]);
    let audio = decode_wav(&bytes).unwrap();
    assert!(audio.samples[0].abs() < 1e-6);
    assert!((audio.samples[1] - 0.5).abs() < 1e-6);
    assert!((audio.samples[2] + 1.0).abs() < 1e-6);

    let data: Vec<u8> = [0.25f32, -0.75, 2.0, f32::NAN]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let bytes = wav(vec![fmt_chunk(3, 1, 16_000, 32), chunk(b"data", &data)]);
    let audio = decode_wav(&bytes).unwrap();
    assert!((audio.samples[0] - 0.25).abs() < 1e-6);
    assert!((audio.samples[1] + 0.75).abs() < 1e-6);
    assert!(
        (audio.samples[2] - 1.0).abs() < 1e-6,
        "float clamps to [-1,1]"
    );
    assert_eq!(audio.samples[3], 0.0, "non-finite float becomes 0");

    let data: Vec<u8> = [0.5f64, -0.125]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let bytes = wav(vec![fmt_chunk(3, 1, 16_000, 64), chunk(b"data", &data)]);
    let audio = decode_wav(&bytes).unwrap();
    assert!((audio.samples[0] - 0.5).abs() < 1e-6);
    assert!((audio.samples[1] + 0.125).abs() < 1e-6);
}

#[test]
fn wav_extra_chunks_and_extended_fmt_are_skipped() {
    // Odd-sized JUNK before fmt, LIST between fmt and data, fmt with
    // the 2 extra cbSize bytes some writers emit.
    let mut fmt_payload = Vec::new();
    fmt_payload.extend_from_slice(&1u16.to_le_bytes());
    fmt_payload.extend_from_slice(&1u16.to_le_bytes());
    fmt_payload.extend_from_slice(&16_000u32.to_le_bytes());
    fmt_payload.extend_from_slice(&32_000u32.to_le_bytes());
    fmt_payload.extend_from_slice(&2u16.to_le_bytes());
    fmt_payload.extend_from_slice(&16u16.to_le_bytes());
    fmt_payload.extend_from_slice(&0u16.to_le_bytes()); // cbSize
    let bytes = wav(vec![
        chunk(b"JUNK", &[1, 2, 3]),
        chunk(b"fmt ", &fmt_payload),
        chunk(b"LIST", b"INFOtest"),
        chunk(b"data", &encode_i16(&[8192, -8192])),
    ]);
    let audio = decode_wav(&bytes).unwrap();
    assert_eq!(audio.samples.len(), 2);
    assert!((audio.samples[0] - 0.25).abs() < 1e-6);
    assert!((audio.samples[1] + 0.25).abs() < 1e-6);
}

#[test]
fn wav_malformed_inputs_error_without_panicking() {
    let good_data = chunk(b"data", &encode_i16(&[1, 2, 3, 4]));
    let cases: Vec<Vec<u8>> = vec![
        vec![],                                                      // empty
        b"RIFF".to_vec(),                                            // truncated header
        b"NOPE1234WAVE".to_vec(),                                    // not RIFF
        b"RIFF1234AVI ".to_vec(),                                    // not WAVE
        b"RIFX1234WAVE".to_vec(),                                    // big-endian
        wav(vec![good_data.clone()]),                                // missing fmt
        wav(vec![fmt_chunk(1, 1, 16_000, 16)]),                      // missing data
        wav(vec![fmt_chunk(6, 1, 16_000, 8), good_data.clone()]),    // a-law
        wav(vec![fmt_chunk(1, 9, 16_000, 16), good_data.clone()]),   // 9 channels
        wav(vec![fmt_chunk(1, 0, 16_000, 16), good_data.clone()]),   // 0 channels
        wav(vec![fmt_chunk(1, 1, 0, 16), good_data.clone()]),        // 0 sample rate
        wav(vec![fmt_chunk(1, 1, 16_000, 12), good_data.clone()]),   // 12-bit PCM
        wav(vec![fmt_chunk(3, 1, 16_000, 16), good_data.clone()]),   // 16-bit float
        wav(vec![fmt_chunk(1, 1, 16_000, 16), chunk(b"data", &[])]), // no samples
        // data not a whole number of stereo frames
        wav(vec![
            fmt_chunk(1, 2, 16_000, 16),
            chunk(b"data", &[0, 0, 0]),
        ]),
        // duplicate data chunk
        wav(vec![
            fmt_chunk(1, 1, 16_000, 16),
            good_data.clone(),
            good_data.clone(),
        ]),
    ];
    for (i, bytes) in cases.iter().enumerate() {
        assert!(decode_wav(bytes).is_err(), "case {i} must error");
    }

    // Truncated data chunk: header declares more than the file holds.
    let mut bytes = wav(vec![fmt_chunk(1, 1, 16_000, 16), good_data]);
    bytes.truncate(bytes.len() - 3);
    assert!(decode_wav(&bytes).is_err(), "truncated data must error");

    // Absurd declared chunk size.
    let mut bytes = wav(vec![fmt_chunk(1, 1, 16_000, 16)]);
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&u32::MAX.to_le_bytes());
    bytes.extend_from_slice(&[0, 0]);
    assert!(decode_wav(&bytes).is_err(), "absurd chunk size must error");

    // Random garbage of assorted lengths must not panic.
    let mut state = 0x1234_5678u32;
    for len in [1usize, 7, 12, 20, 44, 100, 333] {
        let garbage: Vec<u8> = (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect();
        let _ = decode_wav(&garbage); // Err is fine; panic is not.
    }
}

// ---------- FFT ----------

#[test]
fn fft_matches_naive_dft() {
    let n = 16;
    let mut state = 42u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let input_re: Vec<f32> = (0..n).map(|_| next()).collect();
    let input_im: Vec<f32> = (0..n).map(|_| next()).collect();

    let (mut re, mut im) = (input_re.clone(), input_im.clone());
    fft(&mut re, &mut im).unwrap();

    for k in 0..n {
        let (mut want_re, mut want_im) = (0.0f64, 0.0f64);
        for (t, (&xr, &xi)) in input_re.iter().zip(&input_im).enumerate() {
            let angle = -2.0 * std::f64::consts::PI * (k * t) as f64 / n as f64;
            let (c, s) = (angle.cos(), angle.sin());
            want_re += xr as f64 * c - xi as f64 * s;
            want_im += xr as f64 * s + xi as f64 * c;
        }
        assert!(
            (re[k] as f64 - want_re).abs() < 1e-3,
            "bin {k} re {} vs naive {want_re}",
            re[k]
        );
        assert!(
            (im[k] as f64 - want_im).abs() < 1e-3,
            "bin {k} im {} vs naive {want_im}",
            im[k]
        );
    }

    // Impulse -> flat spectrum; bad lengths error.
    let (mut re, mut im) = (vec![1.0, 0.0, 0.0, 0.0], vec![0.0; 4]);
    fft(&mut re, &mut im).unwrap();
    assert!(re.iter().all(|v| (v - 1.0).abs() < 1e-6));
    assert!(im.iter().all(|v| v.abs() < 1e-6));
    assert!(fft(&mut [0.0; 3], &mut [0.0; 3]).is_err());
    assert!(fft(&mut [], &mut []).is_err());
    assert!(fft(&mut [0.0; 4], &mut [0.0; 2]).is_err());
}

// ---------- Features ----------

fn tone(freq: f32, sample_rate: u32, secs: f32, amp: f32, phase: f32) -> Vec<f32> {
    let n = (sample_rate as f32 * secs) as usize;
    (0..n)
        .map(|i| {
            amp * (2.0 * std::f32::consts::PI * freq * i as f32 / sample_rate as f32 + phase).sin()
        })
        .collect()
}

#[test]
fn features_fixed_dim_finite_for_silence_short_and_empty() {
    assert_eq!(FEATURE_DIM, MEL_BINS * 2);
    for (samples, sr) in [
        (vec![], 16_000),
        (vec![0.0; 16_000], 16_000), // 1s silence
        (vec![0.5; 10], 16_000),     // far shorter than one frame
        (tone(440.0, 44_100, 0.5, 0.5, 0.0), 44_100),
        (vec![f32::NAN, f32::INFINITY], 0), // non-finite + bad rate
    ] {
        let features = extract_features(&samples, sr);
        assert_eq!(features.len(), FEATURE_DIM);
        assert!(
            features.iter().all(|v| v.is_finite()),
            "features must be finite: {features:?}"
        );
    }
    // Silence: every mel mean at the log floor, zero std-dev.
    let silence = extract_features(&vec![0.0; 16_000], 16_000);
    assert!(silence[..MEL_BINS].iter().all(|v| *v < -20.0));
    assert!(silence[MEL_BINS..].iter().all(|v| v.abs() < 1e-6));
}

#[test]
fn features_distinguish_tones_and_are_rate_aware() {
    let low = extract_features(&tone(220.0, 16_000, 0.5, 0.5, 0.0), 16_000);
    let mid = extract_features(&tone(440.0, 16_000, 0.5, 0.5, 0.0), 16_000);
    let high = extract_features(&tone(880.0, 16_000, 0.5, 0.5, 0.0), 16_000);
    let dist = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>()
            .sqrt()
    };
    assert!(dist(&low, &mid) > 1.0, "220 vs 440 Hz must differ");
    assert!(dist(&mid, &high) > 1.0, "440 vs 880 Hz must differ");
    // Same 440 Hz tone at 44.1 kHz lands closer to the 16 kHz 440 Hz
    // features than to a different pitch at 16 kHz.
    let mid_44k = extract_features(&tone(440.0, 44_100, 0.5, 0.5, 0.0), 44_100);
    assert!(
        dist(&mid, &mid_44k) < dist(&mid, &high),
        "rate-aware features: 440@44.1k should resemble 440@16k"
    );
    // Peak mel bin rises with pitch.
    let peak = |f: &[f32]| {
        f[..MEL_BINS]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap()
    };
    assert!(peak(&low) < peak(&mid) && peak(&mid) < peak(&high));
}

// ---------- Classifier ----------

/// Deterministic pseudo-noise in [-1, 1] from a seed (test-only LCG).
fn noise(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn tone_dataset(per_class: usize, seed_base: u64) -> (Vec<Vec<f32>>, Vec<usize>, Vec<String>) {
    let sample_rate = 16_000;
    let freqs = [220.0f32, 440.0, 880.0];
    let classes = vec!["low".to_string(), "mid".to_string(), "high".to_string()];
    let mut features = Vec::new();
    let mut labels = Vec::new();
    for (label, &freq) in freqs.iter().enumerate() {
        for i in 0..per_class {
            let variant = seed_base + (label * 1000 + i) as u64;
            let amp = 0.35 + 0.04 * (i % 5) as f32; // 0.35..=0.51
            let phase = (variant % 628) as f32 / 100.0;
            let mut samples = tone(freq, sample_rate, 0.5, amp, phase);
            let noise_amp = 0.03 + 0.02 * (i % 4) as f32; // 0.03..=0.09
            let noise = noise(variant, samples.len());
            for (s, nz) in samples.iter_mut().zip(noise) {
                *s += noise_amp * nz;
            }
            features.push(extract_features(&samples, sample_rate));
            labels.push(label);
        }
    }
    (features, labels, classes)
}

#[test]
fn classifier_learns_synthetic_tones() {
    let (train_x, train_y, classes) = tone_dataset(12, 1);
    let (test_x, test_y, _) = tone_dataset(6, 50_000);
    let (model, report) = AudioClassifier::train_at_sample_rate(
        &train_x,
        &train_y,
        classes,
        &[64],
        150,
        0.01,
        42,
        16_000,
    )
    .unwrap();
    assert_eq!(report.epochs, 150);
    assert!(report.final_loss.is_finite() && report.final_loss < 0.5);
    assert!(report.accuracy >= 0.9, "train accuracy {}", report.accuracy);
    assert_eq!(model.classes(), ["low", "mid", "high"]);
    assert_eq!(model.input_dim(), FEATURE_DIM);
    assert_eq!(model.hidden_sizes(), [64]);
    assert_eq!(model.sample_rate(), 16_000);
    assert_eq!(model.feature_mean().len(), FEATURE_DIM);
    assert_eq!(model.feature_std().len(), FEATURE_DIM);

    let correct = test_x
        .iter()
        .zip(&test_y)
        .filter(|(row, &label)| model.predict(row) == label)
        .count();
    let accuracy = correct as f32 / test_x.len() as f32;
    assert!(accuracy >= 0.9, "held-out accuracy {accuracy}");

    let probs = model.predict_proba(&test_x[0]);
    assert_eq!(probs.len(), 3);
    assert!(probs.iter().all(|p| (0.0..=1.0).contains(p)));
    assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    // Wrong-width input: uniform, no panic; checked variant errors.
    assert_eq!(model.predict_proba(&[0.0; 3]).len(), 3);
    assert!(model.predict_proba_checked(&[0.0; 3]).is_err());

    // Weight exposure shapes: [80][64] + [64], then [64][3] + [3].
    let layers = model.layers();
    assert_eq!(layers.len(), 2);
    assert_eq!(layers[0].0.len(), FEATURE_DIM);
    assert!(layers[0].0.iter().all(|row| row.len() == 64));
    assert_eq!(layers[0].1.len(), 64);
    assert_eq!(layers[1].0.len(), 64);
    assert!(layers[1].0.iter().all(|row| row.len() == 3));
    assert_eq!(layers[1].1.len(), 3);

    // Export/import round-trip reproduces predictions.
    let rebuilt = AudioClassifier::from_parts(
        model.classes().to_vec(),
        layers.to_vec(),
        model.feature_mean().to_vec(),
        model.feature_std().to_vec(),
        model.sample_rate(),
    )
    .unwrap();
    for row in &test_x {
        let (a, b) = (model.predict_proba(row), rebuilt.predict_proba(row));
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-6, "round-trip proba {a:?} vs {b:?}");
        }
    }
}

#[test]
fn classifier_training_is_deterministic_for_a_seed() {
    let (x, y, classes) = tone_dataset(4, 7);
    let train = |seed| {
        AudioClassifier::train(&x, &y, classes.clone(), &[32], 30, 0.01, seed)
            .unwrap()
            .0
    };
    let (a, b) = (train(123), train(123));
    assert_eq!(a.layers(), b.layers(), "same seed must give same weights");
    assert_eq!(a.predict_proba(&x[0]), b.predict_proba(&x[0]));
    let c = train(124);
    assert_ne!(a.layers(), c.layers(), "different seed, different init");
}

#[test]
fn classifier_rejects_bad_training_input() {
    let classes = vec!["a".to_string(), "b".to_string()];
    let x = vec![vec![0.0; FEATURE_DIM], vec![1.0; FEATURE_DIM]];
    // Label out of range.
    assert!(AudioClassifier::train(&x, &[0, 2], classes.clone(), &[8], 5, 0.01, 1).is_err());
    // Row/label count mismatch.
    assert!(AudioClassifier::train(&x, &[0], classes.clone(), &[8], 5, 0.01, 1).is_err());
    // One class only.
    assert!(AudioClassifier::train(&x, &[0, 0], vec!["a".into()], &[8], 5, 0.01, 1).is_err());
    // Zero-width hidden layer, zero epochs, bad lr, empty data.
    assert!(AudioClassifier::train(&x, &[0, 1], classes.clone(), &[0], 5, 0.01, 1).is_err());
    assert!(AudioClassifier::train(&x, &[0, 1], classes.clone(), &[8], 0, 0.01, 1).is_err());
    assert!(AudioClassifier::train(&x, &[0, 1], classes.clone(), &[8], 5, 0.0, 1).is_err());
    assert!(AudioClassifier::train(&[], &[], classes.clone(), &[8], 5, 0.01, 1).is_err());
    // Ragged / non-finite features.
    let ragged = vec![vec![0.0; 4], vec![0.0; 5]];
    assert!(AudioClassifier::train(&ragged, &[0, 1], classes.clone(), &[8], 5, 0.01, 1).is_err());
    let nan = vec![vec![f32::NAN; 4], vec![0.0; 4]];
    assert!(AudioClassifier::train(&nan, &[0, 1], classes, &[8], 5, 0.01, 1).is_err());
    // from_parts shape validation.
    assert!(AudioClassifier::from_parts(
        vec!["a".into(), "b".into()],
        vec![(vec![vec![0.0; 3]], vec![0.0; 3])],
        vec![],
        vec![],
        0,
    )
    .is_err());
}
