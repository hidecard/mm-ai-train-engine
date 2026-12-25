//! `mmte_train_audio_json` / `mmte_predict_audio_json` /
//! `mmte_train_forecast_json` / `mmte_predict_forecast_json`
//! (app Train Audio/Forecast modes + Bot audio/forecast
//! prediction) and GGUF round-trips for `mmte-audio` /
//! `mmte-forecast`: train through the C ABI on synthetic tones /
//! sine series, decode the base64 GGUF, predict with those bytes.
//! Bad input must be `{"ok":false,"error":...}`, never a crash.

use std::ffi::{CStr, CString};

use mm_ai_train_engine::checkpoint::{load_any_model, AnyModelFile};
use mm_ai_train_engine::ffi::{
    mmte_free_string, mmte_model_info_json, mmte_predict_audio_json, mmte_predict_forecast_json,
    mmte_train_audio_json, mmte_train_forecast_json,
};
use mm_ai_train_engine::gguf::{architecture, parse_gguf_bytes};

fn call(f: extern "C" fn(*const std::ffi::c_char) -> *mut std::ffi::c_char, input: &str) -> String {
    let input_c = CString::new(input).unwrap();
    let ptr = f(input_c.as_ptr());
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh FFI result string.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    text
}

fn call_info(bytes: &[u8]) -> String {
    let ptr = mmte_model_info_json(bytes.as_ptr(), bytes.len());
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh FFI result string.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    text
}

fn b64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0] as u32,
            *chunk.get(1).unwrap_or(&0) as u32,
            *chunk.get(2).unwrap_or(&0) as u32,
        ];
        let n = (b[0] << 16) | (b[1] << 8) | b[2];
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn b64_decode(text: &str) -> Vec<u8> {
    fn val(c: u8) -> u32 {
        match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => 0,
        }
    }
    let body: Vec<u8> = text.bytes().filter(|&c| c != b'=').collect();
    let mut out = Vec::new();
    let mut acc = 0u32;
    let mut bits = 0;
    for c in body {
        acc = (acc << 6) | val(c);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    out
}

fn str_field(json: &str, field: &str) -> String {
    let needle = format!("\"{field}\":\"");
    let start = json.find(&needle).unwrap() + needle.len();
    let end = json[start..].find('"').unwrap() + start;
    json[start..end].to_string()
}

fn num_field(json: &str, field: &str) -> f64 {
    let needle = format!("\"{field}\":");
    let start = json.find(&needle).unwrap() + needle.len();
    let rest = &json[start..];
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | 'e' | 'E' | '+')))
        .unwrap_or(rest.len());
    rest[..end].parse().unwrap()
}

/// 16-bit mono WAV of a sine tone.
fn tone_wav(freq: f32, phase: f32) -> Vec<u8> {
    let sample_rate = 16_000u32;
    let n = sample_rate as usize / 2;
    let mut data = Vec::with_capacity(n * 2);
    for i in 0..n {
        let t = i as f32 / sample_rate as f32;
        let v = (std::f32::consts::TAU * freq * t + phase).sin() * 0.8;
        data.extend_from_slice(&((v * i16::MAX as f32) as i16).to_le_bytes());
    }
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);
    wav
}

#[test]
fn ffi_audio_train_predict_and_info_round_trip() {
    let classes: Vec<String> = [("low", 220.0f32), ("high", 880.0)]
        .iter()
        .map(|(name, freq)| {
            let files: Vec<String> = (0..8)
                .map(|i| format!("\"{}\"", b64_encode(&tone_wav(*freq, i as f32 * 0.7))))
                .collect();
            format!(
                "{{\"name\":\"{name}\",\"files_b64\":[{}]}}",
                files.join(",")
            )
        })
        .collect();
    let input = format!(
        "{{\"classes\":[{}],\"epochs\":120,\"hidden\":[32]}}",
        classes.join(",")
    );
    let reply = call(mmte_train_audio_json, &input);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    assert!(num_field(&reply, "accuracy") >= 0.9, "{reply}");
    let gguf = b64_decode(&str_field(&reply, "gguf_b64"));
    let parsed = parse_gguf_bytes(&gguf).unwrap();
    assert_eq!(architecture(&parsed), Some("mmte-audio"));

    let info = call_info(&gguf);
    assert!(info.contains("\"kind\":\"audio\""), "{info}");
    assert!(info.contains("\"low\""), "{info}");

    let predict_input = format!(
        "{{\"gguf_b64\":\"{}\",\"wav_b64\":\"{}\"}}",
        b64_encode(&gguf),
        b64_encode(&tone_wav(880.0, 1.3))
    );
    let pred = call(mmte_predict_audio_json, &predict_input);
    assert!(pred.contains("\"ok\":true"), "{pred}");
    assert_eq!(str_field(&pred, "label"), "high", "{pred}");

    // An audio GGUF is not a forecast model: clear error.
    let wrong_kind = call(
        mmte_predict_forecast_json,
        &format!(
            "{{\"gguf_b64\":\"{}\",\"values\":[1,2,3,4]}}",
            b64_encode(&gguf)
        ),
    );
    assert!(wrong_kind.contains("\"ok\":false"), "{wrong_kind}");
    assert!(wrong_kind.contains("not a forecast"), "{wrong_kind}");

    // load_any_model sniffs the audio kind from a path too.
    let path = std::env::temp_dir().join("mmte-ffi-audio-test.gguf");
    std::fs::write(&path, &gguf).unwrap();
    match load_any_model(&path).unwrap() {
        AnyModelFile::Audio(file) => assert_eq!(file.classifier.classes(), ["low", "high"]),
        _ => panic!("audio GGUF not sniffed as audio"),
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn ffi_forecast_train_round_trip_beats_naive() {
    let series: Vec<String> = (0..480)
        .map(|i| {
            let v = 50.0 + 10.0 * (std::f32::consts::TAU * i as f32 / 24.0).sin();
            format!("{v:.4}")
        })
        .collect();
    let input = format!(
        "{{\"series\":[{}],\"window\":24,\"horizon\":6,\"epochs\":200}}",
        series.join(",")
    );
    let reply = call(mmte_train_forecast_json, &input);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    let val_mae = num_field(&reply, "val_mae");
    let naive = num_field(&reply, "naive_val_mae");
    assert!(val_mae < naive, "val {val_mae} vs naive {naive}");
    let gguf = b64_decode(&str_field(&reply, "gguf_b64"));
    let parsed = parse_gguf_bytes(&gguf).unwrap();
    assert_eq!(architecture(&parsed), Some("mmte-forecast"));
    let info = call_info(&gguf);
    assert!(info.contains("\"kind\":\"forecast\""), "{info}");
    assert!(info.contains("\"window\":24"), "{info}");
    assert!(info.contains("\"horizon\":6"), "{info}");

    // Predict from the last 24 values of the same sine series:
    // exactly `horizon` finite values near the series' range.
    let recent: Vec<String> = (456..480)
        .map(|i| {
            let v = 50.0 + 10.0 * (std::f32::consts::TAU * i as f32 / 24.0).sin();
            format!("{v:.4}")
        })
        .collect();
    let predict_input = format!(
        "{{\"gguf_b64\":\"{}\",\"values\":[{}]}}",
        b64_encode(&gguf),
        recent.join(",")
    );
    let pred = call(mmte_predict_forecast_json, &predict_input);
    assert!(pred.contains("\"ok\":true"), "{pred}");
    assert!(pred.contains("\"window\":24"), "{pred}");
    assert!(pred.contains("\"horizon\":6"), "{pred}");
    let forecast_body = pred
        .split("\"forecast\":[")
        .nth(1)
        .unwrap()
        .split(']')
        .next()
        .unwrap();
    let forecast: Vec<f64> = forecast_body
        .split(',')
        .map(|v| v.trim().parse().unwrap())
        .collect();
    assert_eq!(forecast.len(), 6, "{pred}");
    assert!(
        forecast
            .iter()
            .all(|v| v.is_finite() && (20.0..80.0).contains(v)),
        "{pred}"
    );

    // Extra older values are ignored (only the last window is
    // read), and the gguf_base64 / recent aliases work.
    let longer = format!(
        "{{\"gguf_base64\":\"{}\",\"recent\":[0,0,0,{}]}}",
        b64_encode(&gguf),
        recent.join(",")
    );
    let pred2 = call(mmte_predict_forecast_json, &longer);
    assert!(pred2.contains("\"ok\":true"), "{pred2}");
    assert_eq!(
        pred2
            .split("\"forecast\":[")
            .nth(1)
            .unwrap()
            .split(']')
            .next(),
        Some(forecast_body),
        "extra older values changed the forecast: {pred2} vs {pred}"
    );

    // Too few values, non-finite/missing values, missing model.
    for input in [
        format!(
            "{{\"gguf_b64\":\"{}\",\"values\":[1,2,3]}}",
            b64_encode(&gguf)
        ),
        format!(
            "{{\"gguf_b64\":\"{}\",\"values\":[{}]}}",
            b64_encode(&gguf),
            vec!["1e999"; 24].join(",")
        ),
        format!("{{\"gguf_b64\":\"{}\"}}", b64_encode(&gguf)),
        format!("{{\"values\":[{}]}}", recent.join(",")),
        "{\"gguf_b64\":\"not-base64!\",\"values\":[1,2,3]}".to_string(),
    ] {
        let reply = call(mmte_predict_forecast_json, &input);
        assert!(reply.contains("\"ok\":false"), "{reply}");
    }
    let too_few = call(
        mmte_predict_forecast_json,
        &format!(
            "{{\"gguf_b64\":\"{}\",\"values\":[1,2,3]}}",
            b64_encode(&gguf)
        ),
    );
    assert!(too_few.contains("at least 24"), "{too_few}");
}

#[test]
fn ffi_audio_forecast_bad_input_is_error_json() {
    for (f, input) in [
        (mmte_train_audio_json as extern "C" fn(_) -> _, "{}"),
        (mmte_train_audio_json, "{\"classes\":[]}"),
        (mmte_predict_audio_json, "{}"),
        (mmte_train_forecast_json, "{\"series\":[1,2]}"),
        (mmte_train_forecast_json, "not json"),
        (mmte_predict_forecast_json, "{}"),
        (
            mmte_predict_forecast_json,
            "{\"gguf_b64\":\"AAAA\",\"values\":[]}",
        ),
        (mmte_predict_forecast_json, "not json"),
    ] {
        let reply = call(f, input);
        assert!(reply.contains("\"ok\":false"), "{reply}");
    }
    // Null input is an error string, not a crash.
    let ptr = mmte_predict_forecast_json(std::ptr::null());
    assert!(!ptr.is_null());
    // SAFETY: fresh FFI result.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    assert!(text.contains("\"ok\":false"), "{text}");
    let ptr = mmte_train_audio_json(std::ptr::null());
    assert!(!ptr.is_null());
    // SAFETY: fresh FFI result.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    assert!(text.contains("\"ok\":false"), "{text}");
}
