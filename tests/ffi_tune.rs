//! `mmte_tune_json` + multivariate forecast FFI (v1.6 app contracts):
//! tune round-trip (best/trials/GGUF/model_json), forecast train with
//! rows+columns+target echo, predict with rows, model_info columns,
//! and legacy univariate byte-compat (no columns/target keys).
//! Bad input must be `{"ok":false,"error":...}`, never a crash.

use std::ffi::{CStr, CString};

use mm_ai_train_engine::ffi::{
    mmte_free_string, mmte_model_info_json, mmte_predict_forecast_json, mmte_train_forecast_json,
    mmte_tune_json,
};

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

/// Extract a `"key":"value"` string field (no escaped quotes inside).
fn str_field<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\":\"");
    let start = json.find(&needle)? + needle.len();
    let end = json[start..].find('"')? + start;
    Some(&json[start..end])
}

fn sample_csv_json() -> String {
    let mut csv = String::from("x1,x2,label\\n");
    for i in 0..30 {
        let jitter = (i % 5) as f32 * 0.1;
        csv.push_str(&format!("{},{},cat\\n", -2.0 + jitter, -2.0 - jitter));
        csv.push_str(&format!("{},{},dog\\n", 2.0 - jitter, 2.0 + jitter));
    }
    csv
}

#[test]
fn ffi_tune_random_round_trip() {
    let request = format!(
        "{{\"csv\":\"{}\",\"label\":\"label\",\"search\":\"random\",\"trials\":4,\"seed\":42}}",
        sample_csv_json()
    );
    let reply = call(mmte_tune_json, &request);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    assert!(reply.contains("\"best\":{\"lr\":"), "{reply}");
    assert!(reply.contains("\"val_metric\":"), "{reply}");
    assert_eq!(reply.matches("\"val_metric\"").count(), 5, "{reply}"); // best + 4 trials
    let gguf_b64 = str_field(&reply, "model_gguf_base64").expect("gguf field");
    let gguf = b64_decode(gguf_b64);
    assert_eq!(&gguf[..4], b"GGUF");
    assert!(reply.contains("\"model_json\":\"{"), "{reply}");
    let info = call_info(&gguf);
    assert!(info.contains("\"kind\":\"mlp\""), "{info}");
}

#[test]
fn ffi_tune_grid_and_bad_input() {
    let request = format!(
        "{{\"csv\":\"{}\",\"label\":\"label\",\"search\":\"grid\",\"trials\":12,\"seed\":7}}",
        sample_csv_json()
    );
    let reply = call(mmte_tune_json, &request);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    // Grid product 3 lrs x 2 widths x 1 epoch count = 6 trials + best.
    assert_eq!(reply.matches("\"val_metric\"").count(), 7, "{reply}");

    for bad in [
        "{\"csv\":\"x,label\\n1,a\",\"label\":\"nope\"}",
        "{\"csv\":\"\",\"label\":\"label\"}",
        "{\"label\":\"label\"}",
        "not json",
    ] {
        let reply = call(mmte_tune_json, bad);
        assert!(reply.contains("\"ok\":false"), "{bad} -> {reply}");
    }
}

fn multi_rows_json(n: usize) -> String {
    let rows: Vec<String> = (0..n)
        .map(|i| format!("[{},{}]", 10 + (i % 7), 20 + (i % 5)))
        .collect();
    format!("[{}]", rows.join(","))
}

#[test]
fn ffi_forecast_multivariate_train_predict_info() {
    let request = format!(
        "{{\"rows\":{},\"columns\":[\"sales\",\"temp\"],\"target\":\"sales\",\
         \"window\":8,\"horizon\":3,\"epochs\":20,\"model\":\"mlp\"}}",
        multi_rows_json(80)
    );
    let reply = call(mmte_train_forecast_json, &request);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    assert!(
        reply.contains("\"columns\":[\"sales\",\"temp\"],\"target\":\"sales\""),
        "{reply}"
    );
    let gguf = b64_decode(str_field(&reply, "gguf_b64").expect("gguf_b64"));
    assert_eq!(&gguf[..4], b"GGUF");

    let info = call_info(&gguf);
    assert!(info.contains("\"kind\":\"forecast\""), "{info}");
    assert!(
        info.contains("\"columns\":[\"sales\",\"temp\"],\"target\":\"sales\""),
        "{info}"
    );

    let predict = format!(
        "{{\"gguf_b64\":\"{}\",\"rows\":{}}}",
        b64_encode(&gguf),
        multi_rows_json(10)
    );
    let reply = call(mmte_predict_forecast_json, &predict);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    assert!(reply.contains("\"window\":8,\"horizon\":3"), "{reply}");
    assert!(
        reply.contains("\"columns\":[\"sales\",\"temp\"],\"target\":\"sales\""),
        "{reply}"
    );

    // Flat values against a multivariate model: clear error.
    let predict = format!(
        "{{\"gguf_b64\":\"{}\",\"values\":[1,2,3,4,5,6,7,8]}}",
        b64_encode(&gguf)
    );
    let reply = call(mmte_predict_forecast_json, &predict);
    assert!(reply.contains("\"ok\":false"), "{reply}");
    assert!(reply.contains("multivariate"), "{reply}");
}

#[test]
fn ffi_forecast_legacy_univariate_unchanged_and_named_echo() {
    let series: Vec<String> = (0..80).map(|i| format!("{}", 10 + (i % 7))).collect();
    let series = series.join(",");
    // Legacy shape: no columns/target anywhere in the reply.
    let request = format!(
        "{{\"series\":[{series}],\"window\":8,\"horizon\":3,\"epochs\":20,\"model\":\"mlp\"}}"
    );
    let reply = call(mmte_train_forecast_json, &request);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    assert!(!reply.contains("\"columns\""), "{reply}");
    assert!(!reply.contains("\"target\""), "{reply}");
    let gguf = b64_decode(str_field(&reply, "gguf_b64").expect("gguf_b64"));
    let info = call_info(&gguf);
    assert!(!info.contains("\"columns\""), "{info}");
    let predict = format!(
        "{{\"gguf_b64\":\"{}\",\"values\":[10,11,12,13,14,15,16,10]}}",
        b64_encode(&gguf)
    );
    let reply = call(mmte_predict_forecast_json, &predict);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    assert!(!reply.contains("\"columns\""), "{reply}");

    // Named single column: echoed in the train reply.
    let request = format!(
        "{{\"series\":[{series}],\"columns\":[\"sales\"],\"target\":\"sales\",\
         \"window\":8,\"horizon\":3,\"epochs\":5,\"model\":\"mlp\"}}"
    );
    let reply = call(mmte_train_forecast_json, &request);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    assert!(
        reply.contains("\"columns\":[\"sales\"],\"target\":\"sales\""),
        "{reply}"
    );

    // Several columns with a flat series must not silently train.
    let request = format!(
        "{{\"series\":[{series}],\"columns\":[\"sales\",\"temp\"],\"target\":\"sales\",\
         \"window\":8,\"horizon\":3,\"epochs\":5,\"model\":\"mlp\"}}"
    );
    let reply = call(mmte_train_forecast_json, &request);
    assert!(reply.contains("\"ok\":false"), "{reply}");
}
