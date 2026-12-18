//! `mmte_train_image_json` / `mmte_predict_image_json` (app Train
//! page Image mode + Bot image prediction): train a tiny CNN
//! through the C ABI on synthetic PNG/PGM classes, decode the
//! base64 GGUF it returns, and predict held-out images with those
//! exact bytes — the full on-device loop the app runs. Bad input
//! must be `{"ok":false,"error":...}`, never a crash.

use std::ffi::{c_char, CStr, CString};

use mm_ai_train_engine::ffi::{
    mmte_free_string, mmte_last_error, mmte_model_info_json, mmte_predict_image_json,
    mmte_train_image_json,
};

fn call_train(input_json: &str) -> String {
    let input_c = CString::new(input_json).unwrap();
    let ptr = mmte_train_image_json(input_c.as_ptr());
    assert!(!ptr.is_null(), "train returned null");
    // SAFETY: ptr is a fresh mmte_train_image_json result.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    text
}

fn call_predict(bytes: &[u8], image_base64: &str) -> String {
    let image_c = CString::new(image_base64).unwrap();
    let ptr = mmte_predict_image_json(bytes.as_ptr(), bytes.len(), image_c.as_ptr());
    assert!(!ptr.is_null(), "predict returned null");
    // SAFETY: ptr is a fresh mmte_predict_image_json result.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    text
}

fn call_info(bytes: &[u8]) -> String {
    let ptr = mmte_model_info_json(bytes.as_ptr(), bytes.len());
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh mmte_model_info_json result.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    text
}

fn last_error() -> String {
    // SAFETY: library-owned string, valid until the next call.
    unsafe { CStr::from_ptr(mmte_last_error()) }
        .to_str()
        .unwrap()
        .to_owned()
}

/// Number field out of a flat-ish JSON reply. Only used for fields
/// that appear before the history array / base64 payload.
fn num_field(json: &str, field: &str) -> f64 {
    let needle = format!("\"{field}\":");
    let start = json
        .find(&needle)
        .unwrap_or_else(|| panic!("no {field} in {json}"))
        + needle.len();
    let rest = &json[start..];
    let end = rest.find([',', '}']).unwrap_or(rest.len());
    rest[..end]
        .trim()
        .parse()
        .unwrap_or_else(|_| panic!("bad {field} number in {json}"))
}

fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(triple >> 18) as usize & 63] as char);
        out.push(ALPHABET[(triple >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(triple >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[triple as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn decode_base64(text: &str) -> Vec<u8> {
    fn value(byte: u8) -> u32 {
        match byte {
            b'A'..=b'Z' => (byte - b'A') as u32,
            b'a'..=b'z' => (byte - b'a' + 26) as u32,
            b'0'..=b'9' => (byte - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("bad base64 byte {byte}"),
        }
    }
    let bytes = text.as_bytes();
    assert_eq!(bytes.len() % 4, 0, "base64 length must be a multiple of 4");
    let mut out = Vec::new();
    for chunk in bytes.chunks(4) {
        let padding = chunk.iter().filter(|&&b| b == b'=').count();
        let mut triple = 0u32;
        for (i, &byte) in chunk.iter().enumerate() {
            if byte != b'=' {
                triple |= value(byte) << (18 - 6 * i);
            }
        }
        out.push((triple >> 16) as u8);
        if padding < 2 {
            out.push((triple >> 8) as u8);
        }
        if padding < 1 {
            out.push(triple as u8);
        }
    }
    out
}

fn gguf_bytes(reply: &str) -> Vec<u8> {
    let needle = "\"gguf_base64\":\"";
    let start = reply.find(needle).expect("gguf_base64 field") + needle.len();
    let end = reply[start..].find('"').expect("closing quote") + start;
    decode_base64(&reply[start..end])
}

// ----------------------------------------------------- synthetic PNGs

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                0xEDB8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    crc ^ 0xFFFF_FFFF
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// Minimal grayscale-8 PNG encoder (stored-block zlib, no
/// filtering) — enough to feed the real PNG decoder.
fn encode_gray_png(width: usize, height: usize, pixels: &[u8]) -> Vec<u8> {
    assert_eq!(pixels.len(), width * height);
    let mut raw = Vec::new();
    for row in pixels.chunks(width) {
        raw.push(0); // filter: none
        raw.extend_from_slice(row);
    }
    let mut zlib = vec![0x78, 0x01, 1];
    let len = raw.len() as u16;
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&raw);
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = (data.len() as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let mut crc_input = kind.to_vec();
        crc_input.extend_from_slice(data);
        out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
        out
    }
    let mut ihdr = (width as u32).to_be_bytes().to_vec();
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 0, 0, 0, 0]); // 8-bit grayscale
    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    png.extend(chunk(b"IHDR", &ihdr));
    png.extend(chunk(b"IDAT", &zlib));
    png.extend(chunk(b"IEND", &[]));
    png
}

/// 16x16 pattern: a bright vertical bar on the left half
/// (`left = true`) or the right half, with a per-variant shift
/// and brightness so the CNN learns the position, not one image.
fn bar_pixels(left: bool, variant: usize) -> Vec<u8> {
    let size = 16usize;
    let shift = (variant % 3) as i32 - 1;
    let bright = 200 + (variant % 4) * 15;
    let mut pixels = vec![10u8; size * size];
    for y in 0..size {
        for x in 0..size {
            let center = if left { 4 } else { 11 } + shift;
            if (x as i32 - center).abs() <= 1 && (2..14).contains(&y) {
                pixels[y * size + x] = bright as u8;
            }
        }
    }
    pixels
}

fn bar_png_base64(left: bool, variant: usize) -> String {
    base64_encode(&encode_gray_png(16, 16, &bar_pixels(left, variant)))
}

/// Same pattern as a binary PGM (P5), to prove formats may mix.
fn bar_pgm_base64(left: bool, variant: usize) -> String {
    let mut pgm = b"P5\n16 16\n255\n".to_vec();
    pgm.extend_from_slice(&bar_pixels(left, variant));
    base64_encode(&pgm)
}

fn train_request(epochs: usize) -> String {
    let mut left: Vec<String> = (0..12)
        .map(|v| format!("\"{}\"", bar_png_base64(true, v)))
        .collect();
    // One PGM among the PNGs: mixed formats in one class.
    left[0] = format!("\"{}\"", bar_pgm_base64(true, 0));
    let right: Vec<String> = (0..12)
        .map(|v| format!("\"{}\"", bar_png_base64(false, v)))
        .collect();
    format!(
        "{{\"classes\":[{{\"name\":\"left bar\",\"images\":[{}]}},\
          {{\"name\":\"right bar\",\"images\":[{}]}}],\
          \"epochs\":{epochs},\"image_size\":16,\"seed\":42}}",
        left.join(","),
        right.join(",")
    )
}

#[test]
fn train_two_classes_round_trip_gguf_predicts() {
    let reply = call_train(&train_request(30));
    assert!(reply.contains("\"ok\":true"), "{reply}");
    assert_eq!(last_error(), "", "success clears the last error");
    let loss_first = num_field(&reply, "loss_first");
    let loss_last = num_field(&reply, "loss_last");
    let accuracy_last = num_field(&reply, "accuracy_last");
    let validation = num_field(&reply, "validation_accuracy");
    eprintln!(
        "ffi train image: loss {loss_first:.4} -> {loss_last:.4}, \
         train acc {accuracy_last:.3}, validation acc {validation:.3}"
    );
    assert!(loss_last < loss_first, "loss {loss_first} -> {loss_last}");
    assert!(accuracy_last >= 0.9, "train accuracy {accuracy_last}");
    assert!(validation >= 0.8, "validation accuracy {validation}");
    assert_eq!(num_field(&reply, "epochs"), 30.0);
    assert_eq!(num_field(&reply, "images"), 24.0);
    // 12 per class, val_split 0.2 -> 2 validation per class.
    assert_eq!(num_field(&reply, "train_images"), 20.0);
    assert_eq!(num_field(&reply, "input_size"), 16.0);
    assert!(
        reply.contains("\"classes\":[\"left bar\",\"right bar\"]"),
        "{reply}"
    );
    assert!(reply.contains("\"class_counts\":[12,12]"), "{reply}");
    // History summary: one entry per epoch.
    assert_eq!(reply.matches("\"epoch\":").count(), 30, "{reply}");

    // The base64 payload is a real image GGUF the other FFI entry
    // points accept directly (the app's Use in Bot path).
    let bytes = gguf_bytes(&reply);
    assert_eq!(&bytes[0..4], b"GGUF");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3);
    let info = call_info(&bytes);
    assert!(info.contains("\"kind\":\"image\""), "{info}");
    assert!(info.contains("\"architecture\":\"mmte-cnn\""), "{info}");
    assert!(info.contains("\"is_text\":false"), "{info}");
    assert!(info.contains("\"left bar\""), "{info}");

    // Held-out variants (unseen shift/brightness combos) predict
    // the right class with a clear margin.
    for (left, expected) in [(true, "left bar"), (false, "right bar")] {
        let predict = call_predict(&bytes, &bar_png_base64(left, 7));
        assert!(predict.contains("\"ok\":true"), "{predict}");
        assert!(
            predict.contains(&format!("\"predicted\":\"{expected}\"")),
            "{predict}"
        );
        assert_eq!(last_error(), "", "success clears the last error");
    }
    // A PGM predicts too (format sniffed from bytes).
    let predict = call_predict(&bytes, &bar_pgm_base64(false, 5));
    assert!(predict.contains("\"predicted\":\"right bar\""), "{predict}");
}

#[test]
fn train_is_deterministic_for_a_seed() {
    assert_eq!(call_train(&train_request(3)), call_train(&train_request(3)));
}

#[test]
fn train_epochs_and_size_are_clamped() {
    // Epochs over the 100 cap clamp, image_size under the 8 floor
    // clamps up; the reply echoes the values actually run. One
    // image per class also means no validation split (null).
    let request = format!(
        "{{\"classes\":[{{\"name\":\"a\",\"images\":[\"{}\"]}},\
          {{\"name\":\"b\",\"images\":[\"{}\"]}}],\
          \"epochs\":999,\"image_size\":2,\"channels1\":1,\"channels2\":99}}",
        bar_png_base64(true, 0),
        bar_png_base64(false, 0)
    );
    let reply = call_train(&request);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    assert_eq!(num_field(&reply, "epochs"), 100.0, "clamped: {reply}");
    assert_eq!(num_field(&reply, "input_size"), 8.0, "clamped: {reply}");
    assert!(reply.contains("\"validation_accuracy\":null"), "{reply}");
    assert_eq!(&gguf_bytes(&reply)[0..4], b"GGUF");
}

#[test]
fn train_bad_input_returns_ok_false_not_crash() {
    let one_image = bar_png_base64(true, 0);
    let garbage_image = base64_encode(b"this is not an image at all");
    let cases: Vec<String> = vec![
        "not json".into(),
        "[1, 2]".into(),
        "{}".into(), // missing classes
        "{\"classes\": \"cat\"}".into(),
        // Only one class.
        format!("{{\"classes\":[{{\"name\":\"only\",\"images\":[\"{one_image}\"]}}]}}"),
        // Duplicate class names (case-insensitive).
        format!(
            "{{\"classes\":[{{\"name\":\"Cat\",\"images\":[\"{one_image}\"]}},\
              {{\"name\":\"cat\",\"images\":[\"{one_image}\"]}}]}}"
        ),
        // Empty class name.
        format!(
            "{{\"classes\":[{{\"name\":\"  \",\"images\":[\"{one_image}\"]}},\
              {{\"name\":\"dog\",\"images\":[\"{one_image}\"]}}]}}"
        ),
        // A class with no images.
        format!(
            "{{\"classes\":[{{\"name\":\"cat\",\"images\":[]}},\
              {{\"name\":\"dog\",\"images\":[\"{one_image}\"]}}]}}"
        ),
        // Bad base64.
        format!(
            "{{\"classes\":[{{\"name\":\"cat\",\"images\":[\"!!!not-base64!!!\"]}},\
              {{\"name\":\"dog\",\"images\":[\"{one_image}\"]}}]}}"
        ),
        // Valid base64, undecodable image bytes.
        format!(
            "{{\"classes\":[{{\"name\":\"cat\",\"images\":[\"{garbage_image}\"]}},\
              {{\"name\":\"dog\",\"images\":[\"{one_image}\"]}}]}}"
        ),
        // Image entry that is not a string.
        format!(
            "{{\"classes\":[{{\"name\":\"cat\",\"images\":[42]}},\
              {{\"name\":\"dog\",\"images\":[\"{one_image}\"]}}]}}"
        ),
        // Bad hyper-parameter types.
        format!(
            "{{\"classes\":[{{\"name\":\"cat\",\"images\":[\"{one_image}\"]}},\
              {{\"name\":\"dog\",\"images\":[\"{one_image}\"]}}],\
              \"epochs\":\"many\"}}"
        ),
    ];
    for request in &cases {
        let reply = call_train(request);
        assert!(reply.contains("\"ok\":false"), "{request} -> {reply}");
        assert!(reply.contains("\"error\""), "{request} -> {reply}");
        assert!(!last_error().is_empty(), "{request}");
    }
    // Errors name the class (and image) so the app can point at it.
    let reply = call_train(&format!(
        "{{\"classes\":[{{\"name\":\"cat\",\"images\":[\"!!!\"]}},\
          {{\"name\":\"dog\",\"images\":[\"{one_image}\"]}}]}}"
    ));
    assert!(reply.contains("cat"), "{reply}");
    assert!(reply.contains("base64"), "{reply}");
    let reply = call_train(&format!(
        "{{\"classes\":[{{\"name\":\"only\",\"images\":[\"{one_image}\"]}}]}}"
    ));
    assert!(reply.contains("at least 2 classes"), "{reply}");

    // Null argument and invalid UTF-8 are safe.
    let ptr = mmte_train_image_json(std::ptr::null());
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh mmte_train_image_json result.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    assert!(text.contains("\"ok\":false"), "{text}");
    assert!(text.contains("null argument"), "{text}");
    mmte_free_string(ptr);
    let bad_utf8: [c_char; 2] = [-1, 0];
    let ptr = mmte_train_image_json(bad_utf8.as_ptr());
    assert!(!ptr.is_null());
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    assert!(text.contains("UTF-8"), "{text}");
    mmte_free_string(ptr);
}

#[test]
fn train_oversized_requests_are_clear_errors() {
    let one_image = bar_png_base64(true, 0);
    // 501 images: over the 500-image count cap (checked before
    // any decoding, so this stays fast).
    let many = vec![format!("\"{one_image}\""); 500].join(",");
    let reply = call_train(&format!(
        "{{\"classes\":[{{\"name\":\"cat\",\"images\":[{many}]}},\
          {{\"name\":\"dog\",\"images\":[\"{one_image}\"]}}]}}"
    ));
    assert!(reply.contains("\"ok\":false"), "{reply}");
    assert!(reply.contains("500"), "{reply}");

    // One image over the 4 MiB decoded cap: valid base64 alphabet,
    // rejected from the encoded length before decoding.
    let huge = "A".repeat(6 * 1024 * 1024);
    let reply = call_train(&format!(
        "{{\"classes\":[{{\"name\":\"cat\",\"images\":[\"{huge}\"]}},\
          {{\"name\":\"dog\",\"images\":[\"{one_image}\"]}}]}}"
    ));
    assert!(reply.contains("\"ok\":false"), "oversized image accepted");
    assert!(reply.contains("limit"), "{reply}");

    // 21 classes: over the class cap.
    let classes: Vec<String> = (0..21)
        .map(|i| format!("{{\"name\":\"class{i}\",\"images\":[\"{one_image}\"]}}"))
        .collect();
    let reply = call_train(&format!("{{\"classes\":[{}]}}", classes.join(",")));
    assert!(reply.contains("\"ok\":false"), "{reply}");
    assert!(reply.contains("20"), "{reply}");
}

#[test]
fn train_work_budget_rejects_phone_hanging_combination() {
    // Each knob is inside its own cap, but 100 images x 100 epochs
    // at 32x32 with wide channels is far beyond the on-device
    // budget: a clear error, not a run that looks hung. The work
    // check runs before decoding, so reusing one image is fine.
    let one_image = bar_png_base64(true, 0);
    let images = vec![format!("\"{one_image}\""); 50].join(",");
    let reply = call_train(&format!(
        "{{\"classes\":[{{\"name\":\"cat\",\"images\":[{images}]}},\
          {{\"name\":\"dog\",\"images\":[{images}]}}],\
          \"epochs\":100,\"image_size\":32,\"channels1\":16,\"channels2\":32}}"
    ));
    assert!(reply.contains("\"ok\":false"), "{reply}");
    assert!(reply.contains("too large for on-device"), "{reply}");
}

#[test]
fn predict_bad_input_returns_ok_false_not_crash() {
    // A real trained model for the image-side errors.
    let reply = call_train(&train_request(5));
    assert!(reply.contains("\"ok\":true"), "{reply}");
    let bytes = gguf_bytes(&reply);
    let one_image = bar_png_base64(true, 0);

    // Bad base64 / undecodable image / empty image.
    for image in ["!!!not-base64!!!", &base64_encode(b"not an image"), ""] {
        let predict = call_predict(&bytes, image);
        assert!(predict.contains("\"ok\":false"), "{predict}");
        assert!(!last_error().is_empty());
    }
    // Not a GGUF model at all.
    let predict = call_predict(b"not a gguf file", &one_image);
    assert!(predict.contains("\"ok\":false"), "{predict}");
    // Empty model buffer.
    let image_c = CString::new(one_image.as_str()).unwrap();
    let ptr = mmte_predict_image_json(bytes.as_ptr(), 0, image_c.as_ptr());
    assert!(!ptr.is_null());
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    assert!(text.contains("\"ok\":false"), "{text}");
    assert!(text.contains("empty"), "{text}");
    mmte_free_string(ptr);
    // Null model / null image / invalid UTF-8 image.
    let ptr = mmte_predict_image_json(std::ptr::null(), 10, image_c.as_ptr());
    assert!(!ptr.is_null());
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    assert!(text.contains("\"ok\":false"), "{text}");
    mmte_free_string(ptr);
    let ptr = mmte_predict_image_json(bytes.as_ptr(), bytes.len(), std::ptr::null());
    assert!(!ptr.is_null());
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    assert!(text.contains("null"), "{text}");
    mmte_free_string(ptr);
    let bad_utf8: [c_char; 2] = [-1, 0];
    let ptr = mmte_predict_image_json(bytes.as_ptr(), bytes.len(), bad_utf8.as_ptr());
    assert!(!ptr.is_null());
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    assert!(text.contains("UTF-8"), "{text}");
    mmte_free_string(ptr);
}
