//! Malformed-input robustness harness (stability audit for v1.0).
//!
//! Every parser that consumes untrusted bytes is fed deterministic
//! corruptions of a valid sample — truncations at (nearly) every length,
//! single-byte flips, and seeded pseudo-random multi-byte mutations —
//! and must return `Ok`/`Err`, never panic, hang, or allocate without
//! bound. A second group of tests pins the specific denial-of-service
//! shapes found by the audit (declared counts/dimensions far larger
//! than the file, exponential BPE merges, deeply nested JSON/PDF/SQL,
//! aliased GGUF tensors, duplicate SQLite cells, ...): each must be a
//! clear error, fast.
//!
//! The mutation loops only assert "it returned"; the regression tests
//! assert the error. Valid-input behaviour is covered by the other
//! test files and must not change.

use std::path::PathBuf;

use mm_ai_train_engine::checkpoint::{
    load_any_model, load_image_model, load_model, load_params, load_text_model, parse_model_json,
    save_image_model, save_model, save_params, save_text_model, ImageModelFile, ModelFile,
    TextModelFile,
};
use mm_ai_train_engine::cnn::{Cnn, CnnConfig};
use mm_ai_train_engine::formats::{
    classification_from_csv_str, classification_from_jsonl_str, regression_from_csv_str,
    regression_from_jsonl_str, text_documents_from_jsonl_str,
};
use mm_ai_train_engine::gguf::{
    image_from_gguf, mlp_from_gguf, parse_gguf_bytes, text_from_gguf, write_gguf_bytes, MetaValue,
};
use mm_ai_train_engine::gpt::{Gpt, GptConfig};
use mm_ai_train_engine::image::parse_image;
use mm_ai_train_engine::inflate::{inflate, unzlib};
use mm_ai_train_engine::jpeg::decode_jpeg;
use mm_ai_train_engine::nn::{Activation, Mlp, Param};
use mm_ai_train_engine::onnx::{export_mlp_onnx, parse_onnx_model};
use mm_ai_train_engine::pdf::extract_text;
use mm_ai_train_engine::png::parse_png;
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::sqlite::Database;
use mm_ai_train_engine::tokenizer::Tokenizer;

// ------------------------------------------------------------ mutation kit

/// Deterministic xorshift for mutation choices (no external crates).
struct MutRng(u64);

impl MutRng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// Feed truncations, byte flips and seeded mutations of `sample` to
/// `parse`. Any panic fails the test; the return value is ignored
/// (corrupt input may still parse as something valid-but-different).
fn fuzz_bytes<F: FnMut(&[u8])>(sample: &[u8], mut parse: F) {
    // Truncations: every length for small samples, strided beyond.
    let stride = if sample.len() > 600 { 7 } else { 1 };
    let mut len = 0;
    while len < sample.len() {
        parse(&sample[..len]);
        len += stride;
    }
    parse(sample);
    // Single-byte corruption at every (strided) position.
    let stride = if sample.len() > 600 { 5 } else { 1 };
    let mut pos = 0;
    while pos < sample.len() {
        for value in [
            0x00u8,
            0xFF,
            sample[pos] ^ 0xFF,
            sample[pos].wrapping_add(1),
        ] {
            let mut mutated = sample.to_vec();
            mutated[pos] = value;
            parse(&mutated);
        }
        pos += stride;
    }
    // Seeded multi-byte mutations + occasional truncation/extension.
    let mut rng = MutRng(0x9E37_79B9_7F4A_7C15 ^ sample.len() as u64);
    for _ in 0..1500 {
        let mut mutated = sample.to_vec();
        for _ in 0..1 + rng.below(8) {
            if mutated.is_empty() {
                break;
            }
            let at = rng.below(mutated.len());
            mutated[at] = rng.next() as u8;
        }
        match rng.below(4) {
            0 if !mutated.is_empty() => mutated.truncate(rng.below(mutated.len())),
            1 => mutated.extend_from_slice(&[0xFF; 16]),
            _ => {}
        }
        parse(&mutated);
    }
    // Pure garbage of assorted lengths.
    for len in [0usize, 1, 3, 16, 100, 1024] {
        let garbage: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        parse(&garbage);
        parse(&vec![0xFF; len]);
        parse(&vec![0x00; len]);
    }
}

fn fuzz_text<F: FnMut(&str)>(sample: &str, mut parse: F) {
    fuzz_bytes(sample.as_bytes(), |bytes| {
        parse(&String::from_utf8_lossy(bytes));
    });
}

fn temp_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mm-ai-train-engine-robustness-{}-{tag}",
        std::process::id()
    ))
}

// ------------------------------------------------------------- CSV / JSONL

const CSV: &str = "f1,f2,label\n1.0,2.0,0\n3.5,-1.25,1\n\"4,5\",6,1\n";
const JSONL: &str = "{\"features\": [1.0, 2.0], \"label\": 0}\n\
                     {\"features\": [3.0, 4.0], \"target\": [5.0]}\n";
const TEXT_JSONL: &str = "{\"text\": \"hello world\"}\n\
                          {\"question\": \"q?\", \"answer\": \"a.\"}\n";

#[test]
fn fuzz_csv_and_jsonl() {
    fuzz_text(CSV, |text| {
        let _ = classification_from_csv_str(text, &["f1", "f2"], "label");
        let _ = regression_from_csv_str(text, &["f1"], &["f2"]);
    });
    fuzz_text(JSONL, |text| {
        let _ = classification_from_jsonl_str(text);
        let _ = regression_from_jsonl_str(text);
    });
    fuzz_text(TEXT_JSONL, |text| {
        let _ = text_documents_from_jsonl_str(text);
    });
}

#[test]
fn deeply_nested_json_is_an_error_not_a_stack_overflow() {
    let deep = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
    assert!(classification_from_jsonl_str(&deep).is_err());
    assert!(parse_model_json(&deep).is_err());
    let deep_obj = format!("{{\"a\":{}}}", deep);
    assert!(text_documents_from_jsonl_str(&deep_obj).is_err());
    // Moderate nesting still parses (and then fails on shape, not depth).
    let ok_depth = format!("{}{}", "[".repeat(64), "]".repeat(64));
    assert!(classification_from_jsonl_str(&ok_depth).is_err());
}

#[test]
fn csv_quote_flood_is_linear() {
    // A long field followed by many quotes used to re-trim the whole
    // field per quote (quadratic). This must simply return.
    let mut text = String::from("f1,label\na");
    text.push_str(&"\"".repeat(200_000));
    text.push_str(",0\n1,1\n");
    let _ = classification_from_csv_str(&text, &["f1"], "label");
}

#[test]
fn huge_class_label_is_an_error() {
    let csv = "f1,label\n1.0,18446744073709551615\n2.0,0\n";
    assert!(classification_from_csv_str(csv, &["f1"], "label").is_err());
    let jsonl = "{\"features\": [1.0], \"label\": 1e30}\n";
    assert!(classification_from_jsonl_str(jsonl).is_err());
}

// ------------------------------------------------------------------ images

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

/// zlib stream of stored blocks (valid, uncompressed).
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let chunks: Vec<&[u8]> = if data.is_empty() {
        vec![&[]]
    } else {
        data.chunks(65535).collect()
    };
    for (i, chunk) in chunks.iter().enumerate() {
        out.push(if i + 1 == chunks.len() { 1 } else { 0 });
        let len = chunk.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = (data.len() as u32).to_be_bytes().to_vec();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_input = kind.to_vec();
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    out
}

/// Minimal valid 4x3 grayscale PNG.
fn sample_png() -> Vec<u8> {
    sample_png_dims(
        4,
        3,
        &[0, 10, 20, 30, 40, 0, 50, 60, 70, 80, 0, 90, 100, 110, 120],
    )
}

fn sample_png_dims(width: u32, height: u32, raw: &[u8]) -> Vec<u8> {
    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = width.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 0, 0, 0, 0]); // 8-bit gray, no interlace
    png.extend(png_chunk(b"IHDR", &ihdr));
    png.extend(png_chunk(b"IDAT", &zlib_stored(raw)));
    png.extend(png_chunk(b"IEND", &[]));
    png
}

#[test]
fn fuzz_png_and_pnm() {
    let png = sample_png();
    assert!(parse_png(&png).is_ok());
    fuzz_bytes(&png, |bytes| {
        let _ = parse_png(bytes);
        let _ = parse_image(bytes);
    });
    fuzz_bytes(
        b"P5\n4 3\n255\n\x00\x10\x20\x30\x40\x50\x60\x70\x80\x90\xa0\xb0",
        |b| {
            let _ = parse_image(b);
        },
    );
    fuzz_bytes(b"P3\n2 1\n255\n255 0 0 0 255 0\n", |b| {
        let _ = parse_image(b);
    });
}

#[test]
fn pnm_huge_declared_dimensions_are_errors() {
    // Overflow in width*height*channels, and capacity far beyond input.
    assert!(parse_image(b"P5\n18446744073709551615 2\n255\n\x00").is_err());
    assert!(parse_image(b"P6\n1000000000 1000000000\n255\n\x00\x00\x00").is_err());
    assert!(parse_image(b"P2\n100000 100000\n255\n0 0 0").is_err());
    assert!(parse_image(b"P5\n8001 8001\n255\n\x00").is_err()); // > pixel cap
}

#[test]
fn png_huge_dimensions_with_tiny_idat_is_an_error() {
    // 8000x8000 is under the pixel cap but the IDAT holds 3 rows:
    // must error on the missing scanlines, not allocate the frame first.
    let png = sample_png_dims(8000, 8000, &[0, 1, 2, 3]);
    assert!(parse_png(&png).is_err());
    let png = sample_png_dims(u32::MAX, u32::MAX, &[0]);
    assert!(parse_png(&png).is_err());
}

// Small valid JPEGs (same provenance as tests/jpeg.rs: Pillow/libjpeg).
fn b64(s: &str) -> Vec<u8> {
    let val = |c: u8| -> u32 {
        match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a') as u32 + 26,
            b'0'..=b'9' => (c - b'0') as u32 + 52,
            b'+' => 62,
            b'/' => 63,
            _ => 0,
        }
    };
    let clean: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    let mut out = Vec::new();
    for chunk in clean.chunks(4) {
        let pad = chunk.iter().filter(|&&c| c == b'=').count();
        let mut acc = 0u32;
        for &c in chunk {
            acc = (acc << 6) | val(c);
        }
        out.push((acc >> 16) as u8);
        if pad < 2 {
            out.push((acc >> 8) as u8);
        }
        if pad < 1 {
            out.push(acc as u8);
        }
    }
    out
}

/// 16x16 grayscale baseline with restart markers.
const JPEG_BASELINE: &str = "/9j/2wBDAAMCAgICAgMCAgIDAwMDBAYEBAQEBAgGBgUGCQgKCgkICQkKDA8MCgsOCwkJDRENDg8QEBEQCgwSExIQEw8QEBD/wAALCAAQABABAREA/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/90ABAAB/9oACAEBAAA/APQK/9Dz+v/R6Cv/0ufr/9k=";
/// 16x16 progressive (SOF2), solid mid-gray.
const JPEG_PROGRESSIVE: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wgARCAAQABADASIAAhEBAxEB/8QAFAABAAAAAAAAAAAAAAAAAAAAAP/EABQBAQAAAAAAAAAAAAAAAAAAAAD/2gAMAwEAAhADEAAAAQP/xAAUEAEAAAAAAAAAAAAAAAAAAAAg/9oACAEBAAEFAh//xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oACAEDAQE/AX//xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oACAECAQE/AX//xAAUEAEAAAAAAAAAAAAAAAAAAAAg/9oACAEBAAY/Ah//xAAUEAEAAAAAAAAAAAAAAAAAAAAg/9oACAEBAAE/IR//2gAMAwEAAgADAAAAEAP/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oACAEDAQE/EH//xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oACAECAQE/EH//xAAUEAEAAAAAAAAAAAAAAAAAAAAg/9oACAEBAAE/EB//2Q==";

#[test]
fn fuzz_jpeg_baseline_and_progressive() {
    for fixture in [JPEG_BASELINE, JPEG_PROGRESSIVE] {
        let bytes = b64(fixture);
        assert!(decode_jpeg(&bytes).is_ok());
        fuzz_bytes(&bytes, |b| {
            let _ = decode_jpeg(b);
        });
    }
}

#[test]
fn jpeg_sampling_factor_sum_over_spec_is_an_error() {
    // Three 4x4-sampled components at 8192x8192: the progressive
    // coefficient grids would be ~768 MiB from a 30-byte file. The
    // JPEG spec caps sum(Hi*Vi) at 10; enforce it.
    let mut jpg = vec![0xFF, 0xD8, 0xFF, 0xC2]; // SOI, SOF2
    let mut sof = vec![8u8]; // precision
    sof.extend_from_slice(&8192u16.to_be_bytes());
    sof.extend_from_slice(&8192u16.to_be_bytes());
    sof.push(3);
    for id in 1..=3u8 {
        sof.extend_from_slice(&[id, 0x44, 0]); // H=V=4, quant 0
    }
    jpg.extend_from_slice(&((sof.len() + 2) as u16).to_be_bytes());
    jpg.extend_from_slice(&sof);
    jpg.extend_from_slice(&[0xFF, 0xD9]);
    assert!(decode_jpeg(&jpg).is_err());
}

#[test]
fn jpeg_baseline_dc_prediction_overflow_is_an_error() {
    // Custom 1-bit Huffman tables: DC category always 15 with the
    // maximum positive diff, AC always EOB. dc_pred grows by 32767
    // per block and overflows i32 after ~65538 blocks; that must be
    // an error, not an arithmetic-overflow panic.
    let mut jpg = vec![0xFF, 0xD8];
    // DQT table 0, all ones.
    jpg.extend_from_slice(&[0xFF, 0xDB, 0, 67, 0]);
    jpg.extend_from_slice(&[1u8; 64]);
    // DHT: DC table 0 (one 1-bit code -> symbol 15),
    //      AC table 0 (one 1-bit code -> symbol 0x00 = EOB).
    for (class_id, symbol) in [(0x00u8, 15u8), (0x10, 0x00)] {
        jpg.extend_from_slice(&[0xFF, 0xC4, 0, 20, class_id, 1]);
        jpg.extend_from_slice(&[0u8; 15]);
        jpg.push(symbol);
    }
    // SOF0: 512x65535 grayscale (33.5M pixels, 524288 blocks).
    jpg.extend_from_slice(&[0xFF, 0xC0, 0, 11, 8]);
    jpg.extend_from_slice(&65535u16.to_be_bytes());
    jpg.extend_from_slice(&512u16.to_be_bytes());
    jpg.extend_from_slice(&[1, 1, 0x11, 0]);
    // SOS: one component, DC/AC table 0.
    jpg.extend_from_slice(&[0xFF, 0xDA, 0, 8, 1, 1, 0x00, 0, 63, 0]);
    // Entropy: per block `0` (DC cat 15) + 15 one-bits (diff +32767)
    // + `0` (EOB) = 17 bits. Pack MSB-first, stuffing FF bytes.
    let blocks = 512 / 8 * (65535usize.div_ceil(8));
    let mut acc: u32 = 0;
    let mut acc_bits = 0u32;
    let mut push_bits = |jpg: &mut Vec<u8>, value: u32, bits: u32| {
        acc = (acc << bits) | value;
        acc_bits += bits;
        while acc_bits >= 8 {
            acc_bits -= 8;
            let byte = (acc >> acc_bits) as u8;
            jpg.push(byte);
            if byte == 0xFF {
                jpg.push(0x00);
            }
        }
        acc &= (1u32 << acc_bits) - 1;
    };
    for _ in 0..blocks {
        push_bits(&mut jpg, 0b0, 1);
        push_bits(&mut jpg, 0x7FFF, 15);
        push_bits(&mut jpg, 0b0, 1);
    }
    if acc_bits > 0 {
        let byte = ((acc << (8 - acc_bits)) | ((1u32 << (8 - acc_bits)) - 1)) as u8;
        jpg.push(byte);
        if byte == 0xFF {
            jpg.push(0x00);
        }
    }
    jpg.extend_from_slice(&[0xFF, 0xD9]);
    assert!(decode_jpeg(&jpg).is_err());
}

// ------------------------------------------------------------- PDF/inflate

fn sample_pdf() -> Vec<u8> {
    let content = b"BT /F1 12 Tf (Hello robustness) Tj ET";
    let mut pdf = b"%PDF-1.4\n1 0 obj\n<< /Length ".to_vec();
    pdf.extend_from_slice(content.len().to_string().as_bytes());
    pdf.extend_from_slice(b" >>\nstream\n");
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");
    pdf
}

fn sample_pdf_flate() -> Vec<u8> {
    let content = zlib_stored(b"BT (Flate hello) Tj ET");
    let mut pdf = b"%PDF-1.4\n1 0 obj\n<< /Length ".to_vec();
    pdf.extend_from_slice(content.len().to_string().as_bytes());
    pdf.extend_from_slice(b" /Filter /FlateDecode >>\nstream\n");
    pdf.extend_from_slice(&content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");
    pdf
}

#[test]
fn fuzz_pdf_and_inflate() {
    for pdf in [sample_pdf(), sample_pdf_flate()] {
        assert!(extract_text(&pdf).is_ok());
        fuzz_bytes(&pdf, |b| {
            let _ = extract_text(b);
        });
    }
    let zlib = zlib_stored(b"hello hello hello, inflate me please");
    assert!(unzlib(&zlib).is_ok());
    fuzz_bytes(&zlib, |b| {
        let _ = unzlib(b);
        let _ = inflate(b);
    });
}

#[test]
fn pdf_deeply_nested_array_is_not_a_stack_overflow() {
    let mut content = b"BT [".to_vec();
    content.extend_from_slice(&b"[".repeat(100_000));
    content.extend_from_slice(b"(x) TJ ET");
    let mut pdf = b"%PDF-1.4\n<< /Length ".to_vec();
    pdf.extend_from_slice(content.len().to_string().as_bytes());
    pdf.extend_from_slice(b" >>\nstream\n");
    pdf.extend_from_slice(&content);
    pdf.extend_from_slice(b"\nendstream\n%%EOF\n");
    // Either an error or the text; the point is it returns.
    let _ = extract_text(&pdf);
}

/// Fixed-Huffman DEFLATE stream expanding to `BT (aaa...) Tj ET`
/// with `a_count` a's, via length-258/dist-1 back-references.
/// A ~25 MiB expansion is ~100 KiB of input.
fn deflate_text_bomb(a_count: usize) -> Vec<u8> {
    struct Bits {
        out: Vec<u8>,
        acc: u32,
        n: u32,
    }
    impl Bits {
        fn push(&mut self, value: u32, bits: u32) {
            // DEFLATE packs Huffman codes MSB-first into an LSB stream.
            let reversed = value.reverse_bits() >> (32 - bits);
            self.acc |= reversed << self.n;
            self.n += bits;
            while self.n >= 8 {
                self.out.push(self.acc as u8);
                self.acc >>= 8;
                self.n -= 8;
            }
        }
        fn raw(&mut self, value: u32, bits: u32) {
            self.acc |= value << self.n;
            self.n += bits;
            while self.n >= 8 {
                self.out.push(self.acc as u8);
                self.acc >>= 8;
                self.n -= 8;
            }
        }
    }
    fn lit(bits: &mut Bits, symbol: u16) {
        // Fixed literal/length code lengths (RFC 1951 3.2.6).
        match symbol {
            0..=143 => bits.push(0x30 + symbol as u32, 8),
            144..=255 => bits.push(0x190 + (symbol as u32 - 144), 9),
            256..=279 => bits.push(symbol as u32 - 256, 7),
            _ => bits.push(0xC0 + (symbol as u32 - 280), 8),
        }
    }
    let mut bits = Bits {
        out: Vec::new(),
        acc: 0,
        n: 0,
    };
    bits.raw(1, 1); // BFINAL
    bits.raw(1, 2); // BTYPE=01 fixed Huffman
    for &b in b"BT (a" {
        lit(&mut bits, b as u16);
    }
    let mut remaining = a_count - 1;
    while remaining >= 258 {
        lit(&mut bits, 285); // length 258
        bits.push(0, 5); // distance code 0 = distance 1
        remaining -= 258;
    }
    while remaining > 0 {
        lit(&mut bits, b'a' as u16);
        remaining -= 1;
    }
    for &b in b") Tj ET" {
        lit(&mut bits, b as u16);
    }
    lit(&mut bits, 256); // end of block
    if bits.n > 0 {
        bits.out.push(bits.acc as u8);
    }
    bits.out
}

#[test]
fn pdf_bogus_length_and_stray_delimiters_return() {
    // /Length near usize::MAX overflowed data_start + len.
    let pdf =
        b"%PDF-1.4\n<< /Length 18446744073709551615 >>\nstream\nBT (x) Tj ET\nendstream\n%%EOF\n";
    let _ = extract_text(pdf);
    // Stray delimiters in a content stream looped forever.
    let content = b"BT ) } { (hi) Tj ET";
    let mut pdf = b"%PDF-1.4\n<< /Length ".to_vec();
    pdf.extend_from_slice(content.len().to_string().as_bytes());
    pdf.extend_from_slice(b" >>\nstream\n");
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"\nendstream\n%%EOF\n");
    assert!(extract_text(&pdf).is_ok());
}

#[test]
fn pdf_cumulative_flate_expansion_is_capped() {
    // Three streams each expanding to ~25 MiB of text: individually
    // under the inflate cap, together over the PDF total cap.
    let bomb = deflate_text_bomb(25 * 1024 * 1024);
    assert!(inflate(&bomb).is_ok());
    let mut pdf = b"%PDF-1.4\n".to_vec();
    for _ in 0..3 {
        pdf.extend_from_slice(b"<< /Length ");
        pdf.extend_from_slice(bomb.len().to_string().as_bytes());
        pdf.extend_from_slice(b" /Filter /FlateDecode >>\nstream\n");
        pdf.extend_from_slice(&bomb);
        pdf.extend_from_slice(b"\nendstream\n");
    }
    pdf.extend_from_slice(b"%%EOF\n");
    assert!(extract_text(&pdf).is_err());
}

// ------------------------------------------------------------------ SQLite

/// Hand-built minimal SQLite file: page 1 = schema leaf with one
/// table `t(a INTEGER, b TEXT)` rooted at page 2; page 2 = leaf
/// with two rows. Page size 512.
fn sample_sqlite() -> Vec<u8> {
    sample_sqlite_with_sql("CREATE TABLE t(a INTEGER, b TEXT)", 512)
}

fn sample_sqlite_with_sql(sql: &str, page_size: usize) -> Vec<u8> {
    fn varint(mut v: u64) -> Vec<u8> {
        if v == 0 {
            return vec![0];
        }
        let mut groups = Vec::new();
        while v > 0 {
            groups.push((v & 0x7F) as u8);
            v >>= 7;
        }
        groups.reverse();
        let last = groups.len() - 1;
        for g in &mut groups[..last] {
            *g |= 0x80;
        }
        groups
    }
    fn record(values: &[SqlVal]) -> Vec<u8> {
        use SqlVal::*;
        let mut header = Vec::new();
        let mut body = Vec::new();
        for value in values {
            match value {
                Int(n) => {
                    header.extend(varint(4)); // 4-byte int
                    body.extend_from_slice(&(*n as i32).to_be_bytes());
                }
                Text(s) => {
                    header.extend(varint(13 + 2 * s.len() as u64));
                    body.extend_from_slice(s.as_bytes());
                }
            }
        }
        let header_len = header.len() + 1;
        let mut out = varint(header_len as u64);
        out.extend(header);
        out.extend(body);
        out
    }
    use SqlVal::*;
    enum SqlVal<'a> {
        Int(i64),
        Text(&'a str),
    }
    fn leaf_page(page_size: usize, header_at: usize, cells: &[(i64, Vec<u8>)]) -> Vec<u8> {
        let mut page = vec![0u8; page_size];
        page[header_at] = 0x0D;
        page[header_at + 3..header_at + 5].copy_from_slice(&(cells.len() as u16).to_be_bytes());
        let mut content_at = page_size;
        for (i, (rowid, payload)) in cells.iter().enumerate() {
            let mut cell = varint(payload.len() as u64);
            cell.extend(varint(*rowid as u64));
            cell.extend_from_slice(payload);
            content_at -= cell.len();
            page[content_at..content_at + cell.len()].copy_from_slice(&cell);
            let ptr_at = header_at + 8 + 2 * i;
            page[ptr_at..ptr_at + 2].copy_from_slice(&(content_at as u16).to_be_bytes());
        }
        page[header_at + 5..header_at + 7].copy_from_slice(&(content_at as u16).to_be_bytes());
        page
    }

    let schema = record(&[Text("table"), Text("t"), Text("t"), Int(2), Text(sql)]);
    let mut page1 = leaf_page(page_size, 100, &[(1, schema)]);
    // 100-byte database header.
    page1[..16].copy_from_slice(b"SQLite format 3\0");
    let raw_page_size = if page_size == 65536 {
        1
    } else {
        page_size as u16
    };
    page1[16..18].copy_from_slice(&raw_page_size.to_be_bytes());
    page1[18] = 1;
    page1[19] = 1;
    page1[28..32].copy_from_slice(&2u32.to_be_bytes()); // page count
    page1[44..48].copy_from_slice(&4u32.to_be_bytes()); // schema format
    page1[56..60].copy_from_slice(&1u32.to_be_bytes()); // UTF-8
    let page2 = leaf_page(
        page_size,
        0,
        &[
            (1, record(&[Int(7), Text("seven")])),
            (2, record(&[Int(8), Text("eight")])),
        ],
    );
    let mut db = page1;
    db.extend_from_slice(&page2);
    db
}

#[test]
fn fuzz_sqlite() {
    let db = sample_sqlite();
    let parsed = Database::from_bytes(db.clone()).unwrap();
    assert_eq!(parsed.tables().unwrap().len(), 1);
    assert_eq!(parsed.read_table("t").unwrap().1.len(), 2);
    fuzz_bytes(&db, |bytes| {
        if let Ok(db) = Database::from_bytes(bytes.to_vec()) {
            let _ = db.tables();
            let _ = db.read_table("t");
        }
    });
}

#[test]
fn sqlite_duplicate_cell_offsets_are_an_error() {
    // Point both row cells at the same offset: a valid database never
    // does this, and accepting it lets a small page amplify into
    // arbitrarily many copies of one large payload.
    let mut db = sample_sqlite();
    // Page 2 starts at 512; cell pointer array at +8: copy ptr0 to ptr1.
    let ptr0 = [db[512 + 8], db[512 + 9]];
    db[512 + 10] = ptr0[0];
    db[512 + 11] = ptr0[1];
    let parsed = Database::from_bytes(db).unwrap();
    assert!(parsed.read_table("t").is_err());
}

#[test]
fn sqlite_deeply_nested_default_is_not_a_stack_overflow() {
    // CREATE TABLE with DEFAULT ((((...1...)))) — the literal parser
    // must not recurse per paren. 20k parens fit one 64KiB page.
    let sql = format!(
        "CREATE TABLE t(a INTEGER DEFAULT {}1{})",
        "(".repeat(20_000),
        ")".repeat(20_000)
    );
    let db = sample_sqlite_with_sql(&sql, 65536);
    let parsed = Database::from_bytes(db).unwrap();
    // Returns (Ok with the default treated as non-literal, or Err);
    // the point is no stack overflow.
    let _ = parsed.tables();
    let _ = parsed.read_table("t");
}

// ------------------------------------------------------- GGUF / ONNX models

fn sample_params() -> Vec<Param> {
    vec![
        Param::new(
            "layer0.weight",
            vec![2, 3],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        .unwrap(),
        Param::new("layer0.bias", vec![3], vec![0.5, -0.5, 1.5]).unwrap(),
    ]
}

#[test]
fn fuzz_gguf_and_onnx() {
    let metadata = vec![
        (
            "general.architecture".to_string(),
            MetaValue::Str("mmte-mlp".into()),
        ),
        ("mmte.sizes".to_string(), MetaValue::ArrayU32(vec![2, 3])),
        (
            "names".to_string(),
            MetaValue::ArrayStr(vec!["a".into(), "b".into()]),
        ),
    ];
    let gguf = write_gguf_bytes(&metadata, &sample_params()).unwrap();
    assert!(parse_gguf_bytes(&gguf).is_ok());
    fuzz_bytes(&gguf, |b| {
        // Also run the model-mapping layer: mutated metadata dims
        // must hit the same allocation caps as checkpoint files.
        if let Ok(file) = parse_gguf_bytes(b) {
            let _ = mlp_from_gguf(&file);
            let _ = text_from_gguf(&file);
            let _ = image_from_gguf(&file);
        }
    });

    let model = Mlp::new(&[2, 8, 3], Activation::Relu, &mut Rng::new(1)).unwrap();
    let onnx = export_mlp_onnx(&model, true).unwrap();
    assert!(parse_onnx_model(&onnx).is_ok());
    fuzz_bytes(&onnx, |b| {
        let _ = parse_onnx_model(b);
    });
}

#[test]
fn gguf_aliased_tensors_cannot_amplify() {
    // 300 tensors of 1M elements each, all pointing at the same
    // 4 MiB of F32 data: 300M elements from a ~4 MiB file must be
    // rejected by the total-elements cap, not materialized.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes()); // version
    bytes.extend_from_slice(&300u64.to_le_bytes()); // tensor count
    bytes.extend_from_slice(&0u64.to_le_bytes()); // kv count
    for i in 0..300 {
        let name = format!("t{i}");
        bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes()); // n_dims
        bytes.extend_from_slice(&1_000_000u64.to_le_bytes()); // dim
        bytes.extend_from_slice(&0u32.to_le_bytes()); // F32
        bytes.extend_from_slice(&0u64.to_le_bytes()); // offset 0 (aliased)
    }
    while bytes.len() % 32 != 0 {
        bytes.push(0);
    }
    bytes.resize(bytes.len() + 4_000_000, 0);
    assert!(parse_gguf_bytes(&bytes).is_err());
}

#[test]
fn onnx_node_flood_is_capped() {
    // Graph with >1M empty nodes (2 bytes each on the wire).
    fn varint(mut v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let mut byte = (v & 0x7F) as u8;
            v >>= 7;
            if v > 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if v == 0 {
                return out;
            }
        }
    }
    let mut graph = Vec::new();
    for _ in 0..1_000_001 {
        graph.extend(varint((1 << 3) | 2)); // field 1 (node), wire 2
        graph.extend(varint(0)); // empty node
    }
    let mut model = Vec::new();
    model.extend(varint((7 << 3) | 2)); // field 7 (graph), wire 2
    model.extend(varint(graph.len() as u64));
    model.extend_from_slice(&graph);
    assert!(parse_onnx_model(&model).is_err());
}

// -------------------------------------------------------------- checkpoints

fn sample_model_file() -> ModelFile {
    let mlp = Mlp::new(&[2, 4, 2], Activation::Relu, &mut Rng::new(3)).unwrap();
    ModelFile {
        sizes: vec![2, 4, 2],
        activation: Activation::Relu,
        classification: true,
        feature_names: vec!["a".into(), "b".into()],
        label_name: "label".into(),
        class_names: vec!["x".into(), "y".into()],
        output_names: Vec::new(),
        mean: vec![0.0, 0.0],
        std: vec![1.0, 1.0],
        target_mean: Vec::new(),
        target_std: Vec::new(),
        final_loss: 0.5,
        final_accuracy: Some(0.75),
        params: mlp.params().to_vec(),
    }
}

fn sample_text_model_file() -> TextModelFile {
    let config = GptConfig {
        vocab_size: 260,
        context: 16,
        d_model: 8,
        n_layer: 1,
        n_head: 2,
    };
    let gpt = Gpt::new(config, &mut Rng::new(4)).unwrap();
    TextModelFile {
        config,
        merges: vec![(97, 98), (257, 99), (258, 100)],
        final_loss: 1.0,
        train_tokens: 42,
        params: gpt.params().to_vec(),
    }
}

fn sample_image_model_file() -> ImageModelFile {
    let config = CnnConfig {
        input_size: 8,
        channels1: 2,
        channels2: 3,
        num_classes: 2,
    };
    let cnn = Cnn::new(config, &mut Rng::new(5)).unwrap();
    ImageModelFile {
        config,
        class_names: vec!["a".into(), "b".into()],
        final_loss: 0.25,
        final_accuracy: None,
        train_images: 10,
        params: cnn.params().to_vec(),
    }
}

/// Write `bytes` to `path` and run the file-based loader on it.
fn fuzz_file<F: FnMut(&std::path::Path)>(tag: &str, sample: &[u8], mut load: F) {
    // File-based loaders rebuild the model on success, so this loop
    // is strided more coarsely than the in-memory fuzzers to keep
    // the suite fast; truncations/flips still cover every region.
    let path = temp_path(tag);
    let mut run = |bytes: &[u8]| {
        std::fs::write(&path, bytes).unwrap();
        load(&path);
    };
    let mut len = 0;
    while len < sample.len() {
        run(&sample[..len]);
        len += 13;
    }
    run(sample);
    let mut pos = 0;
    while pos < sample.len() {
        for value in [0x00u8, 0xFF] {
            let mut mutated = sample.to_vec();
            mutated[pos] = value;
            run(&mutated);
        }
        pos += 13;
    }
    let mut rng = MutRng(0x1234_5678_9ABC_DEF0 ^ sample.len() as u64);
    for _ in 0..400 {
        let mut mutated = sample.to_vec();
        for _ in 0..1 + rng.below(8) {
            if mutated.is_empty() {
                break;
            }
            let at = rng.below(mutated.len());
            mutated[at] = rng.next() as u8;
        }
        if rng.below(4) == 0 && !mutated.is_empty() {
            mutated.truncate(rng.below(mutated.len()));
        }
        run(&mutated);
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn fuzz_checkpoint_files() {
    // MMP1 params checkpoint.
    let path = temp_path("params.bin");
    save_params(&path, &sample_params()).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    fuzz_file("params-fuzz.bin", &bytes, |p| {
        let mut params = sample_params();
        let _ = load_params(p, &mut params);
    });

    // MMT1 model file (+ any-model sniffing).
    let path = temp_path("model.bin");
    save_model(&path, &sample_model_file()).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert!(load_model(&path).is_ok());
    fuzz_file("model-fuzz.bin", &bytes, |p| {
        let _ = load_model(p);
    });

    // MMG1 text model.
    let path = temp_path("text.bin");
    save_text_model(&path, &sample_text_model_file()).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert!(load_text_model(&path).is_ok());
    fuzz_file("text-fuzz.bin", &bytes, |p| {
        let _ = load_text_model(p);
    });

    // MMI1 image model.
    let path = temp_path("image.bin");
    save_image_model(&path, &sample_image_model_file()).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert!(load_image_model(&path).is_ok());
    fuzz_file("image-fuzz.bin", &bytes, |p| {
        let _ = load_image_model(p);
    });
}

#[test]
fn fuzz_checkpoint_json() {
    let path = temp_path("model.json");
    mm_ai_train_engine::checkpoint::save_model_json(&path, &sample_model_file()).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(parse_model_json(&text).is_ok());
    fuzz_text(&text, |t| {
        let _ = parse_model_json(t);
    });

    // Text/image JSON twins (file-based loaders).
    let path = temp_path("text.json");
    mm_ai_train_engine::checkpoint::save_text_model_json(&path, &sample_text_model_file()).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    fuzz_file("text-fuzz.json", &bytes, |p| {
        let _ = mm_ai_train_engine::checkpoint::load_text_model_json(p);
    });
    let path = temp_path("image.json");
    mm_ai_train_engine::checkpoint::save_image_model_json(&path, &sample_image_model_file())
        .unwrap();
    let bytes = std::fs::read(&path).unwrap();
    fuzz_file("image-fuzz.json", &bytes, |p| {
        let _ = mm_ai_train_engine::checkpoint::load_image_model_json(p);
    });
}

#[test]
fn checkpoint_bogus_counts_do_not_preallocate() {
    // Each file declares a count near u32::MAX and then ends. The
    // loader must error on EOF, not try to reserve gigabytes.
    let cases: Vec<(&str, Vec<u8>)> = vec![
        // MMT1: num_sizes = u32::MAX
        (
            "bogus-sizes.bin",
            [
                b"MMT1".as_slice(),
                &1u32.to_le_bytes(),
                &[1, 0],
                &u32::MAX.to_le_bytes(),
            ]
            .concat(),
        ),
        // MMP1: one param, name "layer0.weight", ndim = u32::MAX
        (
            "bogus-ndim.bin",
            [
                b"MMP1".as_slice(),
                &1u32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &13u32.to_le_bytes(),
                b"layer0.weight".as_slice(),
                &u32::MAX.to_le_bytes(),
            ]
            .concat(),
        ),
        // MMG1: valid small config, num_merges = u32::MAX
        (
            "bogus-merges.bin",
            [
                b"MMG1".as_slice(),
                &1u32.to_le_bytes(),
                &260u32.to_le_bytes(),
                &16u32.to_le_bytes(),
                &8u32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &2u32.to_le_bytes(),
                &u32::MAX.to_le_bytes(),
            ]
            .concat(),
        ),
        // MMI1: valid small config, class_names count = u32::MAX
        (
            "bogus-classes.bin",
            [
                b"MMI1".as_slice(),
                &1u32.to_le_bytes(),
                &8u32.to_le_bytes(),
                &2u32.to_le_bytes(),
                &3u32.to_le_bytes(),
                &2u32.to_le_bytes(),
                &u32::MAX.to_le_bytes(),
            ]
            .concat(),
        ),
    ];
    for (tag, bytes) in cases {
        let path = temp_path(tag);
        std::fs::write(&path, &bytes).unwrap();
        assert!(load_any_model(&path).is_err(), "{tag}");
        let mut params = sample_params();
        assert!(load_params(&path, &mut params).is_err(), "{tag}");
        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn huge_model_dimensions_are_errors_not_allocations() {
    // MLP sizes from a file: to_mlp must refuse before allocating.
    let mut model = sample_model_file();
    model.sizes = vec![100_000, 100_000];
    assert!(model.to_mlp().is_err());
    model.sizes = vec![usize::MAX, 2];
    assert!(model.to_mlp().is_err());
    assert!(Mlp::new(&[1_000_000, 1_000_000], Activation::Relu, &mut Rng::new(0)).is_err());

    // GPT config from a file header.
    let huge_gpt = GptConfig {
        vocab_size: 1_000_000,
        context: 1_000_000,
        d_model: 1_000_000,
        n_layer: 100,
        n_head: 10,
    };
    assert!(huge_gpt.validate().is_err());
    assert!(Gpt::new(huge_gpt, &mut Rng::new(0)).is_err());

    // CNN config from a file header.
    let huge_cnn = CnnConfig {
        input_size: 100_000,
        channels1: 10_000,
        channels2: 10_000,
        num_classes: 10_000,
    };
    assert!(huge_cnn.validate().is_err());
    assert!(Cnn::new(huge_cnn, &mut Rng::new(0)).is_err());

    // Param shape product overflow.
    assert!(Param::new("x", vec![usize::MAX, 2], vec![]).is_err());
    assert!(Param::new("x", vec![1 << 32, 1 << 32], vec![]).is_err());
}

// ---------------------------------------------------------------- tokenizer

#[test]
fn bpe_doubling_merges_are_capped() {
    // Merge i = (prev, prev) doubles the token byte length each
    // time: 40 merges would need terabytes. Must error early.
    let mut merges = vec![(97usize, 97usize)];
    for i in 0..40 {
        let prev = 257 + i;
        merges.push((prev, prev));
    }
    assert!(Tokenizer::from_merges(merges).is_err());
    // Ordinary merges still work.
    assert!(Tokenizer::from_merges(vec![(97, 98), (257, 99)]).is_ok());
}

#[test]
fn fuzz_tokenizer_merges() {
    let mut rng = MutRng(0xDEAD_BEEF);
    for _ in 0..2000 {
        let count = rng.below(64);
        let merges: Vec<(usize, usize)> = (0..count)
            .map(|_| (rng.below(600), rng.below(600)))
            .collect();
        if let Ok(tok) = Tokenizer::from_merges(merges) {
            let ids = tok.encode("hello robustness, hello tokenizer");
            let _ = tok.decode(&ids);
        }
    }
}
