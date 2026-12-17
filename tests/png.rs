//! PNG decoder tests. Fixtures are encoded here in test code (own CRC,
//! stored-block zlib, forward scanline filters) — no binary fixture
//! files and no Python needed at test runtime. Also covers the CLI
//! train-image / predict-image flow on a folder of PNGs.

use std::path::PathBuf;
use std::process::Command;

use mm_ai_train_engine::image::{self, GrayImage};
use mm_ai_train_engine::png::parse_png;

// ------------------------------------------------------------- encoder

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

/// zlib stream using stored (uncompressed) DEFLATE blocks.
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let chunks: Vec<&[u8]> = if data.is_empty() {
        vec![&[]]
    } else {
        data.chunks(65535).collect()
    };
    for (i, chunk) in chunks.iter().enumerate() {
        out.push(if i + 1 == chunks.len() { 1 } else { 0 }); // BFINAL, BTYPE=00
        let len = chunk.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = (data.len() as u32).to_be_bytes().to_vec();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_input = kind.to_vec();
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    out
}

fn paeth(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Forward-filter one scanline (inverse of the decoder's unfilter).
fn filter_line(filter: u8, line: &[u8], prev: &[u8], bpp: usize) -> Vec<u8> {
    let mut out = vec![filter];
    for i in 0..line.len() {
        let left = if i >= bpp { line[i - bpp] } else { 0 };
        let up = prev[i];
        let up_left = if i >= bpp { prev[i - bpp] } else { 0 };
        let predictor = match filter {
            0 => 0,
            1 => left,
            2 => up,
            3 => ((left as u16 + up as u16) / 2) as u8,
            4 => paeth(left as i32, up as i32, up_left as i32) as u8,
            _ => panic!("bad filter"),
        };
        out.push(line[i].wrapping_sub(predictor));
    }
    out
}

struct PngSpec {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    interlace: u8,
    extra_chunks: Vec<Vec<u8>>, // between IHDR and IDAT (PLTE/tRNS/...)
    /// Raw (unfiltered) scanlines grouped by Adam7 pass (one group
    /// when not interlaced); the filter "previous row" resets per pass.
    rows: Vec<Vec<Vec<u8>>>,
    /// Filter type per row (cycled if shorter than rows).
    filters: Vec<u8>,
    filter_bpp: usize,
}

fn encode_png(spec: &PngSpec) -> Vec<u8> {
    let mut ihdr = spec.width.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&spec.height.to_be_bytes());
    ihdr.extend_from_slice(&[spec.bit_depth, spec.color_type, 0, 0, spec.interlace]);
    let mut raw = Vec::new();
    let mut i = 0;
    for pass in &spec.rows {
        let mut prev: Vec<u8> = Vec::new();
        for row in pass {
            if prev.len() != row.len() {
                prev = vec![0u8; row.len()];
            }
            let filter = spec.filters[i % spec.filters.len()];
            i += 1;
            raw.extend(filter_line(filter, row, &prev, spec.filter_bpp));
            prev = row.clone();
        }
    }
    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    png.extend(chunk(b"IHDR", &ihdr));
    for extra in &spec.extra_chunks {
        png.extend(extra);
    }
    png.extend(chunk(b"IDAT", &zlib_stored(&raw)));
    png.extend(chunk(b"IEND", &[]));
    png
}

fn spec(width: u32, height: u32, bit_depth: u8, color_type: u8, rows: Vec<Vec<u8>>) -> PngSpec {
    let channels = match color_type {
        0 | 3 => 1,
        4 => 2,
        2 => 3,
        6 => 4,
        _ => unreachable!(),
    };
    PngSpec {
        width,
        height,
        bit_depth,
        color_type,
        interlace: 0,
        extra_chunks: Vec::new(),
        rows: vec![rows],
        filters: vec![0],
        filter_bpp: (channels * bit_depth as usize).div_ceil(8).max(1),
    }
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1e-6, "pixel {a} != {e}");
    }
}

// --------------------------------------------------------------- tests

#[test]
fn gray8_all_filters_including_paeth() {
    let rows = vec![
        vec![0, 64, 128, 255],
        vec![10, 70, 140, 250],
        vec![200, 30, 90, 120],
        vec![255, 255, 0, 0],
        vec![5, 15, 25, 35],
    ];
    let mut s = spec(4, 5, 8, 0, rows.clone());
    s.filters = vec![0, 1, 2, 3, 4]; // None, Sub, Up, Average, Paeth
    let img = parse_png(&encode_png(&s)).unwrap();
    assert_eq!((img.width, img.height), (4, 5));
    let expected: Vec<f32> = rows.concat().iter().map(|&v| v as f32 / 255.0).collect();
    close(&img.pixels, &expected);
}

#[test]
fn rgb8_and_rgba8_alpha_on_white() {
    // Red, green, blue, white — same BT.601 expectations as PPM.
    let rgb = spec(
        4,
        1,
        8,
        2,
        vec![vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]],
    );
    let img = parse_png(&encode_png(&rgb)).unwrap();
    close(&img.pixels, &[0.299, 0.587, 0.114, 1.0]);

    // Black at alpha 0 -> white; black at alpha 128 -> ~0.498;
    // white at any alpha -> white.
    let rgba = spec(
        3,
        1,
        8,
        6,
        vec![vec![0, 0, 0, 0, 0, 0, 0, 128, 255, 255, 255, 64]],
    );
    let img = parse_png(&encode_png(&rgba)).unwrap();
    close(&img.pixels, &[1.0, 1.0 - 128.0 / 255.0, 1.0]);
}

#[test]
fn gray_alpha_and_16bit() {
    let ga = spec(2, 1, 8, 4, vec![vec![0, 255, 0, 0]]);
    let img = parse_png(&encode_png(&ga)).unwrap();
    close(&img.pixels, &[0.0, 1.0]); // opaque black, transparent -> white

    // 16-bit gray: 0, 0x8000, 0xFFFF.
    let g16 = spec(3, 1, 16, 0, vec![vec![0, 0, 0x80, 0x00, 0xFF, 0xFF]]);
    let img = parse_png(&encode_png(&g16)).unwrap();
    close(&img.pixels, &[0.0, 32768.0 / 65535.0, 1.0]);

    // 16-bit RGB pure red.
    let rgb16 = spec(1, 1, 16, 2, vec![vec![0xFF, 0xFF, 0, 0, 0, 0]]);
    let img = parse_png(&encode_png(&rgb16)).unwrap();
    close(&img.pixels, &[0.299]);
}

#[test]
fn palette_with_trns_and_subbyte_depths() {
    // Palette: 0=black, 1=white, 2=red. tRNS: index0 opaque, index1
    // fully transparent (-> white), index2 half alpha.
    let mut s = spec(3, 1, 8, 3, vec![vec![0, 1, 2]]);
    s.extra_chunks = vec![
        chunk(b"PLTE", &[0, 0, 0, 255, 255, 255, 255, 0, 0]),
        chunk(b"tRNS", &[255, 0, 128]),
    ];
    let img = parse_png(&encode_png(&s)).unwrap();
    close(
        &img.pixels,
        &[0.0, 1.0, 0.299 * (128.0 / 255.0) + (1.0 - 128.0 / 255.0)],
    );

    // 1-bit grayscale: 8 pixels 10110010 packed MSB-first.
    let g1 = spec(8, 1, 1, 0, vec![vec![0b1011_0010]]);
    let img = parse_png(&encode_png(&g1)).unwrap();
    close(&img.pixels, &[1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]);

    // 2-bit grayscale: values 0,1,2,3 -> 0, 1/3, 2/3, 1.
    let g2 = spec(4, 1, 2, 0, vec![vec![0b0001_1011]]);
    let img = parse_png(&encode_png(&g2)).unwrap();
    close(&img.pixels, &[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]);

    // 4-bit palette indices 1,0 in one byte.
    let mut p4 = spec(2, 1, 4, 3, vec![vec![0x10]]);
    p4.extra_chunks = vec![chunk(b"PLTE", &[0, 0, 0, 255, 255, 255])];
    let img = parse_png(&encode_png(&p4)).unwrap();
    close(&img.pixels, &[1.0, 0.0]);
}

#[test]
fn trns_gray_and_rgb_sample() {
    // Gray value 42 is transparent -> white; 0 stays black.
    let mut g = spec(2, 1, 8, 0, vec![vec![42, 0]]);
    g.extra_chunks = vec![chunk(b"tRNS", &[0, 42])];
    let img = parse_png(&encode_png(&g)).unwrap();
    close(&img.pixels, &[1.0, 0.0]);

    // RGB (255,0,0) transparent -> white; (0,255,0) -> 0.587.
    let mut rgb = spec(2, 1, 8, 2, vec![vec![255, 0, 0, 0, 255, 0]]);
    rgb.extra_chunks = vec![chunk(b"tRNS", &[0, 255, 0, 0, 0, 0])];
    let img = parse_png(&encode_png(&rgb)).unwrap();
    close(&img.pixels, &[1.0, 0.587]);
}

#[test]
fn interlaced_adam7_rgb() {
    // 8x8 RGB where pixel (x,y) = (x*30, y*30, 128); build Adam7
    // pass scanlines from that definition and check every pixel.
    let (w, h) = (8usize, 8usize);
    let pixel = |x: usize, y: usize| [(x * 30) as u8, (y * 30) as u8, 128u8];
    let passes = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];
    let mut rows = Vec::new();
    for (x0, y0, dx, dy) in passes {
        let mut pass = Vec::new();
        let mut y = y0;
        while y < h {
            let mut row = Vec::new();
            let mut x = x0;
            while x < w {
                row.extend_from_slice(&pixel(x, y));
                x += dx;
            }
            pass.push(row);
            y += dy;
        }
        rows.push(pass);
    }
    let mut s = spec(w as u32, h as u32, 8, 2, Vec::new());
    s.rows = rows;
    s.interlace = 1;
    s.filters = vec![0, 1, 2, 3, 4]; // exercise filters across passes
    let img = parse_png(&encode_png(&s)).unwrap();
    let mut expected = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let [r, g, b] = pixel(x, y);
            expected.push((0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32) / 255.0);
        }
    }
    close(&img.pixels, &expected);
}

/// Bare-TIFF `eXIf` chunk payload with one orientation entry.
fn exif_chunk(orientation: u16, little: bool) -> Vec<u8> {
    let (u16b, u32b): (fn(u16) -> [u8; 2], fn(u32) -> [u8; 4]) = if little {
        (u16::to_le_bytes, u32::to_le_bytes)
    } else {
        (u16::to_be_bytes, u32::to_be_bytes)
    };
    let mut tiff = Vec::new();
    tiff.extend_from_slice(if little { b"II" } else { b"MM" });
    tiff.extend_from_slice(&u16b(42));
    tiff.extend_from_slice(&u32b(8));
    tiff.extend_from_slice(&u16b(1));
    tiff.extend_from_slice(&u16b(0x0112));
    tiff.extend_from_slice(&u16b(3)); // SHORT
    tiff.extend_from_slice(&u32b(1));
    tiff.extend_from_slice(&u16b(orientation));
    tiff.extend_from_slice(&[0, 0]);
    tiff.extend_from_slice(&u32b(0));
    chunk(b"eXIf", &tiff)
}

#[test]
fn exif_orientation_chunk_applied_all_eight() {
    // 3x2 gray: 0 51 102 / 153 204 255 -> 0.0 0.2 0.4 / 0.6 0.8 1.0.
    // Expected outputs derived by hand from the EXIF definitions.
    let rows = vec![vec![0, 51, 102], vec![153, 204, 255]];
    let expected: [(usize, usize, [f32; 6]); 8] = [
        (3, 2, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]), // 1 normal
        (3, 2, [0.4, 0.2, 0.0, 1.0, 0.8, 0.6]), // 2 flip horizontal
        (3, 2, [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]), // 3 rotate 180
        (3, 2, [0.6, 0.8, 1.0, 0.0, 0.2, 0.4]), // 4 flip vertical
        (2, 3, [0.0, 0.6, 0.2, 0.8, 0.4, 1.0]), // 5 transpose
        (2, 3, [0.6, 0.0, 0.8, 0.2, 1.0, 0.4]), // 6 rotate 90 CW
        (2, 3, [1.0, 0.4, 0.8, 0.2, 0.6, 0.0]), // 7 transverse
        (2, 3, [0.4, 1.0, 0.2, 0.8, 0.0, 0.6]), // 8 rotate 90 CCW
    ];
    for orientation in 1..=8u16 {
        for little in [true, false] {
            let mut s = spec(3, 2, 8, 0, rows.clone());
            s.extra_chunks = vec![exif_chunk(orientation, little)];
            let img = parse_png(&encode_png(&s)).unwrap();
            let (w, h, pixels) = &expected[orientation as usize - 1];
            assert_eq!(
                (img.width, img.height),
                (*w, *h),
                "orientation {orientation} little={little}"
            );
            close(&img.pixels, pixels);
        }
    }
    // Malformed / out-of-range eXIf is ignored, image as stored.
    for extra in [
        exif_chunk(0, true),
        exif_chunk(9, false),
        chunk(b"eXIf", b"not a tiff at all"),
        chunk(b"eXIf", b""),
    ] {
        let mut s = spec(3, 2, 8, 0, rows.clone());
        s.extra_chunks = vec![extra];
        let img = parse_png(&encode_png(&s)).unwrap();
        assert_eq!((img.width, img.height), (3, 2));
        close(&img.pixels, &[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]);
    }
}

#[test]
fn corrupt_and_unsupported_pngs_are_clear_errors() {
    let good = encode_png(&spec(2, 1, 8, 0, vec![vec![0, 255]]));
    assert!(parse_png(&good).is_ok());

    // Flip a byte inside IDAT data -> CRC mismatch.
    let mut bad_crc = good.clone();
    let idat_at = bad_crc.windows(4).position(|w| w == b"IDAT").unwrap();
    bad_crc[idat_at + 6] ^= 0xFF;
    let err = parse_png(&bad_crc).unwrap_err().to_string();
    assert!(err.contains("CRC"), "{err}");

    // Truncated file.
    assert!(parse_png(&good[..good.len() - 10]).is_err());
    // Not a PNG at all.
    assert!(parse_png(b"P5\n1 1\n255\n\x00").is_err());

    // Palette image without PLTE.
    let no_plte = encode_png(&spec(1, 1, 8, 3, vec![vec![0]]));
    assert!(parse_png(&no_plte)
        .unwrap_err()
        .to_string()
        .contains("PLTE"));

    // Palette index out of range.
    let mut oob = spec(1, 1, 8, 3, vec![vec![5]]);
    oob.extra_chunks = vec![chunk(b"PLTE", &[0, 0, 0])];
    assert!(parse_png(&encode_png(&oob)).is_err());

    // Invalid bit depth for RGB (4) and unknown color type (1).
    let mut bad_depth = spec(1, 1, 8, 2, vec![vec![0, 0, 0]]);
    bad_depth.bit_depth = 4;
    assert!(parse_png(&encode_png(&bad_depth)).is_err());
    let mut bad_color = spec(1, 1, 8, 0, vec![vec![0]]);
    bad_color.color_type = 1;
    assert!(parse_png(&encode_png(&bad_color)).is_err());

    // Unknown scanline filter.
    let mut bad_filter = spec(1, 1, 8, 0, vec![vec![0]]);
    bad_filter.filters = vec![0];
    let mut png = encode_png(&bad_filter);
    // Rebuild IDAT with filter byte 9 by hand: easier to encode raw.
    let raw = [9u8, 0];
    let mut rebuilt = png[..33].to_vec(); // signature + IHDR chunk
    rebuilt.extend(chunk(b"IDAT", &zlib_stored(&raw)));
    rebuilt.extend(chunk(b"IEND", &[]));
    png = rebuilt;
    assert!(parse_png(&png).unwrap_err().to_string().contains("filter"));
}

// ------------------------------------------------------ dataset + CLI

fn temp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mm-ai-train-png-test-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Encode a GrayImage as an 8-bit grayscale PNG (filter 0 rows).
fn gray_png(image: &GrayImage) -> Vec<u8> {
    let rows: Vec<Vec<u8>> = (0..image.height)
        .map(|y| {
            image.pixels[y * image.width..(y + 1) * image.width]
                .iter()
                .map(|&p| (p.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect()
        })
        .collect();
    encode_png(&spec(image.width as u32, image.height as u32, 8, 0, rows))
}

#[test]
fn folder_dataset_mixes_png_pgm_ppm() {
    let dir = temp_dir("mixed");
    let shapes = image::synthetic_shapes(16, 4, 42);
    for (label, class) in shapes.class_names.iter().enumerate() {
        let class_dir = dir.join(class);
        std::fs::create_dir_all(&class_dir).unwrap();
        for i in 0..4 {
            let idx = label * 4 + i;
            let img = GrayImage::new(16, 16, shapes.images[idx].clone()).unwrap();
            match i {
                0 | 1 => {
                    std::fs::write(class_dir.join(format!("img{i}.png")), gray_png(&img)).unwrap()
                }
                2 => image::save_pgm(class_dir.join("img2.pgm"), &img).unwrap(),
                _ => {
                    // PPM (P6) with gray replicated into RGB.
                    let mut ppm = b"P6\n16 16\n255\n".to_vec();
                    for &p in &img.pixels {
                        let v = (p.clamp(0.0, 1.0) * 255.0).round() as u8;
                        ppm.extend([v, v, v]);
                    }
                    std::fs::write(class_dir.join("img3.ppm"), ppm).unwrap();
                }
            }
        }
    }
    let dataset = image::load_folder_dataset(&dir, 16).unwrap();
    assert_eq!(dataset.class_names, vec!["circle", "square", "triangle"]);
    assert_eq!(dataset.class_counts(), vec![4, 4, 4]);
    assert_eq!(dataset.len(), 12);
    // PNG round-trip is near-lossless at 8 bits.
    let first = &dataset.images[0];
    for (a, b) in first.iter().zip(&shapes.images[0]) {
        assert!((a - b).abs() < 0.01, "{a} vs {b}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn run(args: &[&str]) -> (bool, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_mm-ai-train"))
        .args(args)
        .output()
        .unwrap();
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    (output.status.success(), text)
}

#[test]
fn cli_train_image_and_predict_image_on_pngs() {
    let dir = temp_dir("cli");
    let data = dir.join("data");
    let shapes = image::synthetic_shapes(16, 30, 42);
    for (label, class) in shapes.class_names.iter().enumerate() {
        let class_dir = data.join(class);
        std::fs::create_dir_all(&class_dir).unwrap();
        for i in 0..30 {
            let img = GrayImage::new(16, 16, shapes.images[label * 30 + i].clone()).unwrap();
            std::fs::write(class_dir.join(format!("img{i:02}.png")), gray_png(&img)).unwrap();
        }
    }
    let model = dir.join("shapes.bin");
    let (ok, out) = run(&[
        "train-image",
        "--data",
        data.to_str().unwrap(),
        "--epochs",
        "20",
        "--out",
        model.to_str().unwrap(),
    ]);
    assert!(ok, "train-image failed:\n{out}");
    assert!(out.contains("train accuracy"), "{out}");

    // Predict a fresh circle PNG (different generator seed).
    let fresh = image::synthetic_shapes(16, 1, 999);
    let circle = GrayImage::new(16, 16, fresh.images[0].clone()).unwrap();
    let input = dir.join("test-circle.png");
    std::fs::write(&input, gray_png(&circle)).unwrap();
    let (ok, out) = run(&[
        "predict-image",
        "--model",
        model.to_str().unwrap(),
        "--input",
        input.to_str().unwrap(),
    ]);
    assert!(ok, "predict-image failed:\n{out}");
    assert!(out.contains("prediction: circle"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}
