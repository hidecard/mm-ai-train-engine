//! PNG decoder (own, std-only) — images to grayscale for the CNN.
//!
//! Supported: color types 0 (grayscale), 2 (RGB), 3 (palette, `PLTE`
//! with optional `tRNS` alpha), 4 (grayscale+alpha) and 6 (RGBA);
//! bit depths 1/2/4/8/16 where the PNG spec allows them; all five
//! scanline filters (None/Sub/Up/Average/Paeth); Adam7 interlacing.
//! Chunk CRCs are verified; `IDAT` data is decompressed with the
//! crate's own [`crate::inflate::unzlib`].
//!
//! Conversion to grayscale: BT.601 luma `0.299 R + 0.587 G + 0.114 B`
//! (same as PPM), pixels normalized to `0.0..=1.0`. Alpha is
//! **composited onto white**: `out = gray * a + (1 - a)`, so a fully
//! transparent pixel becomes white (1.0), matching how the image looks
//! on a white page. `tRNS` transparency (palette alpha, or one
//! transparent gray/RGB sample) is treated the same way.
//!
//! EXIF orientation in an `eXIf` chunk (tag `0x0112`) is applied, so
//! the image is returned upright (see [`crate::image`]); malformed
//! EXIF is ignored.
//!
//! Honest limits: no gamma/color-profile correction (gAMA/iCCP are
//! ignored — values are used as stored), no APNG animation (first
//! frame = the IDAT image).

use crate::error::{Error, Result};
use crate::image::{apply_exif_orientation, exif_orientation, GrayImage};
use crate::inflate::unzlib;

const SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
/// Refuse absurd dimensions before allocating (a real photo dataset
/// image is far below this; the CNN resizes to a small square anyway).
const MAX_PIXELS: usize = 64 * 1024 * 1024;

fn png_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::ShapeMismatch(format!("PNG: {}", msg.into())))
}

/// CRC-32 (IEEE, as used by PNG chunks), table built at compile time.
const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[n] = c;
        n += 1;
    }
    table
};

#[cfg(test)]
fn crc32(bytes: &[u8]) -> u32 {
    crc32_update(0xFFFF_FFFF, bytes) ^ 0xFFFF_FFFF
}

fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc = CRC_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum ColorType {
    Gray,
    Rgb,
    Palette,
    GrayAlpha,
    Rgba,
}

impl ColorType {
    fn channels(self) -> usize {
        match self {
            ColorType::Gray | ColorType::Palette => 1,
            ColorType::GrayAlpha => 2,
            ColorType::Rgb => 3,
            ColorType::Rgba => 4,
        }
    }
}

struct Header {
    width: usize,
    height: usize,
    bit_depth: u8,
    color: ColorType,
    interlaced: bool,
}

/// True if `bytes` starts with the PNG signature.
pub fn is_png(bytes: &[u8]) -> bool {
    bytes.len() >= SIGNATURE.len() && bytes[..SIGNATURE.len()] == SIGNATURE
}

/// Decode a PNG image from bytes to grayscale `0.0..=1.0`
/// (alpha composited onto white — see module docs).
pub fn parse_png(bytes: &[u8]) -> Result<GrayImage> {
    if !is_png(bytes) {
        return png_err("bad signature (not a PNG file)");
    }
    let mut pos = SIGNATURE.len();
    let mut header: Option<Header> = None;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns_alpha: Vec<u8> = Vec::new();
    let mut trns_sample: Option<Vec<u16>> = None;
    let mut idat: Vec<u8> = Vec::new();
    let mut orientation: Option<u8> = None;
    let mut seen_iend = false;

    while pos < bytes.len() {
        if bytes.len() - pos < 12 {
            return png_err("truncated chunk header");
        }
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = bytes[pos + 4..pos + 8].try_into().unwrap();
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| Error::ShapeMismatch("PNG: chunk length overflow".into()))?;
        if data_end.checked_add(4).is_none_or(|end| end > bytes.len()) {
            return png_err(format!(
                "truncated {} chunk ({} bytes declared)",
                String::from_utf8_lossy(&kind),
                len
            ));
        }
        let data = &bytes[data_start..data_end];
        let stored_crc = u32::from_be_bytes(bytes[data_end..data_end + 4].try_into().unwrap());
        // Incremental CRC: no need to copy the chunk to checksum it.
        let crc = crc32_update(crc32_update(0xFFFF_FFFF, &kind), data) ^ 0xFFFF_FFFF;
        if crc != stored_crc {
            return png_err(format!(
                "CRC mismatch in {} chunk (file is corrupt)",
                String::from_utf8_lossy(&kind)
            ));
        }
        pos = data_end + 4;

        match &kind {
            b"IHDR" => {
                if header.is_some() {
                    return png_err("duplicate IHDR chunk");
                }
                if len != 13 {
                    return png_err(format!("IHDR must be 13 bytes, got {len}"));
                }
                let width = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
                let height = u32::from_be_bytes(data[4..8].try_into().unwrap()) as usize;
                let bit_depth = data[8];
                let color = match data[9] {
                    0 => ColorType::Gray,
                    2 => ColorType::Rgb,
                    3 => ColorType::Palette,
                    4 => ColorType::GrayAlpha,
                    6 => ColorType::Rgba,
                    other => return png_err(format!("unknown color type {other}")),
                };
                if width == 0 || height == 0 {
                    return png_err(format!("bad dimensions {width}x{height}"));
                }
                if width.checked_mul(height).is_none_or(|n| n > MAX_PIXELS) {
                    return png_err(format!(
                        "image {width}x{height} too large (limit {MAX_PIXELS} pixels)"
                    ));
                }
                let depth_ok = match color {
                    ColorType::Gray => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
                    ColorType::Palette => matches!(bit_depth, 1 | 2 | 4 | 8),
                    _ => matches!(bit_depth, 8 | 16),
                };
                if !depth_ok {
                    return png_err(format!(
                        "bit depth {bit_depth} not allowed for color type {}",
                        data[9]
                    ));
                }
                if data[10] != 0 || data[11] != 0 {
                    return png_err("unsupported compression/filter method in IHDR");
                }
                let interlaced = match data[12] {
                    0 => false,
                    1 => true,
                    other => return png_err(format!("unknown interlace method {other}")),
                };
                header = Some(Header {
                    width,
                    height,
                    bit_depth,
                    color,
                    interlaced,
                });
            }
            b"PLTE" => {
                if len % 3 != 0 {
                    return png_err(format!("PLTE length {len} is not a multiple of 3"));
                }
                palette = data.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            }
            b"tRNS" => {
                let Some(h) = &header else {
                    return png_err("tRNS chunk before IHDR");
                };
                match h.color {
                    ColorType::Palette => trns_alpha = data.to_vec(),
                    ColorType::Gray => {
                        if len != 2 {
                            return png_err("grayscale tRNS must be 2 bytes");
                        }
                        trns_sample =
                            Some(vec![u16::from_be_bytes(data[0..2].try_into().unwrap())]);
                    }
                    ColorType::Rgb => {
                        if len != 6 {
                            return png_err("RGB tRNS must be 6 bytes");
                        }
                        trns_sample = Some(
                            data.chunks_exact(2)
                                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                                .collect(),
                        );
                    }
                    _ => {} // tRNS is meaningless with an alpha channel; ignore.
                }
            }
            b"eXIf" => {
                // Bare TIFF payload (no `Exif\0\0` prefix); first
                // valid orientation wins, malformed EXIF is ignored.
                if orientation.is_none() {
                    orientation = exif_orientation(data);
                }
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => {
                seen_iend = true;
                break;
            }
            _ => {} // Ancillary/unknown chunks are ignored (CRC checked above).
        }
    }

    let header = header.ok_or_else(|| Error::ShapeMismatch("PNG: missing IHDR".into()))?;
    if !seen_iend {
        return png_err("missing IEND chunk (truncated file?)");
    }
    if header.color == ColorType::Palette && palette.is_empty() {
        return png_err("palette image without PLTE chunk");
    }
    if idat.is_empty() {
        return png_err("no IDAT image data");
    }
    let raw = unzlib(&idat)
        .map_err(|e| Error::ShapeMismatch(format!("PNG: IDAT decompress failed: {e}")))?;

    let image = decode_pixels(&header, &palette, &trns_alpha, trns_sample.as_deref(), &raw)?;
    Ok(apply_exif_orientation(image, orientation))
}

/// Adam7 pass origins and steps: (x0, y0, dx, dy).
const ADAM7: [(usize, usize, usize, usize); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

fn decode_pixels(
    header: &Header,
    palette: &[[u8; 3]],
    trns_alpha: &[u8],
    trns_sample: Option<&[u16]>,
    raw: &[u8],
) -> Result<GrayImage> {
    let channels = header.color.channels();
    let bits_per_pixel = channels * header.bit_depth as usize;
    // Filter "left" distance in bytes (ceil of bytes per pixel, min 1).
    let filter_bpp = bits_per_pixel.div_ceil(8).max(1);

    let passes: &[(usize, usize, usize, usize)] = if header.interlaced {
        &ADAM7
    } else {
        &[(0, 0, 1, 1)]
    };
    // Verify the decompressed data actually holds every scanline
    // before allocating the pixel frame: declared dimensions alone
    // (up to the 64M-pixel cap) must not force a huge allocation
    // for a file whose IDAT is tiny.
    let mut expected_raw = 0usize;
    for &(x0, y0, dx, dy) in passes {
        if header.width <= x0 || header.height <= y0 {
            continue;
        }
        let pass_w = (header.width - x0).div_ceil(dx);
        let pass_h = (header.height - y0).div_ceil(dy);
        let row_bytes = (pass_w * bits_per_pixel).div_ceil(8);
        expected_raw += pass_h * (1 + row_bytes);
    }
    if raw.len() < expected_raw {
        return png_err(format!(
            "truncated image data (need {expected_raw} bytes, have {})",
            raw.len()
        ));
    }
    let mut pixels = vec![0.0f32; header.width * header.height];
    let mut offset = 0usize;
    for &(x0, y0, dx, dy) in passes {
        if header.width <= x0 || header.height <= y0 {
            continue; // empty pass contributes no scanlines
        }
        let pass_w = (header.width - x0).div_ceil(dx);
        let pass_h = (header.height - y0).div_ceil(dy);
        let row_bytes = (pass_w * bits_per_pixel).div_ceil(8);
        let mut prev_row = vec![0u8; row_bytes];
        for row in 0..pass_h {
            if offset + 1 + row_bytes > raw.len() {
                return png_err(format!(
                    "truncated image data (need {} bytes, have {})",
                    offset + 1 + row_bytes,
                    raw.len()
                ));
            }
            let filter = raw[offset];
            let mut line = raw[offset + 1..offset + 1 + row_bytes].to_vec();
            offset += 1 + row_bytes;
            unfilter(filter, &mut line, &prev_row, filter_bpp)?;
            let y = y0 + row * dy;
            for col in 0..pass_w {
                let x = x0 + col * dx;
                pixels[y * header.width + x] =
                    pixel_gray(header, palette, trns_alpha, trns_sample, &line, col)?;
            }
            prev_row = line;
        }
    }
    GrayImage::new(header.width, header.height, pixels)
}

fn unfilter(filter: u8, line: &mut [u8], prev: &[u8], bpp: usize) -> Result<()> {
    match filter {
        0 => {}
        1 => {
            for i in bpp..line.len() {
                line[i] = line[i].wrapping_add(line[i - bpp]);
            }
        }
        2 => {
            for i in 0..line.len() {
                line[i] = line[i].wrapping_add(prev[i]);
            }
        }
        3 => {
            for i in 0..line.len() {
                let left = if i >= bpp { line[i - bpp] as u16 } else { 0 };
                let up = prev[i] as u16;
                line[i] = line[i].wrapping_add(((left + up) / 2) as u8);
            }
        }
        4 => {
            for i in 0..line.len() {
                let a = if i >= bpp { line[i - bpp] as i32 } else { 0 };
                let b = prev[i] as i32;
                let c = if i >= bpp { prev[i - bpp] as i32 } else { 0 };
                line[i] = line[i].wrapping_add(paeth(a, b, c) as u8);
            }
        }
        other => return png_err(format!("unknown scanline filter type {other}")),
    }
    Ok(())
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

/// Extract sample `index` (0-based within the pixel) of pixel `col`
/// from an unfiltered scanline, as the raw integer sample value.
fn sample(line: &[u8], col: usize, index: usize, channels: usize, bit_depth: u8) -> u32 {
    let bit_pos = (col * channels + index) * bit_depth as usize;
    match bit_depth {
        8 => line[bit_pos / 8] as u32,
        16 => {
            let i = bit_pos / 8;
            u16::from_be_bytes([line[i], line[i + 1]]) as u32
        }
        depth => {
            // Sub-byte samples are packed most-significant-bit first.
            let byte = line[bit_pos / 8];
            let shift = 8 - depth as usize - (bit_pos % 8);
            ((byte >> shift) & ((1u16 << depth) - 1) as u8) as u32
        }
    }
}

fn pixel_gray(
    header: &Header,
    palette: &[[u8; 3]],
    trns_alpha: &[u8],
    trns_sample: Option<&[u16]>,
    line: &[u8],
    col: usize,
) -> Result<f32> {
    let channels = header.color.channels();
    let depth = header.bit_depth;
    let max = ((1u32 << depth) - 1) as f32;
    let s = |index: usize| sample(line, col, index, channels, depth);
    let (gray, alpha) = match header.color {
        ColorType::Gray => {
            let v = s(0);
            let a = match trns_sample {
                Some(t) if t[0] as u32 == v => 0.0,
                _ => 1.0,
            };
            (v as f32 / max, a)
        }
        ColorType::GrayAlpha => (s(0) as f32 / max, s(1) as f32 / max),
        ColorType::Rgb => {
            let (r, g, b) = (s(0), s(1), s(2));
            let a = match trns_sample {
                Some(t) if t[0] as u32 == r && t[1] as u32 == g && t[2] as u32 == b => 0.0,
                _ => 1.0,
            };
            (
                (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32) / max,
                a,
            )
        }
        ColorType::Rgba => (
            (0.299 * s(0) as f32 + 0.587 * s(1) as f32 + 0.114 * s(2) as f32) / max,
            s(3) as f32 / max,
        ),
        ColorType::Palette => {
            let index = s(0) as usize;
            let Some(&[r, g, b]) = palette.get(index) else {
                return png_err(format!(
                    "palette index {index} out of range ({} entries)",
                    palette.len()
                ));
            };
            let a = trns_alpha.get(index).map_or(1.0, |&a| a as f32 / 255.0);
            (
                (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32) / 255.0,
                a,
            )
        }
    };
    // Composite onto white.
    Ok((gray * alpha + (1.0 - alpha)).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_known_vector() {
        // CRC-32 of "123456789" is the standard check value 0xCBF43926.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        // The IEND chunk CRC is a well-known constant.
        assert_eq!(crc32(b"IEND"), 0xAE42_6082);
    }

    #[test]
    fn rejects_non_png() {
        assert!(parse_png(b"P5\n1 1\n255\n\x00").is_err());
        assert!(parse_png(b"").is_err());
        assert!(!is_png(b"\x89PNG"));
    }
}
