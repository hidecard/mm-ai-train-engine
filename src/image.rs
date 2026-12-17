//! Grayscale image loading and synthetic shape data for the CNN.
//!
//! Supported formats (own std-only parsers, no image crate):
//! - PNG: see [`crate::png`] (gray/RGB/RGBA/palette/gray+alpha,
//!   1-16 bit, filters, Adam7; alpha composited onto white).
//! - PGM: `P2` (ASCII) and `P5` (binary), any maxval up to 65535.
//! - PPM: `P3` (ASCII) and `P6` (binary), converted to grayscale with
//!   the ITU-R BT.601 luma weights `0.299 R + 0.587 G + 0.114 B`.
//! - JPEG: see [`crate::jpeg`] (baseline and progressive Huffman).
//!
//! EXIF orientation (JPEG APP1 / PNG `eXIf`, tag `0x0112`) is applied
//! on load, so phone photos are seen upright by training/prediction;
//! orientations 5-8 swap width and height. Malformed EXIF is ignored
//! (pixels returned as stored) rather than failing the image.
//!
//! Pixels are normalized to `0.0..=1.0`. Datasets are **folder-per-class**:
//! one sub-directory per class, image files inside it:
//!
//! ```text
//! data/
//!   circle/  img001.png  img002.pgm ...
//!   square/  ...
//!   triangle/ ...
//! ```
//!
//! Class order is alphabetical by folder name; files are sorted by name,
//! so loading is deterministic. Every image is resized (bilinear) to the
//! model's fixed square input size — aspect ratio is not preserved.

use std::path::{Path, PathBuf};

use crate::error::{shape_err, Error, Result};
use crate::rng::Rng;

/// A grayscale image, pixels normalized to `0.0..=1.0`, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct GrayImage {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<f32>,
}

impl GrayImage {
    pub fn new(width: usize, height: usize, pixels: Vec<f32>) -> Result<Self> {
        // Checked: dimensions may come from a file header.
        let expected = width.checked_mul(height);
        if width == 0 || height == 0 || expected != Some(pixels.len()) {
            return shape_err(format!(
                "image {width}x{height} needs {} pixels, got {}",
                expected
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "an overflowing number of".into()),
                pixels.len()
            ));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Bilinear resize to `size x size` (aspect ratio not preserved).
    pub fn resized_square(&self, size: usize) -> GrayImage {
        if self.width == size && self.height == size {
            return self.clone();
        }
        let mut pixels = vec![0.0f32; size * size];
        for oy in 0..size {
            // Map output pixel centers back into source coordinates.
            let sy = (oy as f32 + 0.5) * self.height as f32 / size as f32 - 0.5;
            let y0 = sy.floor().clamp(0.0, (self.height - 1) as f32) as usize;
            let y1 = (y0 + 1).min(self.height - 1);
            let fy = (sy - y0 as f32).clamp(0.0, 1.0);
            for ox in 0..size {
                let sx = (ox as f32 + 0.5) * self.width as f32 / size as f32 - 0.5;
                let x0 = sx.floor().clamp(0.0, (self.width - 1) as f32) as usize;
                let x1 = (x0 + 1).min(self.width - 1);
                let fx = (sx - x0 as f32).clamp(0.0, 1.0);
                let top = self.pixels[y0 * self.width + x0] * (1.0 - fx)
                    + self.pixels[y0 * self.width + x1] * fx;
                let bottom = self.pixels[y1 * self.width + x0] * (1.0 - fx)
                    + self.pixels[y1 * self.width + x1] * fx;
                pixels[oy * size + ox] = top * (1.0 - fy) + bottom * fy;
            }
        }
        GrayImage {
            width: size,
            height: size,
            pixels,
        }
    }
}

// ------------------------------------------------------- EXIF orientation

/// Parse the EXIF orientation tag (`0x0112`, values 1..=8) from a TIFF
/// blob — the payload of a JPEG APP1 `Exif\0\0` segment (prefix
/// optional here) or a PNG `eXIf` chunk (bare TIFF). Both byte orders
/// are supported; IFD0 is searched first, then the Exif sub-IFD
/// (tag `0x8769`) if IFD0 has no orientation. Anything malformed or
/// out of range yields `None` (caller keeps pixels as stored) — EXIF
/// problems never fail an otherwise decodable image.
pub(crate) fn exif_orientation(tiff: &[u8]) -> Option<u8> {
    let tiff = tiff.strip_prefix(b"Exif\0\0").unwrap_or(tiff);
    let little = match tiff.get(..4)? {
        b"II\x2A\0" => true,
        b"MM\0\x2A" => false,
        _ => return None,
    };
    let u16_at = |off: usize| -> Option<u16> {
        let b = tiff.get(off..off.checked_add(2)?)?;
        Some(if little {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    };
    let u32_at = |off: usize| -> Option<u32> {
        let b = tiff.get(off..off.checked_add(4)?)?;
        Some(if little {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    // Scan one IFD: returns (orientation, exif_sub_ifd_offset).
    let scan_ifd = |off: usize| -> Option<(Option<u8>, Option<usize>)> {
        let count = u16_at(off)? as usize;
        let mut orientation = None;
        let mut sub_ifd = None;
        for i in 0..count {
            // Stop at a truncated entry, keeping anything already
            // found, rather than discarding the whole IFD.
            let Some(entry) = off
                .checked_add(2)
                .and_then(|o| i.checked_mul(12).and_then(|d| o.checked_add(d)))
            else {
                break;
            };
            if entry.checked_add(12).map_or(true, |end| end > tiff.len()) {
                break;
            }
            let tag = u16_at(entry)?;
            let typ = u16_at(entry + 2)?;
            let n = u32_at(entry + 4)?;
            match tag {
                0x0112 if orientation.is_none() => {
                    // SHORT (type 3) is the spec type; its value sits
                    // in the first two bytes of the value field in
                    // file byte order. Accept LONG (type 4) too, as
                    // some writers emit it.
                    let value = match (typ, n) {
                        (3, 1..) => u16_at(entry + 8)? as u32,
                        (4, 1) => u32_at(entry + 8)?,
                        _ => continue,
                    };
                    if (1..=8).contains(&value) {
                        orientation = Some(value as u8);
                    }
                }
                0x8769 if sub_ifd.is_none() && typ == 4 && n == 1 => {
                    sub_ifd = Some(u32_at(entry + 8)? as usize);
                }
                _ => {}
            }
        }
        Some((orientation, sub_ifd))
    };
    let ifd0 = u32_at(4)? as usize;
    let (orientation, sub_ifd) = scan_ifd(ifd0)?;
    if orientation.is_some() {
        return orientation;
    }
    // Follow the Exif sub-IFD once (guarding against a self-loop).
    let sub = sub_ifd.filter(|&s| s != ifd0)?;
    scan_ifd(sub)?.0
}

/// Apply an EXIF orientation (1..=8) so the image is upright:
/// 1 normal, 2 flip horizontal, 3 rotate 180, 4 flip vertical,
/// 5 transpose (main diagonal), 6 rotate 90 CW, 7 transverse
/// (anti-diagonal), 8 rotate 90 CCW. `None`/1/other returns the
/// image unchanged. Orientations 5-8 swap width and height.
pub(crate) fn apply_exif_orientation(image: GrayImage, orientation: Option<u8>) -> GrayImage {
    let orientation = match orientation {
        Some(o @ 2..=8) => o,
        _ => return image,
    };
    let (w, h) = (image.width, image.height);
    let (out_w, out_h) = if orientation >= 5 { (h, w) } else { (w, h) };
    let mut pixels = vec![0.0f32; out_w * out_h];
    for y in 0..out_h {
        for x in 0..out_w {
            // Destination (x, y) -> source coordinates.
            let (sx, sy) = match orientation {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                _ => (w - 1 - y, x), // 8
            };
            pixels[y * out_w + x] = image.pixels[sy * w + sx];
        }
    }
    GrayImage {
        width: out_w,
        height: out_h,
        pixels,
    }
}

fn image_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::ShapeMismatch(msg.into()))
}

/// Whitespace/comment-skipping tokenizer over the PNM header (and ASCII
/// raster). `#` starts a comment to end-of-line, per the Netpbm spec.
struct PnmReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> PnmReader<'a> {
    fn next_token(&mut self) -> Option<String> {
        loop {
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
            if self.pos < self.bytes.len() && self.bytes[self.pos] == b'#' {
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                    self.pos += 1;
                }
                continue;
            }
            break;
        }
        if self.pos >= self.bytes.len() {
            return None;
        }
        let start = self.pos;
        while self.pos < self.bytes.len()
            && !self.bytes[self.pos].is_ascii_whitespace()
            && self.bytes[self.pos] != b'#'
        {
            self.pos += 1;
        }
        Some(String::from_utf8_lossy(&self.bytes[start..self.pos]).into_owned())
    }

    fn next_usize(&mut self, what: &str) -> Result<usize> {
        let token = self
            .next_token()
            .ok_or_else(|| Error::ShapeMismatch(format!("image: missing {what}")))?;
        token
            .parse::<usize>()
            .map_err(|_| Error::ShapeMismatch(format!("image: bad {what} {token:?}")))
    }

    /// After the header, exactly one whitespace byte precedes a binary
    /// raster; `next_token` stopped on it, so step over it.
    fn binary_raster(&mut self) -> &'a [u8] {
        if self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
        &self.bytes[self.pos..]
    }
}

/// Parse a PGM (P2/P5) or PPM (P3/P6) image from bytes, as grayscale
/// normalized to `0.0..=1.0`.
pub fn parse_pnm(bytes: &[u8]) -> Result<GrayImage> {
    let mut reader = PnmReader { bytes, pos: 0 };
    let magic = reader
        .next_token()
        .ok_or_else(|| Error::ShapeMismatch("image: empty file".into()))?;
    let (color, binary) = match magic.as_str() {
        "P2" => (false, false),
        "P5" => (false, true),
        "P3" => (true, false),
        "P6" => (true, true),
        other => {
            return image_err(format!(
                "unsupported image format {other:?}: use PNG, PGM (P2/P5) or PPM (P3/P6)"
            ))
        }
    };
    let width = reader.next_usize("width")?;
    let height = reader.next_usize("height")?;
    let maxval = reader.next_usize("maxval")?;
    if width == 0 || height == 0 {
        return image_err(format!("image: bad dimensions {width}x{height}"));
    }
    if maxval == 0 || maxval > 65535 {
        return image_err(format!("image: bad maxval {maxval} (must be 1..=65535)"));
    }
    let channels = if color { 3 } else { 1 };
    // Checked + capped like PNG/JPEG: declared dimensions must not
    // overflow or force a huge allocation ahead of the raster.
    const MAX_PIXELS: usize = 64 * 1024 * 1024;
    let pixels = width.checked_mul(height).ok_or_else(|| {
        Error::ShapeMismatch(format!("image: dimensions {width}x{height} overflow"))
    })?;
    if pixels > MAX_PIXELS {
        return image_err(format!(
            "image: {width}x{height} too large (limit {MAX_PIXELS} pixels)"
        ));
    }
    let count = pixels * channels;
    let mut samples: Vec<f32> = Vec::new();
    if binary {
        let raster = reader.binary_raster();
        if maxval < 256 {
            if raster.len() < count {
                return image_err(format!(
                    "image: truncated raster ({} bytes, need {count})",
                    raster.len()
                ));
            }
            samples.reserve(count);
            samples.extend(raster[..count].iter().map(|&b| b as f32 / maxval as f32));
        } else {
            if raster.len() / 2 < count {
                return image_err(format!(
                    "image: truncated 16-bit raster ({} bytes, need {})",
                    raster.len(),
                    count * 2
                ));
            }
            samples.reserve(count);
            for i in 0..count {
                let v = u16::from_be_bytes([raster[2 * i], raster[2 * i + 1]]);
                samples.push(v as f32 / maxval as f32);
            }
        }
    } else {
        // Each ASCII sample needs at least a digit plus a separator
        // in the input; don't reserve beyond what the file can hold.
        samples.reserve(count.min(bytes.len() / 2 + 1));
        for _ in 0..count {
            let value = reader.next_usize("pixel value")?;
            if value > maxval {
                return image_err(format!("image: pixel {value} exceeds maxval {maxval}"));
            }
            samples.push(value as f32 / maxval as f32);
        }
    }
    let pixels = if color {
        samples
            .chunks_exact(3)
            .map(|rgb| 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])
            .collect()
    } else {
        samples
    };
    GrayImage::new(width, height, pixels)
}

/// Load a PNG/JPEG/PGM/PPM image file as grayscale, EXIF orientation
/// applied (format sniffed from the file contents, not the extension).
pub fn load_image(path: impl AsRef<Path>) -> Result<GrayImage> {
    let bytes = std::fs::read(path.as_ref())?;
    parse_image(&bytes)
        .map_err(|e| Error::ShapeMismatch(format!("{}: {e}", path.as_ref().display())))
}

/// Parse PNG, JPEG or PNM (PGM/PPM) image bytes as grayscale.
pub fn parse_image(bytes: &[u8]) -> Result<GrayImage> {
    if crate::png::is_png(bytes) {
        crate::png::parse_png(bytes)
    } else if crate::jpeg::is_jpeg(bytes) {
        crate::jpeg::decode_jpeg(bytes)
    } else {
        parse_pnm(bytes)
    }
}

/// Write a grayscale image as binary PGM (P5, maxval 255).
pub fn save_pgm(path: impl AsRef<Path>, image: &GrayImage) -> Result<()> {
    let mut buf = format!("P5\n{} {}\n255\n", image.width, image.height).into_bytes();
    buf.extend(
        image
            .pixels
            .iter()
            .map(|&p| (p.clamp(0.0, 1.0) * 255.0).round() as u8),
    );
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, buf)?;
    Ok(())
}

/// A labeled image dataset at a fixed square size.
#[derive(Debug, Clone)]
pub struct ImageDataset {
    /// Square input size (images are `size x size`).
    pub size: usize,
    pub class_names: Vec<String>,
    /// Flat normalized pixels, one `size*size` row per image.
    pub images: Vec<Vec<f32>>,
    pub labels: Vec<usize>,
}

impl ImageDataset {
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    pub fn num_classes(&self) -> usize {
        self.class_names.len()
    }

    pub fn class_counts(&self) -> Vec<usize> {
        let mut counts = vec![0usize; self.class_names.len()];
        for &label in &self.labels {
            counts[label] += 1;
        }
        counts
    }
}

fn is_image_file(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        e.eq_ignore_ascii_case("png")
            || e.eq_ignore_ascii_case("jpg")
            || e.eq_ignore_ascii_case("jpeg")
            || e.eq_ignore_ascii_case("pgm")
            || e.eq_ignore_ascii_case("ppm")
    })
}

fn sorted_entries(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    Ok(entries)
}

/// Load a folder-per-class dataset: each sub-directory of `root` is a
/// class (alphabetical order), containing `.png`/`.pgm`/`.ppm` images
/// (formats may be mixed), resized
/// to `size x size` grayscale.
pub fn load_folder_dataset(root: impl AsRef<Path>, size: usize) -> Result<ImageDataset> {
    let root = root.as_ref();
    if !root.is_dir() {
        return image_err(format!(
            "{} is not a folder-per-class dataset directory \
             (expected one sub-folder per class with .png/.jpg/.jpeg/.pgm/.ppm images)",
            root.display()
        ));
    }
    let mut class_names = Vec::new();
    let mut images = Vec::new();
    let mut labels = Vec::new();
    for class_dir in sorted_entries(root)? {
        if !class_dir.is_dir() {
            continue;
        }
        let class_name = class_dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let label = class_names.len();
        let mut found = 0usize;
        for file in sorted_entries(&class_dir)? {
            if file.is_file() && is_image_file(&file) {
                let image = load_image(&file)?.resized_square(size);
                images.push(image.pixels);
                labels.push(label);
                found += 1;
            }
        }
        if found == 0 {
            return image_err(format!(
                "class folder {} has no .png/.jpg/.jpeg/.pgm/.ppm images",
                class_dir.display()
            ));
        }
        class_names.push(class_name);
    }
    if class_names.len() < 2 {
        return image_err(format!(
            "{}: need at least 2 class folders, found {}",
            root.display(),
            class_names.len()
        ));
    }
    Ok(ImageDataset {
        size,
        class_names,
        images,
        labels,
    })
}

// ------------------------------------------------------- synthetic shapes

/// Shapes drawn by [`synthetic_shapes`].
pub const SHAPE_CLASSES: [&str; 3] = ["circle", "square", "triangle"];

/// Generate a synthetic shapes dataset: bright filled circle / square /
/// triangle on a dark background with random position, size, brightness
/// and pixel noise. Deterministic for a fixed `seed`. `per_class` images
/// of each of the 3 classes at `size x size`.
pub fn synthetic_shapes(size: usize, per_class: usize, seed: u64) -> ImageDataset {
    let mut rng = Rng::new(seed);
    let mut images = Vec::with_capacity(per_class * 3);
    let mut labels = Vec::with_capacity(per_class * 3);
    for (label, _) in SHAPE_CLASSES.iter().enumerate() {
        for _ in 0..per_class {
            images.push(draw_shape(size, label, &mut rng));
            labels.push(label);
        }
    }
    ImageDataset {
        size,
        class_names: SHAPE_CLASSES.iter().map(|s| s.to_string()).collect(),
        images,
        labels,
    }
}

fn draw_shape(size: usize, label: usize, rng: &mut Rng) -> Vec<f32> {
    let s = size as f32;
    let cx = rng.uniform(0.35, 0.65) * s;
    let cy = rng.uniform(0.35, 0.65) * s;
    let r = rng.uniform(0.22, 0.36) * s;
    let brightness = rng.uniform(0.75, 1.0);
    let background = rng.uniform(0.0, 0.08);
    let mut pixels = vec![0.0f32; size * size];
    for y in 0..size {
        for x in 0..size {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let inside = match label {
                // circle
                0 => (px - cx) * (px - cx) + (py - cy) * (py - cy) <= r * r,
                // square
                1 => (px - cx).abs() <= r && (py - cy).abs() <= r,
                // triangle: apex top, base bottom (barycentric sign test)
                _ => {
                    let (ax, ay) = (cx, cy - r);
                    let (bx, by) = (cx - r, cy + r);
                    let (dx, dy) = (cx + r, cy + r);
                    let sign = |x1: f32, y1: f32, x2: f32, y2: f32| {
                        (px - x2) * (y1 - y2) - (x1 - x2) * (py - y2)
                    };
                    let d1 = sign(ax, ay, bx, by);
                    let d2 = sign(bx, by, dx, dy);
                    let d3 = sign(dx, dy, ax, ay);
                    let has_neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
                    let has_pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
                    !(has_neg && has_pos)
                }
            };
            let base = if inside { brightness } else { background };
            pixels[y * size + x] = (base + rng.uniform(-0.05, 0.05)).clamp(0.0, 1.0);
        }
    }
    pixels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_pgm_ascii_and_binary() {
        let ascii = parse_pnm(b"P2\n# comment\n3 2\n255\n0 128 255 255 128 0\n").unwrap();
        assert_eq!((ascii.width, ascii.height), (3, 2));
        assert!((ascii.pixels[1] - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(ascii.pixels[2], 1.0);

        let mut binary = b"P5\n3 2\n255\n".to_vec();
        binary.extend([0u8, 128, 255, 255, 128, 0]);
        assert_eq!(parse_pnm(&binary).unwrap(), ascii);

        // maxval scaling + 16-bit binary.
        let scaled = parse_pnm(b"P2\n2 1\n15\n15 3\n").unwrap();
        assert_eq!(scaled.pixels, vec![1.0, 0.2]);
        let mut wide = b"P5\n1 1\n65535\n".to_vec();
        wide.extend([0x80u8, 0x00]);
        let wide = parse_pnm(&wide).unwrap();
        assert!((wide.pixels[0] - 32768.0 / 65535.0).abs() < 1e-6);
    }

    #[test]
    fn parse_ppm_converts_to_grayscale() {
        // Pure red, green, blue, white at maxval 255.
        let img = parse_pnm(b"P3\n4 1\n255\n255 0 0  0 255 0  0 0 255  255 255 255\n").unwrap();
        assert!((img.pixels[0] - 0.299).abs() < 1e-6);
        assert!((img.pixels[1] - 0.587).abs() < 1e-6);
        assert!((img.pixels[2] - 0.114).abs() < 1e-6);
        assert!((img.pixels[3] - 1.0).abs() < 1e-6);

        let mut binary = b"P6\n1 1\n255\n".to_vec();
        binary.extend([255u8, 0, 0]);
        assert!((parse_pnm(&binary).unwrap().pixels[0] - 0.299).abs() < 1e-6);
    }

    #[test]
    fn parse_rejects_garbage_and_truncation() {
        assert!(parse_pnm(b"not an image").is_err());
        assert!(parse_pnm(b"P5\n4 4\n255\n\x01\x02").is_err());
        assert!(parse_pnm(b"P2\n2 2\n255\n1 2 3\n").is_err());
        assert!(parse_pnm(b"P2\n1 1\n0\n0\n").is_err());
        assert!(parse_pnm(b"").is_err());
    }

    #[test]
    fn resize_square_bilinear() {
        let img = GrayImage::new(2, 2, vec![0.0, 1.0, 1.0, 0.0]).unwrap();
        let big = img.resized_square(4);
        assert_eq!((big.width, big.height), (4, 4));
        assert!(big.pixels.iter().all(|p| (0.0..=1.0).contains(p)));
        // Same size is identity.
        assert_eq!(img.resized_square(2), img);
        // Downscale a constant image stays constant.
        let flat = GrayImage::new(8, 8, vec![0.5; 64]).unwrap();
        assert!(flat
            .resized_square(4)
            .pixels
            .iter()
            .all(|p| (*p - 0.5).abs() < 1e-6));
    }

    /// Minimal TIFF with one IFD0 orientation entry, either byte order.
    fn tiff_orientation(orientation: u16, little: bool) -> Vec<u8> {
        let mut t = Vec::new();
        let (u16b, u32b): (fn(u16) -> [u8; 2], fn(u32) -> [u8; 4]) = if little {
            (u16::to_le_bytes, u32::to_le_bytes)
        } else {
            (u16::to_be_bytes, u32::to_be_bytes)
        };
        t.extend_from_slice(if little { b"II" } else { b"MM" });
        t.extend_from_slice(&u16b(42));
        t.extend_from_slice(&u32b(8)); // IFD0 right after header
        t.extend_from_slice(&u16b(1)); // one entry
        t.extend_from_slice(&u16b(0x0112)); // orientation tag
        t.extend_from_slice(&u16b(3)); // SHORT
        t.extend_from_slice(&u32b(1)); // count
        t.extend_from_slice(&u16b(orientation));
        t.extend_from_slice(&[0, 0]); // value-field padding
        t.extend_from_slice(&u32b(0)); // next IFD
        t
    }

    #[test]
    fn exif_orientation_parses_both_endiannesses() {
        for orientation in 1..=8u16 {
            for little in [true, false] {
                let tiff = tiff_orientation(orientation, little);
                assert_eq!(
                    exif_orientation(&tiff),
                    Some(orientation as u8),
                    "orientation {orientation} little={little}"
                );
                // JPEG APP1 prefix form parses the same.
                let mut prefixed = b"Exif\0\0".to_vec();
                prefixed.extend_from_slice(&tiff);
                assert_eq!(exif_orientation(&prefixed), Some(orientation as u8));
            }
        }
        // Out-of-range values and garbage are ignored, never errors.
        assert_eq!(exif_orientation(&tiff_orientation(0, true)), None);
        assert_eq!(exif_orientation(&tiff_orientation(9, false)), None);
        assert_eq!(exif_orientation(b""), None);
        assert_eq!(exif_orientation(b"Exif\0\0garbage!"), None);
        assert_eq!(exif_orientation(b"II\x2A\0\xFF\xFF\xFF\xFF"), None);
        // Every truncation of a valid TIFF: None or the value, no panic.
        let tiff = tiff_orientation(6, true);
        for n in 0..tiff.len() {
            let _ = exif_orientation(&tiff[..n]);
        }
    }

    #[test]
    fn exif_orientation_transforms_all_eight() {
        // 3x2: a b c / d e f as 0..=5. Expected outputs derived by
        // hand from the EXIF orientation definitions.
        let img = || GrayImage::new(3, 2, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let expected: [(usize, usize, [f32; 6]); 8] = [
            (3, 2, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]), // 1 normal
            (3, 2, [2.0, 1.0, 0.0, 5.0, 4.0, 3.0]), // 2 flip horizontal
            (3, 2, [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]), // 3 rotate 180
            (3, 2, [3.0, 4.0, 5.0, 0.0, 1.0, 2.0]), // 4 flip vertical
            (2, 3, [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]), // 5 transpose
            (2, 3, [3.0, 0.0, 4.0, 1.0, 5.0, 2.0]), // 6 rotate 90 CW
            (2, 3, [5.0, 2.0, 4.0, 1.0, 3.0, 0.0]), // 7 transverse
            (2, 3, [2.0, 5.0, 1.0, 4.0, 0.0, 3.0]), // 8 rotate 90 CCW
        ];
        for (i, (w, h, pixels)) in expected.iter().enumerate() {
            let out = apply_exif_orientation(img(), Some(i as u8 + 1));
            assert_eq!((out.width, out.height), (*w, *h), "orientation {}", i + 1);
            assert_eq!(out.pixels, pixels.to_vec(), "orientation {}", i + 1);
        }
        assert_eq!(apply_exif_orientation(img(), None), img());
        assert_eq!(apply_exif_orientation(img(), Some(0)), img());
        assert_eq!(apply_exif_orientation(img(), Some(9)), img());
    }

    #[test]
    fn synthetic_shapes_deterministic_and_balanced() {
        let a = synthetic_shapes(16, 5, 42);
        let b = synthetic_shapes(16, 5, 42);
        assert_eq!(a.images, b.images);
        assert_eq!(a.class_counts(), vec![5, 5, 5]);
        assert_eq!(a.class_names, vec!["circle", "square", "triangle"]);
        // Shapes are bright on dark: mean well above background, below full.
        for image in &a.images {
            let mean = image.iter().sum::<f32>() / image.len() as f32;
            assert!((0.05..0.6).contains(&mean), "mean {mean}");
        }
    }
}
