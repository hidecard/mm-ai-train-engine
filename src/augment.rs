//! Image data augmentation for the CNN: own std-only implementations
//! over [`GrayImage`] (pixels normalized to `0.0..=1.0`, row-major).
//!
//! Ops: horizontal flip, integer shift, brightness/contrast scaling,
//! small rotation (bilinear), and random crop + resize back to the
//! original size (bilinear). Every op preserves the image dimensions
//! and clamps pixels back into `0.0..=1.0`, so an augmented image can
//! be fed to the CNN exactly like an original.
//!
//! Edge handling is **replicate** (clamp-to-edge) everywhere: pixels
//! that would come from outside the image take the nearest edge
//! pixel's value. For a shift this smears the border row/column into
//! the vacated strip instead of introducing a black/white band the
//! model could learn as an artifact; rotation and crop-resize sample
//! with the same clamp.
//!
//! [`augment_dataset`] expands an [`ImageDataset`] offline: each
//! original image is kept, followed by `copies_per_image` augmented
//! copies carrying the same label. Generation is deterministic for a
//! fixed [`AugmentConfig::seed`] (one [`Rng`] stream, images processed
//! in dataset order).
//!
//! Note on flip: horizontal flip is only label-preserving for classes
//! that are mirror-invariant (shapes, most objects/photos). Disable it
//! (`flip: false`) for digits, letters, or other chiral classes.

use crate::error::{shape_err, Result};
use crate::image::{GrayImage, ImageDataset};
use crate::rng::Rng;

/// Hard cap on augmented copies per original image, so a stray config
/// value cannot expand a dataset (and training time / memory) without
/// bound. `copies_per_image` must be in `1..=MAX_COPIES_PER_IMAGE`.
pub const MAX_COPIES_PER_IMAGE: usize = 16;

/// Augmentation settings. Ranges are *maximum deviations*: each copy
/// samples uniformly inside the range, so e.g. `brightness: 0.2`
/// scales pixels by a factor drawn from `0.8..=1.2`.
///
/// A zero range (or `flip: false`) disables that op.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AugmentConfig {
    /// Flip horizontally with probability 0.5 per copy.
    pub flip: bool,
    /// Integer shift bound in pixels: `dx, dy` are drawn uniformly
    /// from `-max_shift..=max_shift` (then clamped so at least one
    /// source column/row stays in frame). `0` disables shifting.
    pub max_shift: i32,
    /// Brightness scale deviation: factor in
    /// `1.0 - brightness ..= 1.0 + brightness`. Must be in `0.0..=1.0`.
    pub brightness: f32,
    /// Contrast scale deviation around mid-gray (0.5): factor in
    /// `1.0 - contrast ..= 1.0 + contrast`. Must be in `0.0..=1.0`.
    pub contrast: f32,
    /// Rotation bound in degrees: angle drawn uniformly from
    /// `-max_rotation_deg..=max_rotation_deg` (positive = clockwise).
    /// Must be in `0.0..=45.0`; `0.0` disables rotation.
    pub max_rotation_deg: f32,
    /// Random-crop lower bound as a fraction of the image size: the
    /// crop side scale is drawn from `crop_fraction..=1.0`, cropped at
    /// a random offset, then resized back to the original size.
    /// `0.0` disables cropping; otherwise must be in `0.5..=1.0`.
    pub crop_fraction: f32,
    /// Seed for the augmentation RNG stream (deterministic expansion).
    pub seed: u64,
    /// Augmented copies added per original image (originals are always
    /// kept, so the expanded size is `len * (1 + copies_per_image)`).
    /// Must be in `1..=MAX_COPIES_PER_IMAGE`.
    pub copies_per_image: usize,
}

impl Default for AugmentConfig {
    /// Sensible defaults for small grayscale classification datasets:
    /// flip, shift up to 2 px, +/-20% brightness/contrast, rotate up
    /// to 10 degrees, crop down to 85%, 3 copies per image.
    fn default() -> Self {
        Self {
            flip: true,
            max_shift: 2,
            brightness: 0.2,
            contrast: 0.2,
            max_rotation_deg: 10.0,
            crop_fraction: 0.85,
            seed: 42,
            copies_per_image: 3,
        }
    }
}

impl AugmentConfig {
    /// Reject out-of-range settings instead of silently producing a
    /// degenerate or unbounded dataset.
    pub fn validate(&self) -> Result<()> {
        if self.copies_per_image == 0 || self.copies_per_image > MAX_COPIES_PER_IMAGE {
            return shape_err(format!(
                "augment copies_per_image {} out of range 1..={MAX_COPIES_PER_IMAGE}",
                self.copies_per_image
            ));
        }
        if !(0..=1024).contains(&self.max_shift) {
            return shape_err(format!(
                "augment max_shift {} out of range 0..=1024",
                self.max_shift
            ));
        }
        for (name, value) in [("brightness", self.brightness), ("contrast", self.contrast)] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return shape_err(format!("augment {name} {value} out of range 0.0..=1.0"));
            }
        }
        if !self.max_rotation_deg.is_finite() || !(0.0..=45.0).contains(&self.max_rotation_deg) {
            return shape_err(format!(
                "augment max_rotation_deg {} out of range 0.0..=45.0",
                self.max_rotation_deg
            ));
        }
        if !self.crop_fraction.is_finite()
            || !(self.crop_fraction == 0.0 || (0.5..=1.0).contains(&self.crop_fraction))
        {
            return shape_err(format!(
                "augment crop_fraction {} must be 0.0 (off) or in 0.5..=1.0",
                self.crop_fraction
            ));
        }
        Ok(())
    }
}

/// Bilinear sample at fractional `(x, y)` with clamp-to-edge
/// (replicate) handling outside the image.
fn sample_bilinear(image: &GrayImage, x: f32, y: f32) -> f32 {
    let max_x = (image.width - 1) as f32;
    let max_y = (image.height - 1) as f32;
    let x = x.clamp(0.0, max_x);
    let y = y.clamp(0.0, max_y);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(image.width - 1);
    let y1 = (y0 + 1).min(image.height - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let top =
        image.pixels[y0 * image.width + x0] * (1.0 - fx) + image.pixels[y0 * image.width + x1] * fx;
    let bottom =
        image.pixels[y1 * image.width + x0] * (1.0 - fx) + image.pixels[y1 * image.width + x1] * fx;
    top * (1.0 - fy) + bottom * fy
}

fn clamped(pixels: Vec<f32>) -> Vec<f32> {
    pixels.into_iter().map(|p| p.clamp(0.0, 1.0)).collect()
}

/// Mirror left-right: `out(x, y) = in(width - 1 - x, y)`.
pub fn flip_horizontal(image: &GrayImage) -> GrayImage {
    let mut pixels = vec![0.0f32; image.pixels.len()];
    for y in 0..image.height {
        for x in 0..image.width {
            pixels[y * image.width + x] = image.pixels[y * image.width + (image.width - 1 - x)];
        }
    }
    GrayImage {
        width: image.width,
        height: image.height,
        pixels,
    }
}

/// Translate content by `(dx, dy)` pixels (positive `dx` moves right,
/// positive `dy` moves down). Vacated border strips are filled by
/// **edge replication**: `out(x, y) = in(clamp(x - dx), clamp(y - dy))`,
/// so the nearest edge row/column smears into the gap rather than a
/// constant band appearing. Content shifted past the opposite edge is
/// cropped away.
pub fn shift(image: &GrayImage, dx: i32, dy: i32) -> GrayImage {
    let max_x = image.width as i32 - 1;
    let max_y = image.height as i32 - 1;
    let mut pixels = vec![0.0f32; image.pixels.len()];
    for y in 0..image.height {
        let sy = (y as i32 - dy).clamp(0, max_y) as usize;
        for x in 0..image.width {
            let sx = (x as i32 - dx).clamp(0, max_x) as usize;
            pixels[y * image.width + x] = image.pixels[sy * image.width + sx];
        }
    }
    GrayImage {
        width: image.width,
        height: image.height,
        pixels,
    }
}

/// Scale brightness and contrast, clamping to `0.0..=1.0`:
/// `out = clamp(((p - 0.5) * contrast_factor + 0.5) * brightness_factor)`.
/// Contrast pivots around mid-gray (0.5); a factor of 1.0 is identity
/// for either parameter. Non-finite factors are treated as 1.0.
pub fn adjust_brightness_contrast(
    image: &GrayImage,
    brightness_factor: f32,
    contrast_factor: f32,
) -> GrayImage {
    let brightness = if brightness_factor.is_finite() {
        brightness_factor.max(0.0)
    } else {
        1.0
    };
    let contrast = if contrast_factor.is_finite() {
        contrast_factor.max(0.0)
    } else {
        1.0
    };
    let pixels = image
        .pixels
        .iter()
        .map(|&p| ((p - 0.5) * contrast + 0.5) * brightness)
        .collect();
    GrayImage {
        width: image.width,
        height: image.height,
        pixels: clamped(pixels),
    }
}

/// Rotate content by `degrees` around the image center (positive =
/// clockwise as viewed, since y grows downward), bilinear resampling
/// with edge replication for corners that map outside the source.
/// `0.0` (or a non-finite angle) is the identity.
pub fn rotate(image: &GrayImage, degrees: f32) -> GrayImage {
    if !degrees.is_finite() || degrees == 0.0 {
        return image.clone();
    }
    let theta = degrees.to_radians();
    let (sin, cos) = theta.sin_cos();
    let cx = (image.width - 1) as f32 / 2.0;
    let cy = (image.height - 1) as f32 / 2.0;
    let mut pixels = vec![0.0f32; image.pixels.len()];
    for y in 0..image.height {
        for x in 0..image.width {
            // Inverse rotation: destination offset -> source offset.
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let sx = cx + cos * dx + sin * dy;
            let sy = cy - sin * dx + cos * dy;
            pixels[y * image.width + x] = sample_bilinear(image, sx, sy);
        }
    }
    GrayImage {
        width: image.width,
        height: image.height,
        pixels: clamped(pixels),
    }
}

/// Crop the `crop_width x crop_height` rectangle at `(x0, y0)` and
/// bilinear-resize it back to the original image size. Out-of-range
/// crop parameters are clamped into the image; a full-frame crop is
/// the identity.
pub fn crop_resize(
    image: &GrayImage,
    x0: usize,
    y0: usize,
    crop_width: usize,
    crop_height: usize,
) -> GrayImage {
    let crop_width = crop_width.clamp(1, image.width);
    let crop_height = crop_height.clamp(1, image.height);
    let x0 = x0.min(image.width - crop_width);
    let y0 = y0.min(image.height - crop_height);
    if x0 == 0 && y0 == 0 && crop_width == image.width && crop_height == image.height {
        return image.clone();
    }
    let mut pixels = vec![0.0f32; image.pixels.len()];
    for y in 0..image.height {
        // Map output pixel centers into the crop rectangle, clamped
        // to the crop itself so bilinear sampling never bleeds in
        // pixels from outside the cropped region.
        let sy = (y0 as f32 + (y as f32 + 0.5) * crop_height as f32 / image.height as f32 - 0.5)
            .clamp(y0 as f32, (y0 + crop_height - 1) as f32);
        for x in 0..image.width {
            let sx = (x0 as f32 + (x as f32 + 0.5) * crop_width as f32 / image.width as f32 - 0.5)
                .clamp(x0 as f32, (x0 + crop_width - 1) as f32);
            pixels[y * image.width + x] = sample_bilinear(image, sx, sy);
        }
    }
    GrayImage {
        width: image.width,
        height: image.height,
        pixels: clamped(pixels),
    }
}

/// Produce one randomly augmented copy of `image` under `config`,
/// drawing from `rng`. Ops apply in a fixed order — random crop,
/// rotation, shift, flip, then brightness/contrast — and each enabled
/// op draws from `rng` in that order, so a fixed seed reproduces the
/// exact same copy. Out-of-range config values are clamped to the
/// valid ranges documented on [`AugmentConfig`] (use
/// [`AugmentConfig::validate`] / [`augment_dataset`] to reject them
/// instead). Dimensions are preserved; pixels stay in `0.0..=1.0`.
pub fn augment_image(image: &GrayImage, config: &AugmentConfig, rng: &mut Rng) -> GrayImage {
    let mut out = image.clone();

    // Random crop + resize back (zoom-in jitter).
    let crop_fraction = if config.crop_fraction.is_finite() {
        config.crop_fraction
    } else {
        0.0
    };
    if crop_fraction > 0.0 && crop_fraction < 1.0 {
        let scale = rng.uniform(crop_fraction.max(0.5), 1.0);
        let crop_width = ((image.width as f32 * scale).round() as usize).clamp(1, image.width);
        let crop_height = ((image.height as f32 * scale).round() as usize).clamp(1, image.height);
        let x0 = rng.below(image.width - crop_width + 1);
        let y0 = rng.below(image.height - crop_height + 1);
        out = crop_resize(&out, x0, y0, crop_width, crop_height);
    }

    // Small rotation.
    let max_rotation = if config.max_rotation_deg.is_finite() {
        config.max_rotation_deg.clamp(0.0, 45.0)
    } else {
        0.0
    };
    if max_rotation > 0.0 {
        let degrees = rng.uniform(-max_rotation, max_rotation);
        out = rotate(&out, degrees);
    }

    // Integer shift, clamped so content cannot leave the frame whole.
    let max_shift = config.max_shift.clamp(0, 1024);
    if max_shift > 0 {
        let span = (2 * max_shift + 1) as usize;
        let dx = rng.below(span) as i32 - max_shift;
        let dy = rng.below(span) as i32 - max_shift;
        let dx = dx.clamp(-(image.width as i32 - 1), image.width as i32 - 1);
        let dy = dy.clamp(-(image.height as i32 - 1), image.height as i32 - 1);
        out = shift(&out, dx, dy);
    }

    // Horizontal flip with probability 0.5.
    if config.flip && rng.next_f32() < 0.5 {
        out = flip_horizontal(&out);
    }

    // Brightness / contrast scaling.
    let deviation = |value: f32| {
        if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let brightness_dev = deviation(config.brightness);
    let contrast_dev = deviation(config.contrast);
    if brightness_dev > 0.0 || contrast_dev > 0.0 {
        let brightness_factor = if brightness_dev > 0.0 {
            rng.uniform(1.0 - brightness_dev, 1.0 + brightness_dev)
        } else {
            1.0
        };
        let contrast_factor = if contrast_dev > 0.0 {
            rng.uniform(1.0 - contrast_dev, 1.0 + contrast_dev)
        } else {
            1.0
        };
        out = adjust_brightness_contrast(&out, brightness_factor, contrast_factor);
    }

    out
}

/// Expand `dataset` with augmented copies: for each original image, in
/// dataset order, the output holds the original followed by
/// `config.copies_per_image` augmented copies with the same label.
/// `size` and `class_names` are carried over unchanged, so class
/// counts scale by exactly `1 + copies_per_image` and the result can
/// be handed straight to `Cnn::train`. Deterministic for a fixed
/// `config.seed`.
///
/// Errors if the config is out of range (including
/// `copies_per_image > MAX_COPIES_PER_IMAGE`) or the dataset rows do
/// not match `size x size` / the label list.
pub fn augment_dataset(dataset: &ImageDataset, config: &AugmentConfig) -> Result<ImageDataset> {
    config.validate()?;
    if dataset.images.len() != dataset.labels.len() {
        return shape_err(format!(
            "augment dataset: {} images but {} labels",
            dataset.images.len(),
            dataset.labels.len()
        ));
    }
    let row_len = dataset.size.checked_mul(dataset.size).ok_or_else(|| {
        crate::error::Error::ShapeMismatch(format!(
            "augment dataset: size {} overflows",
            dataset.size
        ))
    })?;
    if dataset.size == 0 {
        return shape_err("augment dataset: size is 0");
    }
    for (i, (image, &label)) in dataset.images.iter().zip(&dataset.labels).enumerate() {
        if image.len() != row_len {
            return shape_err(format!(
                "augment dataset: image {i} has {} pixels, expected {row_len} ({}x{})",
                image.len(),
                dataset.size,
                dataset.size
            ));
        }
        if label >= dataset.class_names.len() {
            return shape_err(format!(
                "augment dataset: label {label} of image {i} has no class name ({} classes)",
                dataset.class_names.len()
            ));
        }
    }

    let per_image = config.copies_per_image + 1;
    let total = dataset.len().checked_mul(per_image).ok_or_else(|| {
        crate::error::Error::ShapeMismatch("augment dataset: expanded size overflows".into())
    })?;
    let mut images = Vec::with_capacity(total);
    let mut labels = Vec::with_capacity(total);
    let mut rng = Rng::new(config.seed);
    for (image, &label) in dataset.images.iter().zip(&dataset.labels) {
        images.push(image.clone());
        labels.push(label);
        let original = GrayImage {
            width: dataset.size,
            height: dataset.size,
            pixels: image.clone(),
        };
        for _ in 0..config.copies_per_image {
            images.push(augment_image(&original, config, &mut rng).pixels);
            labels.push(label);
        }
    }
    Ok(ImageDataset {
        size: dataset.size,
        class_names: dataset.class_names.clone(),
        images,
        labels,
    })
}
