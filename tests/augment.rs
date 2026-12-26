//! Image augmentation tests: op correctness (flip/shift/photometric/
//! rotate/crop), determinism, label preservation, config caps, and a
//! CNN accuracy check — training with shift augmentation must hold up
//! on a shifted held-out set at least as well as plain training.

use mm_ai_train_engine::augment::{
    adjust_brightness_contrast, augment_dataset, augment_image, crop_resize, flip_horizontal,
    rotate, shift, AugmentConfig, MAX_COPIES_PER_IMAGE,
};
use mm_ai_train_engine::cnn::{Cnn, CnnConfig};
use mm_ai_train_engine::image::{GrayImage, ImageDataset};
use mm_ai_train_engine::rng::Rng;

fn gray(width: usize, height: usize, pixels: Vec<f32>) -> GrayImage {
    GrayImage::new(width, height, pixels).unwrap()
}

/// Config with every op off; tests enable one op at a time.
fn off() -> AugmentConfig {
    AugmentConfig {
        flip: false,
        max_shift: 0,
        brightness: 0.0,
        contrast: 0.0,
        max_rotation_deg: 0.0,
        crop_fraction: 0.0,
        seed: 42,
        copies_per_image: 1,
    }
}

#[test]
fn flip_horizontal_mirrors_asymmetric_pattern() {
    // 3x2, every pixel distinct so a wrong axis cannot pass.
    let img = gray(3, 2, vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0]);
    let flipped = flip_horizontal(&img);
    assert_eq!((flipped.width, flipped.height), (3, 2));
    assert_eq!(flipped.pixels, vec![0.4, 0.2, 0.0, 1.0, 0.8, 0.6]);
    // Flipping twice is the identity.
    assert_eq!(flip_horizontal(&flipped), img);
}

#[test]
fn shift_moves_pixel_and_replicates_edge() {
    // Single bright pixel at (1, 1) in a 4x4 dark image.
    let mut pixels = vec![0.0f32; 16];
    pixels[1 * 4 + 1] = 1.0;
    let img = gray(4, 4, pixels);

    let moved = shift(&img, 2, 1);
    assert_eq!(moved.pixels[2 * 4 + 3], 1.0, "pixel lands at (3, 2)");
    assert_eq!(moved.pixels.iter().filter(|&&p| p == 1.0).count(), 1);
    assert_eq!(moved.pixels[1 * 4 + 1], 0.0, "origin vacated");

    let moved = shift(&img, -1, -1);
    assert_eq!(moved.pixels[0], 1.0, "pixel lands at (0, 0)");

    // Edge replication: shifting right smears the left column into the
    // vacated strip instead of leaving a constant band.
    let img = gray(3, 1, vec![0.9, 0.5, 0.1]);
    assert_eq!(shift(&img, 1, 0).pixels, vec![0.9, 0.9, 0.5]);
    assert_eq!(shift(&img, -1, 0).pixels, vec![0.5, 0.1, 0.1]);
    // Same vertically.
    let img = gray(1, 3, vec![0.9, 0.5, 0.1]);
    assert_eq!(shift(&img, 0, 1).pixels, vec![0.9, 0.9, 0.5]);
    // Zero shift is the identity.
    assert_eq!(shift(&img, 0, 0), img);
}

#[test]
fn brightness_and_contrast_scale_and_clamp() {
    let img = gray(4, 1, vec![0.0, 0.25, 0.5, 0.9]);

    // Brightness x2 clamps at 1.0, keeps 0 at 0.
    let bright = adjust_brightness_contrast(&img, 2.0, 1.0);
    assert_eq!(bright.pixels, vec![0.0, 0.5, 1.0, 1.0]);

    // Brightness x0.5 halves everything.
    let dark = adjust_brightness_contrast(&img, 0.5, 1.0);
    assert_eq!(dark.pixels, vec![0.0, 0.125, 0.25, 0.45]);

    // Contrast x2 pivots around 0.5 and clamps both ends.
    let contrast = adjust_brightness_contrast(&img, 1.0, 2.0);
    assert_eq!(contrast.pixels, vec![0.0, 0.0, 0.5, 1.0]);

    // Identity factors change nothing.
    assert_eq!(adjust_brightness_contrast(&img, 1.0, 1.0), img);
}

#[test]
fn rotate_zero_is_identity_and_180_flips_both_axes() {
    let img = gray(3, 2, vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0]);
    assert_eq!(rotate(&img, 0.0), img);
    // 180 degrees maps pixel centers onto pixel centers, so bilinear
    // sampling is exact: full reversal.
    let rotated = rotate(&img, 180.0);
    for (got, want) in rotated.pixels.iter().zip([1.0, 0.8, 0.6, 0.4, 0.2, 0.0]) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
    // A small rotation keeps dims and range, and actually moves mass.
    let small = rotate(&img, 10.0);
    assert_eq!((small.width, small.height), (3, 2));
    assert!(small.pixels.iter().all(|p| (0.0..=1.0).contains(p)));
    assert_ne!(small.pixels, img.pixels);
}

#[test]
fn crop_resize_full_frame_identity_and_quadrant_upscale() {
    // 2x2: dark / bright on top, mid / black below.
    let img = gray(2, 2, vec![0.0, 1.0, 0.5, 0.0]);
    assert_eq!(crop_resize(&img, 0, 0, 2, 2), img);
    // Cropping the single bright pixel and resizing back fills the
    // frame with it (edge replication).
    let zoomed = crop_resize(&img, 1, 0, 1, 1);
    assert_eq!(zoomed.pixels, vec![1.0, 1.0, 1.0, 1.0]);
    // Out-of-range crop parameters clamp instead of panicking.
    let clamped = crop_resize(&img, 99, 99, 99, 99);
    assert_eq!(clamped, img);
}

#[test]
fn augment_image_is_deterministic_for_a_seed() {
    let img = gray(
        8,
        8,
        (0..64).map(|i| (i % 7) as f32 / 6.0).collect::<Vec<_>>(),
    );
    let cfg = AugmentConfig {
        copies_per_image: 4,
        ..AugmentConfig::default()
    };
    let a = augment_image(&img, &cfg, &mut Rng::new(cfg.seed));
    let b = augment_image(&img, &cfg, &mut Rng::new(cfg.seed));
    assert_eq!(a, b, "same seed, same augmented copy");
    assert_eq!((a.width, a.height), (8, 8));
    assert!(a.pixels.iter().all(|p| (0.0..=1.0).contains(p)));

    let c = augment_image(&img, &cfg, &mut Rng::new(cfg.seed + 1));
    assert_ne!(a.pixels, c.pixels, "different seed, different copy");

    // Everything off = identity copy.
    let identity = augment_image(&img, &off(), &mut Rng::new(1));
    assert_eq!(identity, img);
}

fn small_dataset() -> ImageDataset {
    // 3 classes x 4 images of 4x4, pixel value encodes the label.
    let mut images = Vec::new();
    let mut labels = Vec::new();
    for label in 0..3usize {
        for i in 0..4usize {
            let base = label as f32 * 0.3 + i as f32 * 0.01;
            images.push(vec![base; 16]);
            labels.push(label);
        }
    }
    ImageDataset {
        size: 4,
        class_names: vec!["a".into(), "b".into(), "c".into()],
        images,
        labels,
    }
}

#[test]
fn augment_dataset_preserves_labels_and_expands_size() {
    let dataset = small_dataset();
    let cfg = AugmentConfig {
        max_shift: 1,
        brightness: 0.2,
        copies_per_image: 3,
        seed: 7,
        ..off()
    };
    let expanded = augment_dataset(&dataset, &cfg).unwrap();

    // Originals kept + 3 copies each: 12 * 4 = 48.
    assert_eq!(expanded.len(), dataset.len() * (1 + cfg.copies_per_image));
    assert_eq!(expanded.size, dataset.size);
    assert_eq!(expanded.class_names, dataset.class_names);
    // Class balance scales exactly.
    assert_eq!(expanded.class_counts(), vec![16, 16, 16]);

    // Grouped layout: original first, then its copies, same label.
    for (i, (image, &label)) in dataset.images.iter().zip(&dataset.labels).enumerate() {
        let group = i * (1 + cfg.copies_per_image);
        assert_eq!(&expanded.images[group], image, "original {i} kept verbatim");
        for copy in 0..=cfg.copies_per_image {
            assert_eq!(expanded.labels[group + copy], label);
            assert_eq!(expanded.images[group + copy].len(), 16);
            assert!(expanded.images[group + copy]
                .iter()
                .all(|p| (0.0..=1.0).contains(p)));
        }
    }

    // Deterministic: same seed expands identically, another differs.
    let again = augment_dataset(&dataset, &cfg).unwrap();
    assert_eq!(expanded.images, again.images);
    assert_eq!(expanded.labels, again.labels);
    let other = augment_dataset(
        &dataset,
        &AugmentConfig {
            seed: cfg.seed + 1,
            ..cfg
        },
    )
    .unwrap();
    assert_ne!(expanded.images, other.images);
}

#[test]
fn augment_dataset_rejects_out_of_range_config() {
    let dataset = small_dataset();
    for cfg in [
        AugmentConfig {
            copies_per_image: 0,
            ..off()
        },
        AugmentConfig {
            copies_per_image: MAX_COPIES_PER_IMAGE + 1,
            ..off()
        },
        AugmentConfig {
            max_shift: -1,
            ..off()
        },
        AugmentConfig {
            brightness: 1.5,
            ..off()
        },
        AugmentConfig {
            contrast: f32::NAN,
            ..off()
        },
        AugmentConfig {
            max_rotation_deg: 90.0,
            ..off()
        },
        AugmentConfig {
            crop_fraction: 0.2,
            ..off()
        },
    ] {
        assert!(cfg.validate().is_err(), "config {cfg:?} must be rejected");
        assert!(augment_dataset(&dataset, &cfg).is_err());
    }
    // The cap itself is allowed.
    let at_cap = AugmentConfig {
        copies_per_image: MAX_COPIES_PER_IMAGE,
        ..off()
    };
    let expanded = augment_dataset(&dataset, &at_cap).unwrap();
    assert_eq!(expanded.len(), dataset.len() * (1 + MAX_COPIES_PER_IMAGE));

    // Malformed dataset rows are rejected, not panicked on.
    let mut bad = small_dataset();
    bad.images[0].pop();
    assert!(augment_dataset(&bad, &off()).is_err());
}

/// Centered circle/square/triangle images (16x16) with small radius /
/// brightness variation and deterministic pixel noise. Training data
/// is centered; the held-out set is the same distribution shifted, so
/// only augmentation teaches the model that position can move.
fn centered_shapes(per_class: usize) -> ImageDataset {
    let size = 16usize;
    let mut images = Vec::new();
    let mut labels = Vec::new();
    for label in 0..3usize {
        for i in 0..per_class {
            let r = 4.0 + (i % 3) as f32 * 0.5;
            let brightness = 0.85 + (i % 3) as f32 * 0.05;
            let (cx, cy) = (7.5f32, 7.5f32);
            let mut pixels = vec![0.0f32; size * size];
            for y in 0..size {
                for x in 0..size {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let inside = match label {
                        0 => (px - cx).powi(2) + (py - cy).powi(2) <= r * r,
                        1 => (px - cx).abs() <= r && (py - cy).abs() <= r,
                        _ => {
                            // Triangle: apex top, base bottom.
                            py <= cy + r && py >= cy - r && (px - cx).abs() <= (py - (cy - r)) / 2.0
                        }
                    };
                    let noise = ((x * 7 + y * 13 + i * 17) % 5) as f32 * 0.01 - 0.02;
                    let base = if inside { brightness } else { 0.02 };
                    pixels[y * size + x] = (base + noise).clamp(0.0, 1.0);
                }
            }
            images.push(pixels);
            labels.push(label);
        }
    }
    ImageDataset {
        size,
        class_names: vec!["circle".into(), "square".into(), "triangle".into()],
        images,
        labels,
    }
}

#[test]
fn augmented_training_holds_up_on_shifted_held_out() {
    let train = centered_shapes(24);
    // Held out: same shapes, every image shifted right 3 / down 2.
    let held = centered_shapes(20);
    let shifted = ImageDataset {
        size: held.size,
        class_names: held.class_names.clone(),
        images: held
            .images
            .iter()
            .map(|pixels| {
                shift(
                    &GrayImage {
                        width: held.size,
                        height: held.size,
                        pixels: pixels.clone(),
                    },
                    3,
                    2,
                )
                .pixels
            })
            .collect(),
        labels: held.labels.clone(),
    };

    let cfg = AugmentConfig {
        flip: true,
        max_shift: 3,
        brightness: 0.1,
        contrast: 0.1,
        max_rotation_deg: 0.0,
        crop_fraction: 0.0,
        seed: 99,
        copies_per_image: 4,
    };
    let augmented = augment_dataset(&train, &cfg).unwrap();
    assert_eq!(augmented.len(), train.len() * 5);

    let config = CnnConfig {
        input_size: 16,
        channels1: 6,
        channels2: 12,
        num_classes: 3,
    };
    // Same init seed, same epochs; only the training data differs.
    let mut plain = Cnn::new(config, &mut Rng::new(42)).unwrap();
    plain
        .train(&train, 12, 32, 0.005, 42, |_, _, _| {})
        .unwrap();
    let plain_acc = plain.accuracy(&shifted).unwrap();

    let mut aug = Cnn::new(config, &mut Rng::new(42)).unwrap();
    aug.train(&augmented, 12, 32, 0.005, 42, |_, _, _| {})
        .unwrap();
    let aug_acc = aug.accuracy(&shifted).unwrap();

    assert!(
        aug_acc >= 0.90,
        "augmented model on shifted held-out: {aug_acc} (plain {plain_acc})"
    );
    assert!(
        aug_acc >= plain_acc,
        "augmented {aug_acc} should be >= plain {plain_acc} on shifted held-out"
    );
}
