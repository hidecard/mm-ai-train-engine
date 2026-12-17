# Image models: small CNN

[Docs index](../README.md) · [မြန်မာ](../my/04-image-cnn.md)

`train-image` trains a small convolutional network
(conv3x3 → relu → maxpool, twice, + linear head) for grayscale image
classification, from scratch on the same autodiff tape as everything
else (conv2d/maxpool gradients are gradient-checked).

## Try it with no dataset

```sh
mm-ai-train demo-image
```

This generates synthetic shapes (circle / square / triangle, 16×16
grayscale), trains a CNN, and reports accuracy on held-out generated
shapes. `--epochs`, `--seed` and `--out <model.bin>` (also save the
trained model) are supported.

## Train on your images

Data is **folder-per-class** — one sub-folder per class, images inside:

```text
data/
  circle/    img001.png  img002.jpg  ...
  square/    ...
  triangle/  ...
```

```sh
mm-ai-train train-image --data data --epochs 30 --out shapes.bin
mm-ai-train predict-image --model shapes.bin --input test.png
# input test.png -> prediction: circle (probabilities: circle=0.9320, ...)
```

Class names come from the folder names, or your own via `--classes`
(comma-separated, in alphabetical folder order; the count must match
the class folders). A stratified held-out split reports validation
accuracy (`--val-split`, default 0.2; 0 disables; very small classes
stay entirely in train).

## Supported image formats

`.png` / `.jpg` / `.jpeg` / `.pgm` (P2/P5) / `.ppm` (P3/P6) — formats
may be mixed in one dataset. Both decoders are our own, std-only:

- **PNG**: grayscale/RGB/RGBA/palette/gray+alpha, 1–16 bit, all
  scanline filters, Adam7 interlace, CRC verified.
- **JPEG**: baseline and progressive (SOF2 spectral selection +
  successive approximation), grayscale + YCbCr color,
  4:4:4/4:2:2/4:2:0/4:1:1 sampling, restart markers.
  Arithmetic-coded, 12-bit and CMYK JPEGs give a clear error.
- **EXIF orientation** (JPEG APP1 / PNG eXIf, all 8 values) is applied
  on load, so phone photos train upright.

Color is converted to grayscale (BT.601 luma), alpha is composited
onto white, pixels are normalized to 0..1, and every image is
bilinear-resized to the model's square input size (`--size`, default
16). `predict-image` applies exactly the same pipeline.

## Training options

| Flag | Default | Meaning |
|---|---|---|
| `--epochs` | 30 | training epochs |
| `--size` | 16 | square input size (images resized to n×n) |
| `--channels` | `8,16` | conv channels of the two conv layers |
| `--classes` | folder names | custom class names |
| `--val-split` | 0.2 | held-out fraction per class |
| `--lr` | 0.005 | learning rate |
| `--batch` | 32 | batch size |
| `--seed` | 42 | random seed |

`--out` picks the format by extension (`.json`, `.gguf`, or binary).
`inspect` and `export` work for image models too.

## Honest limits

The model input is small grayscale: no color channels, no data
augmentation, a fixed two-conv architecture, CPU single-threaded, and
PNG gamma/color profiles are ignored. It suits simple shapes, symbols,
digits and similar small-image tasks — not photo recognition.
