# Model formats: GGUF, quantization, ONNX

[Docs index](../README.md) · [မြန်မာ](../my/05-model-formats.md)

Every model file is self-contained: weights + architecture + feature
names + normalization stats + output spec (classes / output names),
and for text models the tokenizer too. The format is chosen by the
`--out` extension at train time, and `export` converts between them:

```sh
mm-ai-train export --model my-model.bin --out my-model.json
mm-ai-train export --model qa-model.bin --out qa-model.gguf
mm-ai-train export --model model.bin    --out model.onnx
```

| Extension | Format | Notes |
|---|---|---|
| `.bin` (or anything else) | own binary | compact, platform-independent little-endian; carries resume state for MLP checkpoints |
| `.json` | human-readable JSON | weights + metadata; same format the Flutter app exports, so models move between app and CLI |
| `.gguf` | GGUF v3 container | see below; optional Q8_0/Q4_0 quantization |
| `.onnx` | ONNX graph | MLP only, export-only (this engine does not load ONNX) |

`predict`, `inspect`, `bot`, `chat`, `serve` and `telegram` load
`.bin`, `.json` and `.gguf` interchangeably.

## GGUF

The writer/reader is our own std-only GGUF v3 implementation: header,
typed metadata (`general.architecture`, `general.name`,
`mmte-gpt.context_length` / `embedding_length` / `block_count` /
`attention.head_count`, `tokenizer.ggml.merges`, class/feature names,
standardization stats), tensor infos, 32-byte alignment, tensor data.
Round-trips produce identical predictions/answers (tested).

**Honest limit:** GGUF is the container format; our architecture is
custom (`mmte-mlp` / `mmte-gpt` / `mmte-cnn`), so llama.cpp and other
GGUF runners will **not** run these files — this engine reads and
writes them. We do not claim llama.cpp compatibility.

## Quantization: Q8_0 and Q4_0

```sh
mm-ai-train export --model qa-model.bin --out qa-model-q8.gguf --quantize q8_0
mm-ai-train export --model qa-model.bin --out qa-model-q4.gguf --quantize q4_0
```

- `q8_0` writes real GGUF Q8_0 blocks (32 values, f16 scale + i8
  quants): weights shrink ~3.8× with a small accuracy loss. This is
  the safer default when you want a smaller file.
- `q4_0` writes Q4_0 blocks (f16 scale + packed 4-bit nibbles):
  smaller still, lossier.
- `f32` (the default) keeps full precision.

Quantization requires a `.gguf` output. This engine reads quantized
files back transparently — `chat --model qa-model-q8.gguf` just works.
Check the trade-off on your own model before shipping a quantized
file: compare `predict`/`chat` answers against the f32 original.

## ONNX export (MLP)

```sh
mm-ai-train export --model model.bin --out model.onnx
mm-ai-train export --model model.bin --out model.onnx --softmax true
```

Our own protobuf writer emits a standard ONNX graph (ir 7, opset 13,
`Gemm` + activation nodes; `--softmax true` appends `Softmax` for
classification probabilities, the default output is raw
logits/regression values). `--format onnx` is accepted as an
alternative to the `.onnx` extension.

Two things to know before feeding the graph:

- Input is the **raw feature vector in training order** — feature
  normalization and names are **not** in the graph. Apply the model's
  mean/std yourself first (see `inspect`).
- MLP only (no GPT/CNN), f32 only, and `--quantize` does not apply.
  The export is validated by parsing the graph back with our own
  reader and matching `predict` outputs; it is not yet checked with
  onnxruntime in CI.
