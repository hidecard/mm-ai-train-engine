# Text models: tiny GPT

[Docs index](../README.md) · [မြန်မာ](../my/03-text-gpt.md)

`train-text` trains a small decoder-only Transformer (causal multi-head
attention, pre-LN blocks, GELU MLP) on your own text. A byte-level BPE
tokenizer is trained on your data and stored inside the model file, so
any UTF-8 works — English, Myanmar, emoji — with no unknown tokens.

Honest limit up front: this is a **tiny** CPU model (default ~170k
parameters) for learning and small personal datasets. It memorizes and
pattern-matches your data; it is not an LLM, and more epochs on a
laptop will not make it one. Bigger `--d-model`/`--layers` and more
data help, at CPU cost.

## Q&A chat model

One record per line in a `.jsonl` file:

```json
{"question": "What is the capital of Myanmar?", "answer": "The capital of Myanmar is Naypyidaw."}
```

```sh
mm-ai-train train-text --data examples/qa.jsonl --epochs 60 --out qa-model.bin
mm-ai-train chat --model qa-model.bin
```

```text
you: What is the capital of Myanmar?
bot: The capital of Myanmar is Naypyidaw.
you: မြန်မာနိုင်ငံ၏ အကြီးဆုံးမြို့က ဘာလဲ?
bot: မြန်မာနိုင်ငံ၏ အကြီးဆုံးမြို့သည် ရန်ကုန်မြို့ ဖြစ်သည်။
```

Q&A pairs are formatted as `Question: ...\nAnswer: ...` plus an
end-of-sequence token. By default `--mask-prompt true` computes the
training loss on answer tokens only, so the model spends its capacity
learning answers, not copying questions. Set `--mask-prompt false` to
train on the full sequence.

## Raw text model

```sh
mm-ai-train train-text --data examples/sample.txt --epochs 40 --out text-model.bin
mm-ai-train generate --model text-model.bin --prompt "The engine" --temperature 0
```

`.txt` is raw text; `.jsonl` may also hold `{"text": "..."}` documents.
`generate` continues a prompt; `chat` is the question/answer loop for
Q&A-trained models. Both accept `--tokens` (default 80),
`--temperature` (0 = greedy; defaults 0.8 for generate, 0.7 for chat),
`--top-k` (default 40, 0 = off) and `--seed` (default 42). Generation
uses a KV cache; sliding past the context length re-prefills.

## PDF input

Simple PDFs can be trained on directly, or extracted first:

```sh
mm-ai-train extract-pdf --input notes.pdf --out notes.txt
mm-ai-train train-text --data notes.pdf --out text-model.bin
```

Extraction is our own parser + DEFLATE decoder (FlateDecode streams,
Tj/TJ text operators). Honest limits: no OCR (scanned/image PDFs error
clearly), no ToUnicode CMap or custom font encodings (subsetted-font
glyphs can garble), no decryption, approximate layout. A raw PDF
teaches the model your text's style, not question answering — for chat
behaviour, turn the extracted text into Q&A JSONL pairs.

## Training options

| Flag | Default | Meaning |
|---|---|---|
| `--epochs` | 30 | training epochs |
| `--layers` | 2 | Transformer blocks |
| `--heads` | 4 | attention heads |
| `--d-model` | 64 | model width (must divide by heads) |
| `--context` | 64 | context length in tokens |
| `--vocab` | 512 | byte-BPE vocabulary size |
| `--lr` | 0.003 | learning rate |
| `--seed` | 42 | random seed |
| `--mask-prompt` | `true` | Q&A loss on answer tokens only |
| `--schedule` | `constant` | `constant` \| `cosine` \| `warmup-cosine` \| `step` |
| `--warmup` | 0 | LR warmup steps (`> 0` implies warmup-cosine) |
| `--min-lr-ratio` | 0.1 | LR floor as a fraction of `--lr` |
| `--clip` | 1.0 | gradient clipping max norm, 0 = off |

`--out` picks the format by extension: `.json` human-readable JSON,
`.gguf` GGUF v3 container, anything else binary. `inspect` and
`export` work for text models too, and a trained model can be served
on the web or Telegram — see [Bots](06-bots.md). The Flutter app can
also train a text Q&A model on-device; see the
[app guide](07-flutter-app.md).
