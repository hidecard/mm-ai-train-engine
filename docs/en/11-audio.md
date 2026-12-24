# Audio models: log-mel classifier

[Docs index](../README.md) · [မြန်မာ](../my/11-audio.md)

`train-audio` trains a small classifier for short sound clips — spoken
words, tones, alarms, animal sounds and similar. Each clip is turned
into **log-mel features** (the same family of features speech models
use) and classified by a small MLP trained from scratch on the same
autodiff tape as everything else. No downloads, no API key, fully
offline.

## How the features work

A WAV clip goes through a fixed pipeline:

1. Decode the WAV to mono samples (stereo is downmixed).
2. Slice the signal into short overlapping windows (frames).
3. For each frame compute a spectrum (FFT), then pass it through a
   bank of **mel filters** — frequency bands spaced the way human
   hearing perceives pitch, finer at low frequencies.
4. Take the logarithm of each band's energy: that is the **log-mel**
   spectrogram.
5. Summarise the frames into one fixed-size feature vector, which the
   MLP classifies.

`predict-audio` applies exactly the same pipeline, so training and
prediction always see identical features.

## Supported WAV format

**WAV only.** Uncompressed PCM WAV files are supported — the format
every recorder and editor can export. Mono and stereo both work
(stereo is downmixed to mono), at common sample rates such as
8 kHz, 16 kHz, 22.05 kHz, 44.1 kHz and 48 kHz; keep one sample rate
across a dataset for best results.

MP3, OGG, M4A/AAC and FLAC are **not** decoded. Convert them to WAV
first with any audio editor (for example Audacity's *Export as WAV*,
or `ffmpeg -i clip.mp3 clip.wav`).

## Train on your clips

Data is **folder-per-class** — one sub-folder per class, `.wav`
clips inside, the same layout as image training:

```text
data/
  yes/     yes01.wav  yes02.wav  ...
  no/      ...
  alarm/   ...
```

```sh
mm-ai-train train-audio --data data --epochs 60 --hidden 64 --out sounds.gguf
mm-ai-train predict-audio --model sounds.gguf --input test.wav
# input test.wav -> prediction: yes (probabilities: yes=0.9100, ...)
```

Class names come from the folder names. Short clips (about 0.5–3
seconds) with the sound roughly centred work best; record or trim
every class the same way, and include some background-only clips as
their own class if the model must recognise silence/noise.

## Training options

| Flag | Meaning |
|---|---|
| `--data <dir>` | folder-per-class dataset directory |
| `--epochs <n>` | training epochs |
| `--hidden <n>` | hidden units of the MLP classifier |
| `--out <model.gguf>` | where to save the trained model |
| `--model <model.gguf>` | (predict) trained model to load |
| `--input <file.wav>` | (predict) WAV clip to classify |

`--out` picks the format by extension (`.json`, `.gguf`, or binary),
and `inspect` / `export` work for audio models too.

## In the app

The Flutter app has an **audio mode** alongside tabular, text and
image: pick a folder-per-class dataset (or record short clips per
class), train on-device, then classify a new clip and see the
predicted class with probabilities. The trained model is saved to
the model library like every other model.

## Honest limits

- **WAV only** — no MP3/OGG/M4A/FLAC decoding; convert first.
- This is a **tiny model**: fixed log-mel summary + small MLP, CPU
  single-threaded. It suits short, distinct sounds and small
  vocabularies of spoken words — not speech recognition
  (transcription), speaker identification, or music analysis.
- Very long recordings are summarised as a whole, so train and
  predict on clips of similar length; there is no streaming or
  wake-word detection.
- Accuracy depends heavily on consistent recording conditions:
  microphone, distance and background noise should match between
  training and use.
