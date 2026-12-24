# Audio model များ — log-mel classifier

[Docs index](../README.md) · [English](../en/11-audio.md)

`train-audio` က အသံတိုလေးတွေအတွက် classifier အသေးလေးကို train
ပေးပါတယ် — ပြောထားတဲ့ စကားလုံးတွေ၊ အသံမြည်သံတွေ၊ alarm သံတွေ၊
တိရစ္ဆာန်အသံတွေလိုမျိုးပါ။ Clip တစ်ခုချင်းစီကို **log-mel feature**
(speech model တွေ သုံးတဲ့ feature မိသားစုနဲ့ အတူတူပါပဲ) ပြောင်းပြီး
ကျန်တာအားလုံးလိုပဲ autodiff tape ပေါ်မှာ အစကနေ ရေးထားတဲ့ MLP
အသေးလေးနဲ့ classify လုပ်ပါတယ်။ Download မလို၊ API key မလို၊
အပြည့်အဝ offline ပါ။

## Feature တွေ အလုပ်လုပ်ပုံ

WAV clip တစ်ခုက ပုံသေ pipeline တစ်ခုကို ဖြတ်သွားပါတယ်။

1. WAV ကို mono sample တွေအဖြစ် decode လုပ်ပါတယ် (stereo ဆို
   downmix လုပ်ပါတယ်)။
2. အသံလှိုင်းကို တိုပြီး ထပ်နေတဲ့ window (frame) လေးတွေအဖြစ်
   ဖြတ်ပါတယ်။
3. Frame တစ်ခုချင်းစီအတွက် spectrum (FFT) တွက်ပြီး **mel filter**
   အစုတစ်ခုကို ဖြတ်ပေးပါတယ် — လူ့နားက အသံအနိမ့်အမြင့်ကို
   ခံစားရသလိုမျိုး နေရာချထားတဲ့ frequency band တွေဖြစ်ပြီး
   frequency နိမ့်တဲ့ဘက်မှာ ပိုစိပ်ပါတယ်။
4. Band တစ်ခုချင်းစီရဲ့ energy ကို logarithm ယူလိုက်တာက
   **log-mel** spectrogram ပါ။
5. Frame တွေကို ပုံသေအရွယ်အစား feature vector တစ်ခုအဖြစ်
   အကျဉ်းချုပ်ပြီး MLP က classify လုပ်ပါတယ်။

`predict-audio` ကလည်း pipeline အတူတူကိုပဲ သုံးလို့ training နဲ့
prediction က feature အတူတူကိုပဲ အမြဲ မြင်ရပါတယ်။

## ရတဲ့ WAV format

**WAV ပဲ ရပါတယ်။** Uncompressed PCM WAV file တွေကို support
လုပ်ပါတယ် — recorder နဲ့ editor တိုင်း export လုပ်လို့ရတဲ့
format ပါ။ Mono ရော stereo ရော ရပါတယ် (stereo ကို mono အဖြစ်
downmix လုပ်ပါတယ်)။ 8 kHz, 16 kHz, 22.05 kHz, 44.1 kHz, 48 kHz
လို အသုံးများတဲ့ sample rate တွေ ရပါတယ်။ ရလဒ်အကောင်းဆုံးအတွက်
dataset တစ်ခုလုံးမှာ sample rate တစ်ခုတည်းကို သုံးပါ။

MP3, OGG, M4A/AAC, FLAC တွေကို decode **မလုပ်ပါ**။ Audio editor
တစ်ခုခုနဲ့ အရင် WAV ပြောင်းပါ (ဥပမာ Audacity ရဲ့ *Export as WAV*၊
ဒါမှမဟုတ် `ffmpeg -i clip.mp3 clip.wav`)။

## ကိုယ့် clip တွေနဲ့ train ရန်

ဒေတာက **folder-per-class** ပုံစံပါ — class တစ်ခုကို sub-folder
တစ်ခု၊ အထဲမှာ `.wav` clip တွေ ထည့်ပါ။ Image training နဲ့
layout အတူတူပါပဲ။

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

Class နာမည်တွေက folder နာမည်တွေကနေ ရပါတယ်။ အသံက အလယ်လောက်မှာ
ရှိနေတဲ့ clip တိုတိုတွေ (0.5–3 စက္ကန့်လောက်) က အကောင်းဆုံးပါ။
Class တိုင်းကို ပုံစံတူ record လုပ်ပါ/ဖြတ်ပါ။ တိတ်ဆိတ်မှု/ဆူညံသံကို
ပါ သိစေချင်ရင် နောက်ခံအသံပဲပါတဲ့ clip တွေကို class သီးခြားအဖြစ်
ထည့်ထားပါ။

## Training option များ

| Flag | အဓိပ္ပာယ် |
|---|---|
| `--data <dir>` | folder-per-class dataset directory |
| `--epochs <n>` | training epoch အရေအတွက် |
| `--hidden <n>` | MLP classifier ရဲ့ hidden unit အရေအတွက် |
| `--out <model.gguf>` | train ပြီးသား model သိမ်းမယ့်နေရာ |
| `--model <model.gguf>` | (predict) load လုပ်မယ့် train ပြီးသား model |
| `--input <file.wav>` | (predict) classify လုပ်မယ့် WAV clip |

`--out` က extension အလိုက် format ရွေးပေးပါတယ် (`.json`, `.gguf`
ဒါမှမဟုတ် binary)။ `inspect` နဲ့ `export` ကလည်း audio model
တွေအတွက် ရပါတယ်။

## App ထဲမှာ

Flutter app မှာ tabular, text, image တွေနဲ့အတူ **audio mode**
ပါပါတယ်။ Folder-per-class dataset တစ်ခု ရွေးပါ (ဒါမှမဟုတ် class
အလိုက် clip တိုတိုတွေ record လုပ်ပါ)၊ device ပေါ်မှာပဲ train
လုပ်ပြီး clip အသစ်တစ်ခုကို classify လုပ်ကာ ခန့်မှန်းထားတဲ့ class
နဲ့ probability တွေကို ကြည့်ပါ။ Train ပြီးသား model က ကျန်တဲ့
model တွေလိုပဲ model library ထဲ သိမ်းထားပါတယ်။

## ရိုးသားတဲ့ ကန့်သတ်ချက်များ

- **WAV ပဲ ရပါတယ်** — MP3/OGG/M4A/FLAC decode မလုပ်ပါ။ အရင်
  ပြောင်းပါ။
- ဒါက **model အသေးလေး**ပါ — ပုံသေ log-mel အကျဉ်းချုပ် + MLP
  အသေးလေး၊ CPU single-threaded ပါ။ တိုပြီး ကွဲပြားတဲ့ အသံတွေနဲ့
  ပြောထားတဲ့ စကားလုံး အနည်းငယ်အတွက် သင့်တော်ပါတယ် — speech
  recognition (စာသားပြောင်းခြင်း)၊ ပြောသူ ခွဲခြားခြင်း၊ ဂီတ
  ခွဲခြမ်းစိတ်ဖြာခြင်းအတွက် မဟုတ်ပါ။
- အရမ်းရှည်တဲ့ recording တွေကို တစ်ခုလုံးအဖြစ် အကျဉ်းချုပ်လို့
  အရှည်တူတဲ့ clip တွေနဲ့ပဲ train/predict လုပ်ပါ။ Streaming ဒါမှမဟုတ်
  wake-word detection မပါပါ။
- တိကျမှုက record လုပ်တဲ့ အခြေအနေ တသမတ်တည်း ရှိမှုပေါ် အများကြီး
  မူတည်ပါတယ် — microphone, အကွာအဝေး၊ နောက်ခံဆူညံသံတွေက
  training နဲ့ အသုံးပြုချိန်မှာ ကိုက်ညီနေသင့်ပါတယ်။
