# စတင်အသုံးပြုခြင်း

[Docs index](../README.md) · [English](../en/01-getting-started.md)

Mm AI Train Engine ဆိုတာ ကိုယ့်ဒေတာနဲ့ ကိုယ့် machine ပေါ်မှာပဲ AI model
အသေးလေးတွေ train လို့ရတဲ့ tool ပါ။ CSV/JSONL/SQLite ကနေ tabular MLP
model၊ text သို့မဟုတ် Q&A အတွဲတွေကနေ tiny GPT၊ image folder တွေကနေ
small CNN train လို့ရပါတယ်။ Tensor core, autodiff, tokenizer, file parser,
checkpoint format အားလုံးကို pure Rust (`std` ပဲ) နဲ့ အစကနေ ကိုယ်တိုင်
ရေးထားတာပါ။ Framework မသုံးပါဘူး၊ API key မလိုပါဘူး၊ train/predict
အတွက် network လည်း မလိုပါဘူး။

## Download လုပ်ရန်

Release build တွေကို GitHub Releases မှာ တင်ထားပါတယ်။

- `mm-ai-train-windows-x64.zip` — Windows အတွက် CLI
- `mm-ai-train-macos-arm64.tar.gz` — macOS (Apple silicon) အတွက် CLI
- `mm-ai-train-linux-x64.tar.gz` — Linux အတွက် CLI
- `mm-ai-train-android.apk` — Android အတွက် Flutter app
- `SHA256SUMS` — အထက်ပါ file အားလုံးရဲ့ checksum

Archive ကို ဖြည်ပြီး အထဲက `mm-ai-train` binary ကို run ပါ (Windows မှာ
`mm-ai-train.exe`)။ Android APK က debug-signed ဖြစ်လို့ (ကန့်သတ်ချက်တွေကို
[README](../../README.md#honest-limits) မှာ ကြည့်ပါ) Android က browser/file
manager ကနေ install လုပ်ခွင့် တောင်းပါလိမ့်မယ်။

## Source ကနေ build လုပ်ရန်

Rust toolchain (1.70 နှင့်အထက်) လိုပါတယ်။ Windows / macOS / Linux
အားလုံးမှာ command အတူတူပါပဲ။

```sh
git clone https://github.com/hidecard/mm-ai-train-engine
cd mm-ai-train-engine
cargo build --release
# binary: target/release/mm-ai-train   (Windows မှာ mm-ai-train.exe)
cargo test   # unit + gradient check + CLI end-to-end test များ
```

Flutter app က `app/` ထဲမှာ ရှိပါတယ်။ [Flutter app လမ်းညွှန်](07-flutter-app.md)
ကို ကြည့်ပါ။

## တစ်မိနစ်အတွင်း ပထမဆုံး model

Repo ထဲမှာ `examples/` sample data ပါပြီးသားမို့ ဒီ command တွေ တန်းပြီး
အလုပ်လုပ်ပါတယ်။

```sh
mm-ai-train train --data examples/sample.csv --label label \
  --classes "alpha,beta,gamma" --epochs 60 --hidden 16,8 \
  --out my-model.bin

mm-ai-train inspect --model my-model.bin
mm-ai-train predict --model my-model.bin --input "-2,-2"
# input [-2,-2] -> prediction: alpha (probabilities: alpha=0.9999, ...)

mm-ai-train bot --model my-model.bin   # terminal bot အနေနဲ့ စမ်းရန်
```

Output နဲ့ save မယ့်နေရာကို ကိုယ်တိုင် ရွေးလို့ရပါတယ်။ `--classes` က class
နာမည်တွေ၊ `--output-name` က regression output နာမည်၊ `--out` က ကြိုက်တဲ့
path ပေးလို့ရပါတယ် — `.json` ဆို လူဖတ်လို့ရတဲ့ JSON၊ `.gguf` ဆို GGUF v3
container၊ ကျန်တာဆို binary format သိမ်းပေးပါတယ်။ Parent folder တွေ
မရှိရင် ဆောက်ပေးပါတယ်။

ကိုယ့်ဒေတာ မလိုဘဲ စမ်းလို့ရတဲ့ demo နှစ်ခုလည်း ရှိပါတယ်။

```sh
mm-ai-train demo         # XOR problem ကို အစအဆုံး train ပြတဲ့ demo
mm-ai-train demo-image   # synthetic shapes (circle/square/triangle) CNN
```

## Install မှန်မမှန် စစ်ရန် — `doctor` နှင့် `bench`

```sh
mm-ai-train doctor       # version, feature စာရင်း, self-check ၅ ခု
mm-ai-train bench --quick  # train/predict/generate/export speed တိုင်းရန်
mm-ai-train bench          # --full: အကြိမ်များများ တိုင်းလို့ နံပါတ် ပိုငြိမ်ပါတယ်
```

`doctor` က တကယ့် check တွေ run ပါတယ် (MLP training, GPT generation,
GGUF round-trip, မြန်မာ tokenizer, CNN forward) ပြီးတော့ PASS/FAIL ကို
အချိန်နဲ့တကွ ပြပေးပါတယ်။ Check တစ်ခုခု fail ရင် exit code non-zero ပါ။
`bench` က ဒီ machine ရဲ့ speed ကို model အသေးလေးတွေနဲ့ တိုင်းပေးပါတယ် —
release build နဲ့ တိုင်းပါ၊ debug build က အများကြီး နှေးပါတယ်။

## Shell completion နဲ့ config file

```sh
mm-ai-train completions bash > ~/.local/share/bash-completion/completions/mm-ai-train
mm-ai-train completions zsh  > ~/.zfunc/_mm-ai-train
mm-ai-train completions fish > ~/.config/fish/completions/mm-ai-train.fish
```

Training command တွေ (`train`, `train-text`, `train-image`,
`demo-image`) က `--config file` (ဒါမှမဟုတ် `MM_AI_TRAIN_CONFIG`
environment variable) လက်ခံပါတယ်။ `key = value` ပုံစံနဲ့ default
သတ်မှတ်နိုင်ပြီး key က `--` မပါတဲ့ flag နာမည်ပါ။ `[train]` လို
section က global key ကို override လုပ်ပြီး command line flag က
အမြဲအနိုင်ရပါတယ်။ Sample file ကို `mm-ai-train train --help` မှာ
ကြည့်ပါ။

## နောက်ထပ် ဘာဆက်လုပ်မလဲ

- ဇယားထဲက နံပါတ်တွေ → [Tabular model များ](02-tabular.md)
- မေးခွန်း/အဖြေ သို့မဟုတ် raw text → [Text model များ](03-text-gpt.md)
- Folder ထဲက ဓာတ်ပုံတွေ → [Image model များ](04-image-cnn.md)
- Model file မျှဝေချင်/သေးချင်ရင် → [Model format များ](05-model-formats.md)
- Model ကို လူတွေရှေ့ တင်ချင်ရင် → [Bot များ](06-bots.md)
- ဖုန်းပေါ်မှာ train ချင်ရင် → [Flutter app](07-flutter-app.md)

Command တိုင်းမှာ help ပါပါတယ်။ `mm-ai-train --help` က command စာရင်း၊
`mm-ai-train <command> --help` က option အတိအကျနဲ့ default တန်ဖိုးတွေကို
English + မြန်မာ နှစ်ဘာသာနဲ့ ပြပေးပါတယ်။
