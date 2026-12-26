# GRU forecast, FLAC audio, Pages demo, icon, crates.io (v1.5)

Engine 1.5.0, app 1.12.0.

## GRU forecast

`train-forecast --model gru` က single-layer GRU အစစ်ကို train ပါတယ်
(ကိုယ်တိုင်ရေး၊ window တစ်လျှောက် BPTT၊ AdamW)။ Default က
`--model mlp` အတိုင်းပါ။ GRU `--hidden` က width တစ်ခုတည်း
(default 32)။ Validation နဲ့ naive baseline တူတူမို့ တိုက်ရိုက်
နှိုင်းယှဉ်လို့ရပါတယ်။ GRU ပိုနှေးပါတယ်။ `mmte-forecast` GGUF
ထဲမှာပဲ သိမ်းပြီး အဟောင်း GGUF တွေ MLP အဖြစ် load ရပါတယ်။
App Forecast mode မှာ MLP/GRU toggle ပါပါတယ်။

## FLAC audio

`train-audio` folder နဲ့ `predict-audio --input` မှာ `.wav` အပြင်
`.flac` လည်း ရပါပြီ (ကိုယ်တိုင်ရေး FLAC decoder၊ CRC စစ်ပြီး)။
App picker တွေလည်း `.wav`/`.flac` ရပါတယ်။ Ogg-FLAC/MP3/OGG/M4A
မရပါ — အရင် convert လုပ်ပါ။

## WASM demo (GitHub Pages)

`.github/workflows/pages.yml` က wasm build ပြီး `web/` ကို Pages
တင်ပေးပါတယ်။ တစ်ကြိမ်တည်း owner လုပ်ရမှာ: Settings → Pages →
Source: **GitHub Actions**။ Page မှာ EN/မြန်မာ toggle နဲ့ Web
Worker (cancel + 120s timeout) ပါပါတယ်။

## Icon + iOS FFI

Icon အစစ် (Android/iOS/macOS/Windows) — `scripts/generate-icons.py`
နဲ့ ပြန်ထုတ်လို့ရပါတယ်။ `scripts/build-ios-ffi.sh` က Mac ပေါ်မှာ
iOS staticlib build/stage လုပ်ဖို့ပါ၊ Mac မှာ မစမ်းရသေးပါ၊
`app/ios` က link မလုပ်ရသေးလို့ Dart fallback ပဲ သုံးနေပါတယ်။

## crates.io

Metadata ပြည့်စုံပြီး `cargo package` verify အောင်ပါတယ်။
Publish မလုပ်ရသေးပါ — owner ရဲ့ crates.io account လိုပါတယ်။

## CI

`onnx-verify` နဲ့ `ios` job တွေ required gate ဖြစ်ပါပြီ။
