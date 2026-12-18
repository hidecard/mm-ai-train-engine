# Flutter app

[Docs index](../README.md) · [English](../en/07-flutter-app.md)

Android / Windows / macOS / Linux အတွက် Flutter codebase တစ်ခုတည်းပါ။
`app/` ထဲမှာ ရှိပါတယ်။ Light/dark က system အတိုင်း လိုက်ပါတယ်။ ဖုန်းမှာ
bottom navigation bar၊ desktop/window ကျယ်ရင် navigation rail ရပြီး page
ပြောင်းလည်း state မပျောက်ပါဘူး။ Training က device ပေါ်မှာပဲ တကယ် run
ပါတယ် — account မလို၊ API key မလို၊ offline ပါ။

## Train page

Mode သုံးခု ရှိပါတယ်။

- **Tabular (CSV)** — device storage ကနေ CSV file ရွေးပါ၊ ပါလာတဲ့ sample
  ကို load လုပ်ပါ၊ ဒါမှမဟုတ် CSV text paste လုပ်ပါ။ Row/column preview
  ကြည့်ပြီး label column, task (classification/regression), ကိုယ်ပိုင် class
  နာမည် သို့မဟုတ် output နာမည်, hidden units, epochs, learning rate
  ရွေးပါ။ Training က device ပေါ်မှာ run ပါတယ် (pure Dart MLP + Adam) —
  epoch loss/accuracy အရှင်၊ loss sparkline နဲ့ Stop button ပါပါတယ်။ App
  regression training က single-output ပါ (CLI က multi-output ရပါတယ်)။
- **Text Q&A** — `.jsonl`/`.txt` file paste လုပ်ပါ သို့မဟုတ် ရွေးပါ၊
  ဒါမှမဟုတ် ပါလာတဲ့ sample Q&A ကို load လုပ်ပြီး tiny GPT ကို Rust FFI
  engine ကနေ device ပေါ်မှာပဲ train ပါ (isolate ထဲမှာ run လို့ UI
  မရပ်ပါဘူး; data ≤ 256 KB, epochs ≤ 200, model အရွယ် ကန့်သတ်ထားပါတယ်)။
  ဒီ mode က ပါလာတဲ့ Rust library လိုပါတယ်။ Library မရှိရင် page က
  ဟန်မဆောင်ဘဲ မြန်မာ + English fallback ရှင်းရှင်း ပြပေးပါတယ် — အတု Dart
  GPT မရှိပါဘူး။
- **Image** — class ၂ ခုအထက် နာမည်ပေးပါ၊ class တစ်ခုချင်းစီအတွက်
  PNG/JPEG/PGM/PPM ပုံအများကြီး ရွေးပြီး tiny CNN ကို Rust FFI engine
  ကနေ device ပေါ်မှာပဲ train ပါ (isolate ထဲမှာ; ကန့်သတ်ချက် — ပုံ
  ≤ 500, decoded ≤ 16 MB, input 16/24/32× grayscale လေးထောင့် —
  အရောင်နဲ့ aspect ratio မသိမ်းပါ)။ ပါလာတဲ့ Rust library လိုပါတယ်။
  မရှိရင် page က မြန်မာ + English နဲ့ ရှင်းပြပါတယ် — အတု Dart CNN
  မရှိပါဘူး။

Train ပြီးရင် — **Use in Bot**, **Export model JSON** (clipboard ကို copy),
**Save model JSON file**, သို့မဟုတ် **Save GGUF file** (Rust FFI engine
ပါရင်၊ မပါရင် message ရှင်းရှင်းပြပြီး JSON fallback) ရွေးလို့ရပါတယ်။

## Bot page

Chat bubble တွေနဲ့ပါ။ Bot က မြန်မာ + English နှုတ်ဆက်ပြီး လက်ရှိ model,
task, class တွေ ပြပေးပါတယ်။

- Tabular model ဆိုရင် feature တစ်ခုချင်းကို နာမည်နဲ့ မေးပါတယ် (နံပါတ်
  မှန်မမှန် စစ်ပြီး မှားရင် ပြန်မေးပါတယ်)။ ပြီးရင် class နာမည် +
  probability bar တွေ၊ သို့မဟုတ် နာမည်ပေးထားတဲ့ regression တန်ဖိုး
  ဖြေပေးပါတယ်။
- Text model ဆိုရင် `.gguf` text model file ရွေးပြီး native library
  ပါတဲ့အခါ Rust engine ကနေ chat လို့ရပါတယ် (မပါရင် fallback ရှင်းရှင်း
  ပြပါတယ်)။
- Image model ဆိုရင် `.gguf` image model ရွေးပါ (သို့မဟုတ် Train /
  library ကနေ Use in Bot), ပြီးရင် predict လုပ်မယ့် ပုံကို ရွေးပါ —
  အဖြေမှာ class တစ်ခုချင်းရဲ့ probability bar တွေ ပြပေးပါတယ်။
- ကိုယ့် model ကို file ရွေးပြီး သို့မဟုတ် model JSON paste လုပ်ပြီး import
  လို့ရပါတယ်။

## Model library နှင့် settings

Train လုပ်ထားတဲ့/ import လုပ်ထားတဲ့ model တွေကို app ရဲ့ model library
ထဲမှာ သိမ်းထားလို့ အရင် train ထားတဲ့ model ကို ပြန် train စရာမလိုဘဲ Bot
page မှာ ပြန်ဖွင့်လို့၊ export လုပ်လို့၊ file အဖြစ် ပြန်သိမ်းလို့ ရပါတယ်။
Settings က app ကိုယ်ပိုင် preference တွေအတွက်ပါ (ဥပမာ ဘယ် engine
အလုပ်လုပ်နေလဲ၊ model တွေ ဘယ်လို သိမ်းလဲ)။ Model weight တွေကိုတော့
ဘယ်တော့မှ မပြောင်းပါဘူး — app က export လုပ်တဲ့ model file က CLI မှာလည်း
အတူတူပဲ အလုပ်လုပ်ပါတယ်။

## App ထဲက Rust engine (optional)

Native library (`libmm_ai_train_engine.so` / `.dylib` / `.dll`) ပါလာရင်
Bot page က `dart:ffi` ကနေ Rust core နဲ့ predict လုပ်ပြီး version ပါတဲ့
**Rust engine** chip ပြပေးပါတယ်။ Library မရှိရင် သို့မဟုတ် load မရရင်
**Dart engine** ပြပြီး အားလုံး pure-Dart engine နဲ့ ဆက်အလုပ်လုပ်ပါတယ်။
FFI က အပိုအားသာချက်သာ ဖြစ်ပြီး တစ်ခုတည်း ပျက်ရင် အားလုံးပျက်တဲ့ နေရာ
မဟုတ်ပါဘူး။ App CSV training က pure Dart ဖြစ်ပြီး app text Q&A training
ကတော့ Rust core မှာ run လို့ library လိုပါတယ်။

## Model တွေ app ↔ CLI ကူးလို့ရပါတယ်

Export လုပ်တဲ့ JSON က Rust CLI format အတူတူပဲ နှစ်ဖက်စလုံး ရပါတယ် — app
မှာ train ထားတဲ့ model ကို `mm-ai-train bot --model app-model.json` နဲ့
ဖွင့်လို့ရပြီး CLI train ထားတဲ့ model ကို app ထဲ import လို့ရပါတယ်။

## ကိုယ်တိုင် build လုပ်ရန်

```sh
cd app
flutter pub get
flutter run            # သို့မဟုတ်: flutter build apk / windows / macos / linux
flutter analyze && flutter test
```

Native library ကို `scripts/build-ffi.sh android|desktop` နဲ့ build ပါတယ်
(Android အတွက် `cargo-ndk` + NDK လိုပါတယ်; `.so` file တွေက
`app/android/app/src/main/jniLibs/<abi>/` ထဲ ရောက်ပြီး APK ထဲ ပါသွားပါတယ်)။
Library က pure Rust ပါ — `NEEDED` entry တွေက libc/libdl/libm ပဲ ဖြစ်ပြီး
`libc++_shared.so` ဘယ်တော့မှ မပါပါဘူး။

Owner က keystore မဖန်တီးရသေးခင် Release APK တွေက debug-signed
ဖြစ်နေပါမယ် — signing wiring အဆင်သင့်ရှိပြီး
(`app/android/key.properties`, [10-signing.md](10-signing.md) ကြည့်ပါ)
မရှိရင် debug signing ကို fallback လုပ်ပါတယ်။ Android က ထုံးစံအတိုင်း
"install from unknown source" prompt ပြပါလိမ့်မယ်။ Download ကို release
page က `SHA256SUMS` နဲ့ တိုက်စစ်ပါ။ Desktop build တွေမှာ Rust
library ကို `app/native/<platform>/` ထဲ stage လုပ်ထားရင် bundle
ပါသွားပါတယ် (CI/release က လုပ်ပေးပါတယ်); မပါရင်လည်း app က Dart
engine နဲ့ ဆက်အလုပ်လုပ်ပါတယ်။
