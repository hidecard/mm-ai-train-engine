# iOS CI first green, continue-on-error ဖြုတ်ပြီး version sweep (v2.9)

Engine 2.9.0, app 1.26.0။ Model format နဲ့ CLI behaviour ဘာမှ
မပြောင်းပါ။ iOS CI job က **CI run #316 မှာ ပထမဆုံး green**
ရပြီ — v2.8 late-failure hardening (chapter 27) က တကယ့် macOS
runner ပေါ်မှာ အလုပ်ဖြစ်သွားတာပါ။ ဒီ release က iOS failure
တွေကို ဖုံးထားတဲ့ mask ကို ဖြုတ်ပြီး version surface အားလုံးကို
engine 2.9.0 / app 1.26.0 / docs 28 chapters သို့ sweep
လုပ်တယ်။

## Green run က ဘာကို သက်သေပြလဲ

CI run #316 က pinned `macos-26` runner ပေါ်မှာ `ios` job
တစ်ခုလုံး အစအဆုံး pass ဖြစ်တယ် —

- Rust static library တွေကို `aarch64-apple-ios` (device) နဲ့
  `aarch64-apple-ios-sim` (arm64 simulator) အတွက် build + stage
  လုပ်ပြီး staged arch တွေကို `$ARCHS` နဲ့ တိုက်စစ်ပြီး၊
- `flutter pub get`, Podfile.lock handling ပါတဲ့ explicit
  verbose `pod install`, resolved build settings ပြပြီး၊
- `flutter build ios --simulator --debug --no-codesign` က Runner
  app ကို build လုပ်ပြီး၊
- nm check က `mmte_*` Rust export အားလုံး Runner ထဲမှာ defined
  symbol အဖြစ် link ဝင်နေကြောင်း အတည်ပြုတယ် (ဒါမှ Dart
  `DynamicLibrary.process()` က ရှာတွေ့မှာပါ)။

ဒါက v2.3–v2.8 failure chain ကို ပိတ်လိုက်တာပါ — default-Xcode
diagnostics (v2.5), arm64-simulator-only target များ (v2.6),
`bash scripts/...` invocation (v2.7), EXCLUDED_ARCHS + explicit
pods + named step များ (v2.8)။

## continue-on-error ဖြုတ်ပြီ

- **Job level: ဖြုတ်ပြီ။** `ios` job မှာ `continue-on-error:
  true` မရှိတော့ပါ — iOS fail ရင် workflow တစ်ခုလုံး fail
  ဖြစ်မယ်၊ ဖုံးထားမှာ မဟုတ်တော့ပါ။ ci.yml comment မှာ CI run
  #316 ကို ဖြုတ်ဖို့ အကြောင်းပြချက် green အဖြစ် မှတ်တမ်းတင်ထား
  တယ်။
- **Step level: diagnostics အတွက်သာ တမင် ဆက်ထားတယ်။**
  Toolchain-diagnostics နဲ့ resolved-build-settings step တွေက
  non-fatal ဆက်ဖြစ်တယ် — context print လုပ်ရုံသာ၊ build ကို
  ဘယ်တော့မှ gate မလုပ်ပါ။ တကယ့် build နဲ့ nm step တွေကသာ
  ဆုံးဖြတ်ပြီး red ဖြစ်ရင် failure summary + log artifact နဲ့
  ကျယ်ကျယ်လောင်လောင် fail မယ်။
- **Gate:** `scripts/check-ffi-symbols.py` က ci.yml ထဲမှာ
  job-level (4-space) `continue-on-error` ကို တားပြီး,
  diagnostics step-level နှစ်ခုတည်းသာ ရှိရမယ်, CI #316
  မှတ်တမ်း comment ထဲမှာ ပါရမယ်လို့ require လုပ်တယ်။
  Negative-test လုပ်ပြီး — job-level flag ပြန်ထည့်ရင် Linux
  ပေါ်မှာတင် gate fail ဖြစ်တယ်။
- Chapter 23 (EN+MY) မှာလည်း v2.4 စာသားက တောင်းထားတဲ့အတိုင်း
  flag ဖြုတ်တဲ့ change မှာပဲ v2.9 update note ထည့်ထားတယ်။

**Honest scope: simulator သာ verified, device မဟုတ်။** CI #316
က Mac runner ပေါ်မှာ arm64 **simulator** build + symbol linking
ကိုသာ သက်သေပြတယ်။ တကယ့် iPhone/iPad ပေါ် run တာ, code
signing, provisioning, TestFlight, App Store submission —
တစ်ခုမှ မလုပ်ရသေးသလို claim လည်း မလုပ်ပါ။ README နဲ့ app
README မှာ အဲဒီအတိုင်း အတိအကျ ရေးထားပြီ။ Intel x86_64
simulator slice လည်း မရှိသေးပါ (arm64 simulator သာ) —
repo ထဲမှာ committed `Podfile.lock` လည်း မရှိသေးပါ — CI step က
artifact အဖြစ် generate/upload ဆက်လုပ်ပြီး commit လုပ်ပြီးရင်
`pod install --deployment` သို့ ပြောင်းမယ်။

## Version sweep + app About (1.26.0)

Surface အားလုံး ကိုက်ညီသွားပြီ — engine 2.9.0,
`app/pubspec.yaml` 1.26.0+28, About app/build/engine label များ,
Docs row "28 chapters", README + docs index (chapter 28 EN+MY
စာရင်းပါ), app README, SUPPORT, issue/Q&A template များ, labels
list, community pack ကို v2.9.0/28 chapters သို့ refresh (file
များသာ — ဘာမှ post/create မလုပ်ပါ)။ Historical
chapter/changelog entry တွေက သူတို့ version အတိုင်း ထားတယ်။
`app/test/v29_about_docs_test.dart` က phone/desktop width,
light/dark mode မှာ honest absent-engine label အပါအဝင် cover
လုပ်ထားတယ်။

## v2.9 မှာ မပါတာတွေ

Physical-device test, signing, TestFlight, App Store setup
မပါသေး (simulator သာ verified — အပေါ်မှာကြည့်ပါ) — committed
`Podfile.lock` မရှိသေး (`ios-build-log` artifact ကနေ commit
လုပ်ပါ) — crates.io publish မလုပ်သေး (owner decision/token) —
labels နဲ့ Discussions ကို repo ကနေ create/post မလုပ်သေး
(owner web-UI step များ, list နဲ့ checklist အဆင်သင့်) — Intel
x86_64 simulator slice မရှိ — MP3/OGG decoding မရှိ (audio က
WAV/FLAC သာ)။ v2.8 audit က ကျန်နေသေးတာများ — macOS မှာ
committed Podfile မရှိ (ပထမဆုံး `flutter build macos` က
auto-generate လုပ်မယ်; Release က universal build လုပ်ပေမယ့်
staged Rust dylib က single-arch), `release.yml` က Apple app
ဘာမှ မဆောက်ပါ (macOS entry က floating `macos-latest` ပေါ်က
Rust CLI သာ)။
