# iOS arm64-simulator target ပြင်ဆင်မှု၊ labels list ပြင်ဆင်မှုနှင့် version sweep (v2.6)

Engine 2.6.0, app 1.23.0။ Model format နဲ့ CLI behaviour ဘာမှ
မပြောင်းပါ။ ဒီ release မှာ iOS CI Rust target list ကို toolchain
setup က မရနိုင်တဲ့ target ကြောင့် build မစခင် fail မဖြစ်အောင်
ပြင်တယ်၊ community pack က ကိုးကားတဲ့ canonical GitHub labels
list ကို ပြင်ဆင်တယ် (file များသာ — ဒီပြောင်းလဲမှုက ဘာမှ create
မလုပ်၊ post မတင်ပါ)၊ version surface အားလုံးကို engine 2.6.0 /
app 1.23.0 / docs 25 chapters သို့ sweep လုပ်တယ်။

## iOS CI — arm64 simulator target သာ

အရင် target list မှာ `x86_64-apple-ios-sim` ပါခဲ့တယ်၊ အဲဒါက
arm64 `macos-26` runner ပေါ်မှာ ရနိုင်တဲ့ rust-std target
မဟုတ်ပါ — `dtolnay/rust-toolchain` step က အဲဒါကို install
လုပ်ရင်း fail ဖြစ်တယ်၊ Rust ဘာမှ compile မလုပ်ရသေး၊ Flutter
မပြေးရသေး၊ build ဘာမှ မစရသေးခင်။ Runner က install လုပ်လို့
မရတဲ့ target က list ထဲမှာ လုံးဝ မရှိသင့်ဘူး။ v2.6 က အဲဒီ
failure class တစ်ခုလုံးကို ဖယ်လိုက်တယ် —

- **Target နှစ်ခုသာ၊ နေရာတိုင်းမှာ။** `aarch64-apple-ios`
  (device) နဲ့ `aarch64-apple-ios-sim` (arm64 simulator) သာ —
  `.github/workflows/ci.yml` iOS job target များ၊
  `scripts/build-ios-ffi.sh`၊ docs များထဲမှာ။ တခြား iOS target
  ဘာမှ တောင်းမထား၊ build မလုပ်၊ stage မလုပ်ပါ။
- **Build script က ကိုက်ညီတယ်။** `scripts/build-ios-ffi.sh` မှာ
  `SIM_TARGET` တစ်ခုတည်းရှိတယ် (arm64 simulator target);
  simulator archive က အဲဒီ arm64 slice ကို ဒီအတိုင်း copy
  လုပ်ထားတာပဲ၊ စုစည်းရမယ့် `lipo` fat simulator library မရှိ၊
  verify step ကလည်း arm64 သာ မျှော်လင့်တယ်။
- **Linux gate က စောင့်ကြည့်တယ်။** `scripts/check-ffi-symbols.py`
  (Ubuntu `wasm` job၊ Mac မလို) က `ci.yml` ဒါမှမဟုတ် build
  script ထဲမှာ `x86_64-apple-ios-sim` ဒါမှမဟုတ် x86_64
  simulator slice ပြန်ပါလာရင် fail ဖြစ်တယ် — ဒါကြောင့်
  တိတ်တိတ် ပြန်ပျက်လို့ မရပါ။

**ရိုးသားတဲ့ ကန့်သတ်ချက် — Intel simulator slice မရှိ၊ အတည်
မပြုရသေး။** Intel-Mac x86_64 simulator slice ကို build/stage
မလုပ်တော့ပါ; arm64 simulator (Apple Silicon / CI runner) ကသာ
support လုပ်တဲ့ simulator လမ်းကြောင်း ဖြစ်တယ်။ ဒီပြင်ဆင်မှုက
Linux ပေါ်မှာ static + gate-test လုပ်ထားတာပဲ၊ iOS CI job
green မရခင် Apple hardware ပေါ်မှာ အတည်မပြုရသေးလို့ job က
`continue-on-error` အတိုင်း ထားတယ်၊ simulator green ဆိုတာက
လည်း device/App Store verification မဟုတ်သေးပါ။
`Podfile.lock` ကလည်း Mac စောင့်နေတုန်းပဲ။

## Missing labels — canonical list ပြင်ဆင်မှု (file များသာ)

Issue template နဲ့ good-first-issue draft တွေက repo ထဲမှာ
မရှိသေးတဲ့ label တွေကို နာမည်တပ်နိုင်တယ်၊ GitHub က missing
label ကို error မပြဘဲ တိတ်တိတ် ဖယ်ချလိုက်တယ် — ဒါကြောင့်
label မပါတဲ့ issue ကို တစ်ယောက်ယောက် သတိမထားမိခင် ကွက်လပ်က
မမြင်ရဘူး။ v2.6 က ပြင်ဆင်မှုကို file အဖြစ် ပြင်ဆင်ထားတယ် —
`.github/labels.yml` က canonical labels list အသစ်၊
`docs/community/labels.md` က အဲဒါတွေ create လုပ်ဖို့ owner
checklist၊ `scripts/check-labels.py` က sync ဖြစ်နေအောင်
စောင့်တဲ့ gate။ Canonical label တွေက `bug`၊ `enhancement`၊
`documentation`၊ `translation`၊ `good first issue`၊
`help wanted`၊ `tests` ဖြစ်တယ်; issue template နဲ့
good-first-issue draft ၈ ခုက ကိုးကားတဲ့ label တိုင်း အဲဒီ
list ထဲမှာ ရှိတယ် (Issue 4 က အခု `tests` သုံးတယ်)၊ template
ဒါမှမဟုတ် draft က canonical list ပြင်ပ label ကို ကိုးကားရင်
gate က fail ဖြစ်တယ်၊ ဒါကြောင့် draft အသစ်က တိတ်တိတ်
ဖယ်ချခံရတဲ့ label ကို ပြန်ထည့်လို့ မရပါ။
**ဒီပြောင်းလဲမှုက ဘာမှ create မလုပ်၊ post မတင်ပါ** — owner က
checklist အတိုင်း GitHub web UI မှာ label တွေကို create
လုပ်ရဦးမယ်၊ create လုပ်တဲ့ နာမည်နဲ့ ကိုးကားတဲ့ နာမည်
ကိုက်ညီနေအောင်။

## Version sweep + app About (1.23.0)

Surface အားလုံး ကိုက်ညီသွားပြီ — engine 2.6.0၊
`app/pubspec.yaml` 1.23.0+25၊ About app/build/engine label
များ၊ Docs row "25 chapters"၊ README + docs index (chapter 25
EN+MY ပါပြီး)၊ ဒီ chapter။ သမိုင်းဝင် chapter/changelog entry
တွေကတော့ သူတို့ version အတိုင်း ထားတယ်။
`app/test/v26_about_docs_test.dart` က phone နဲ့ desktop width၊
light/dark mode မှာ စစ်ထားတယ်၊ engine မရှိတဲ့ honest label
အပါအဝင်။

## v2.6 မှာ မပါတာတွေ

iOS green run၊ device test၊ signing၊ App Store setup မရှိသေး
(နောက် CI run က ဆုံးဖြတ်မယ်); `Podfile.lock` မရှိ (Mac လို);
crates.io publish မလုပ်ရသေး (owner decision/token); label နဲ့
Discussions တွေကို repo ကနေ create/post မလုပ်ရသေး (owner
web-UI step များ၊ list နဲ့ checklist အဆင်သင့်); Intel x86_64
simulator slice မပါ (arm64 simulator သာ); MP3/OGG decoding
မပါ (audio က WAV/FLAC အတိုင်းပဲ)။
