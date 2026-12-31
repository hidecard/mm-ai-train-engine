# iOS CI script invocation ပြင်ဆင်မှုနှင့် version sweep (v2.7)

Engine 2.7.0, app 1.24.0။ Model format နဲ့ CLI behaviour ဘာမှ
မပြောင်းပါ။ ဒီ release မှာ iOS build script ကို CI ထဲမှာ ခေါ်တဲ့
ပုံစံကို ပြင်တယ် — shell lookup ကြောင့် build မစခင် fail မဖြစ်အောင်
— ပြီးတော့ version surface အားလုံးကို engine 2.7.0 / app 1.24.0 /
docs 26 chapters သို့ sweep လုပ်တယ်။

## iOS CI — နေရာတိုင်းမှာ `bash scripts/build-ios-ffi.sh`

iOS job က build script ကို bare `scripts/build-ios-ffi.sh`
(နဲ့ `scripts/build-ios-ffi.sh verify`) အဖြစ် run ခဲ့တယ်။
အဲဒီလို bare relative path က working directory ကနေ execute
မဖြစ်ပါ — shell က PATH lookup အဖြစ် သတ်မှတ်တယ်၊ `scripts/` က
PATH ပေါ်မှာ မရှိလို့ step က command-not-found နဲ့ fail ဖြစ်တယ်၊
Rust ဘာမှ compile မလုပ်ရသေး၊ Flutter မပြေးရသေး၊ build ဘာမှ
မစရသေးခင်။ Dot-slash ပုံစံ (`./scripts/build-ios-ffi.sh`) ကတော့
run ဖြစ်မယ်၊ ဒါပေမယ့် executable bit က runner တိုင်းမှာ checkout
ကနေ ကျန်နေမှသာ။ v2.7 က အဲဒီ failure class တစ်ခုလုံးကို
ဖယ်လိုက်တယ် —

- **Invocation ပုံစံ တစ်ခုတည်း၊ နေရာတိုင်းမှာ။** `bash
  scripts/build-ios-ffi.sh` နဲ့ `bash scripts/build-ios-ffi.sh
  verify` — `.github/workflows/ci.yml` iOS job ထဲမှာ၊ script ရဲ့
  usage header နဲ့ error message များထဲမှာ၊ Xcode stage-script
  warning ထဲမှာ၊ docs များထဲမှာ (chapter 22 iOS wiring step
  များနဲ့ ဒီ chapter)။ Release workflow
  (`.github/workflows/release.yml`) က အခုလောလောဆယ် shell
  script ဘာမှ မခေါ်ပါ; နောက်မှ ပျက်နေတဲ့ပုံစံ မရအောင် gate
  အတူတူက စောင့်ကြည့်တယ်။ `bash scripts/...` က PATH လည်း
  မလို၊ executable bit လည်း မလိုပါ။
- **Linux gate က စောင့်ကြည့်တယ်။** `scripts/check-ffi-symbols.py`
  (Ubuntu `wasm` job၊ Mac မလို) က `.github/workflows/` ထဲက
  workflow တိုင်းရဲ့ code line တွေကို scan လုပ်ပြီး dot-slash
  script invocation (`./scripts/...`) ဒါမှမဟုတ် bare
  `scripts/<name>.sh` invocation ပြန်ပါလာရင် fail ဖြစ်တယ်၊
  `ci.yml` ထဲမှာ `bash scripts/build-ios-ffi.sh` (+ `verify`)
  run line အတိအကျ ရှိရမယ်လို့လည်း တောင်းဆိုတယ် — ဒါကြောင့်
  တိတ်တိတ် ပြန်ပျက်လို့ မရပါ။ Gate ကို negative-test လုပ်ထားတယ် —
  တားထားတဲ့ပုံစံ တစ်ခုခုကို `ci.yml` ဒါမှမဟုတ် `release.yml`
  ထဲ ပြန်ထည့်ရင် fail ဖြစ်တယ်။

**ရိုးသားတဲ့ ကန့်သတ်ချက် — Apple hardware ပေါ်မှာ အတည်မပြုရသေး။**
ဒီပြင်ဆင်မှုက Linux ပေါ်မှာ static + gate-test လုပ်ထားတာပဲ၊
iOS job က Mac runner ပေါ်မှာ ပထမဆုံး green မရခင်
`continue-on-error` အတိုင်း ထားတယ်၊ simulator green ဆိုတာက
လည်း device/App Store verification မဟုတ်သေးပါ။
`Podfile.lock` ကလည်း Mac စောင့်နေတုန်းပဲ။ v2.6 ရဲ့
arm64-simulator-only target စည်းမျဉ်းကတော့ မပြောင်းပါ။

## Version sweep + app About (1.24.0)

Surface အားလုံး ကိုက်ညီသွားပြီ — engine 2.7.0၊
`app/pubspec.yaml` 1.24.0+26၊ About app/build/engine label
များ၊ Docs row "26 chapters"၊ README + docs index (chapter 26
EN+MY ပါပြီး; README list မှာ ပျောက်နေတဲ့ chapter 25 entry
လည်း ပါလာပြီ)၊ SUPPORT၊ issue/Q&A template များ၊ labels
list၊ community pack ကို v2.7.0/26 chapters သို့ refresh
(file များသာ — ဘာမှ post/create မလုပ်ပါ)။ သမိုင်းဝင်
chapter/changelog entry တွေကတော့ သူတို့ version အတိုင်း
ထားတယ်။ `app/test/v27_about_docs_test.dart` က phone နဲ့
desktop width၊ light/dark mode မှာ စစ်ထားတယ်၊ engine မရှိတဲ့
honest label အပါအဝင်။

## v2.7 မှာ မပါတာတွေ

iOS green run၊ device test၊ signing၊ App Store setup မရှိသေး
(နောက် CI run က ဆုံးဖြတ်မယ်); `Podfile.lock` မရှိ (Mac လို);
crates.io publish မလုပ်ရသေး (owner decision/token); label နဲ့
Discussions တွေကို repo ကနေ create/post မလုပ်ရသေး (owner
web-UI step များ၊ list နဲ့ checklist အဆင်သင့်); Intel x86_64
simulator slice မပါ (arm64 simulator သာ); MP3/OGG decoding
မပါ (audio က WAV/FLAC အတိုင်းပဲ)။
