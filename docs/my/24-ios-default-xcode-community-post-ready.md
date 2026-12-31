# iOS CI default-Xcode ပြင်ဆင်မှု၊ post-ready community pack နှင့် version sweep (v2.5)

Engine 2.5.0, app 1.22.0။ Model format နဲ့ CLI behaviour ဘာမှ
မပြောင်းပါ။ ဒီ release မှာ iOS CI job ကို diagnostics/Xcode-select
step က build မစခင် job ကို သတ်လို့မရအောင် ရိုးရှင်းအောင် ပြင်တယ်၊
Discussions welcome + good-first-issue pack ကို v2.5.0 post-ready
စာသားအဖြစ် refresh လုပ်တယ် (file များသာ — ဒီပြောင်းလဲမှုက ဘာမှ
post မလုပ်ပါ)၊ version surface အားလုံးကို engine 2.5.0 / app
1.22.0 / docs 24 chapters သို့ sweep လုပ်တယ်။

## iOS CI — default Xcode၊ non-fatal diagnostics

v2.4 နောက် run က ၁၅ စက္ကန့်လောက်မှာပဲ Xcode select/diagnostics
step မှာ fail ဖြစ်ခဲ့တယ် — Rust၊ Flutter၊ build ဘာမှ မစရသေးခင်။
Toolchain version *ပြရုံသက်သက်* step က job ကို fail ဖြစ်စေလို့
မရသင့်ဘူး၊ "အသစ်ဆုံး" Xcode ကို script နဲ့ ရွေးတာကလည်း runner
image ပြောင်းရင် exit 1 ဖြစ်နိုင်တဲ့ နောက်တစ်ခု ဖြစ်တယ်။ v2.5 က
အဲဒီ failure class တစ်ခုလုံးကို ဖယ်လိုက်တယ် —

- **Runner default Xcode ကိုပဲ အမြဲသုံးတယ်။** `xcode-select
  -s/--switch` မရှိ၊ newest-Xcode select script မရှိ၊
  `DEVELOPER_DIR` override မရှိ။ Pin ထားတဲ့ `macos-26` runner ရဲ့
  default Xcode က Flutter 3.35.7 build လုပ်တဲ့ Xcode ပဲ; အဲဒီ
  pairing ပျက်ရင် ပြင်ရမှာက runner/Flutter ကို တမင် bump လုပ်ဖို့ပဲ၊
  select script မဟုတ်ပါ။
- **Diagnostics က non-fatal။** Toolchain step က
  `continue-on-error: true` ဖြစ်ပြီး line တိုင်း guard ထားတယ်
  (`sw_vers || true`၊ `xcode-select -p || echo …`၊
  `xcodebuild -version || echo …`၊ `pod --version || echo …`)။
  `DEVELOPER_DIR` ကိုလည်း ပြတယ် (မရှိရင် runner default လို့
  ပြတယ်)၊ failure log မှာ ဘယ် Xcode သုံးနေလဲ မြင်ရအောင်။
  `flutter --version` ကိုလည်း အဲဒီလိုပဲ guard ထားပြီး
  `flutter pub get` ကတော့ build က တကယ်လိုတာမို့ fatal အတိုင်း
  ထားတယ်။
- **တကယ့် build ကတော့ အသံကျယ်ကျယ် fail ဖြစ်တုန်းပဲ။** ဒီနေရာက
  build၊ symbol check၊ log-artifact step တွေကို ဘာမှ မဖုံးပါ —
  Xcode တကယ်ပျက်နေရင် `flutter build ios` က verbose log
  upload နဲ့အတူ fail ဖြစ်မယ်၊ အဲဒါက ပြင်ဖို့ လိုတဲ့ သက်သေပဲ။
  Job ကလည်း ပထမဆုံး green run မရခင် job-level
  `continue-on-error` အတိုင်း ထားတယ်။
- **Linux gate က စောင့်ကြည့်တယ်။** `scripts/check-ffi-symbols.py`
  (Ubuntu `wasm` job၊ Mac မလို) က `ci.yml` မှာ `xcode-select
  -s/--switch`၊ `DEVELOPER_DIR` override၊ guard မထားတဲ့
  diagnostics ပြန်ပါလာရင် fail ဖြစ်တယ် — ဒါကြောင့် တိတ်တိတ်
  ပြန်ပျက်လို့ မရပါ။

**ရိုးသားတဲ့ အခြေအနေ — Apple hardware ပေါ်မှာ အတည်မပြုရသေးပါ။**
ဒီပြင်ဆင်မှုက Linux ပေါ်မှာ static + gate-test လုပ်ထားတာပဲ;
job က setup ကျော်ပြီး တကယ့် build ထဲ ရောက်တယ်ဆိုတာကို နောက်
macOS CI run ကပဲ သက်သေပြနိုင်တယ်၊ simulator green ဆိုတာကလည်း
device/App Store verification မဟုတ်သေးပါ။ `Podfile.lock` ကလည်း
Mac စောင့်နေတုန်းပဲ။

## Community pack — post-ready (file များသာ)

`docs/community/discussions-welcome.md` နဲ့
`docs/community/good-first-issues.md` ကို v2.5.0 သို့ refresh
လုပ်ထားတယ် — welcome post (EN + မြန်မာ အကျဉ်းချုပ်၊ 24 chapters
/ ၂၄ ခန်း)၊ good-first-issue draft ၈ ခု (လက်ရှိ tree နဲ့ ပြန်စစ်ပြီး
— chapter 12 univariate စာသား၊ README မြန်မာ summary ကွက်လပ်များ၊
မရှိသေးတဲ့ `examples/forecast-sales.csv`၊ web focus-visible
ကွက်လပ် အားလုံး တကယ်ရှိနေတုန်းပဲ)၊ အစဉ်လိုက် owner checklist၊
v2.5.0 announcement ပါတဲ့ seed post များ။ **ဒီပြောင်းလဲမှုက ဘာမှ
post မလုပ်ပါ** — post တင်ခြင်း၊ pin လုပ်ခြင်း၊ label/category
များက owner ရဲ့ GitHub web-UI step တွေပဲ ဖြစ်ပြီး v2.5.0 ကို
push/release လုပ်ပြီးမှ လုပ်ရမယ်၊ post ထဲက version/count တိုင်း
မှန်နေအောင်။ ရိုးသားတဲ့ status line တွေ အတိုင်းထားတယ် — iOS က
CI green မရခင် unverified၊ crates.io publish မလုပ်ရသေး။

## Version sweep + app About (1.22.0)

Surface အားလုံး ကိုက်ညီသွားပြီ — `Cargo.toml`/`Cargo.lock` 2.5.0၊
`app/pubspec.yaml` 1.22.0+24၊ About app/build/engine label များ၊
Docs row "24 chapters"၊ README + docs index (chapter 24 EN+MY
ပါပြီး)၊ app README၊ `SUPPORT.md`၊ bug/Q&A template placeholder
များ (engine 2.5.0 / app 1.22.0၊ 24 chapters)၊ community pack၊
ဒီ chapter။ သမိုင်းဝင် chapter/changelog entry တွေကတော့ သူတို့
version အတိုင်း ထားတယ်။ `app/test/v25_about_docs_test.dart` က
phone (360×640) နဲ့ desktop (1280×800) width၊ light/dark mode
မှာ စစ်ထားတယ်၊ engine မရှိတဲ့ honest label အပါအဝင်။

## v2.5 မှာ မပါတာတွေ

iOS green run၊ device test၊ signing၊ App Store setup မရှိသေး
(နောက် CI run က ဆုံးဖြတ်မယ်); `Podfile.lock` မရှိ (Mac လို);
crates.io publish မလုပ်ရသေး (owner decision/token);
Discussions/good-first issue တွေကို repo ကနေ post မတင်ရသေး
(owner web-UI step များ၊ pack အဆင်သင့်); MP3/OGG decoding မပါ
(audio က WAV/FLAC အတိုင်းပဲ)။
