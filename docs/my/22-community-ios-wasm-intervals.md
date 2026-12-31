# Community file များ၊ iOS FFI linking နှင့် WASM interval + Evaluate (v2.3)

Engine 2.3.0, app 1.20.0. အသစ် ၄ ခု — repository မှာ community
file တွေ (contributing guide, code of conduct, security policy,
issue/PR/discussion template များ) ပါလာတယ်၊ iOS app က Rust
engine ကို static link လုပ်ဖို့ wiring လုပ်ထားတယ်၊ browser WASM
demo မှာ forecast prediction interval နဲ့ Evaluate block
ပါလာတယ်၊ CI မှာ `wasm` နဲ့ `ios` job အစစ်တွေ ပါလာတယ်။
Model format နဲ့ CLI behaviour ဘာမှ မပြောင်းပါ။

## Community file များ

- `CONTRIBUTING.md` — ဘယ်ဟာကို ဘယ်မှာ တင်ရမလဲ (မေးခွန်း →
  Discussions, bug → issue template, security → SECURITY.md),
  project စည်းကမ်းတွေ (Rust core က std-only/crate လုံးဝမပါ,
  offline, API key မလို, ကန့်သတ်ချက်ကို ရိုးသားစွာ ပြောရန်,
  error ကို value အနေနဲ့ ပြန်ရန်, docs ကို English + မြန်မာ
  နှစ်ဘာသာလုံး ရေးရန်), setup နဲ့ CI က run တဲ့ check အတိအကျတွေ,
  change အမျိုးအစားအလိုက် လိုအပ်တဲ့ test တွေ။ Contribution
  တွေက MIT license (inbound = outbound) ဖြစ်ပြီး CLA/DCO
  မရှိပါ။
- `CODE_OF_CONDUCT.md` — မျှော်လင့်တဲ့/လက်မခံတဲ့ အပြုအမူတွေနဲ့
  enforcement, မြန်မာ အကျဉ်းချုပ်လည်း ပါပါတယ်။ Project က
  private contact email မထုတ်ပြန်ထားလို့ report တွေကို GitHub
  ရဲ့ abuse reporting ကနေ၊ ဒါမှမဟုတ် အသေးစိတ်မပါတဲ့ issue
  ဖွင့်ပြီး private channel တောင်းတဲ့နည်းနဲ့ လုပ်ရပါမယ်။
- `SECURITY.md` — နောက်ဆုံး release ကိုပဲ support လုပ်ပါတယ်။
  GitHub private vulnerability reporting (Security tab → Report
  a vulnerability) ကနေ private report လုပ်ပါ၊ public issue
  ဘယ်တော့မှ မဖွင့်ပါနဲ့။ Response-time SLA မရှိပါ။
  မှတ်တမ်းတင်ထားတဲ့ non-issue တွေလည်း စာရင်းပြုထားပါတယ်
  (`serve --host 0.0.0.0` မှာ auth/TLS မပါတာ design အရပါ,
  Telegram token လျှို့ဝှက်ထားရန်, မယုံကြည်ရတဲ့ model file များ)။
- `SUPPORT.md` — လမ်းညွှန် table: docs, Discussions Q&A,
  template များ, security, contributing။
- `.github/ISSUE_TEMPLATE/` — bug report, feature request,
  docs/translation form တွေနဲ့ `config.yml` (blank issue
  ပိတ်ထားပြီး Discussions Q&A နဲ့ private security form ကို
  contact link တွေ ပေးထားပါတယ်)။
- `.github/pull_request_template.md` — checklist: test များ,
  docs EN+MY, changelog, honest limit များ, UI change အတွက်
  phone/desktop + light/dark စစ်ဆေးမှု။
- `.github/DISCUSSION_TEMPLATE/` — `q-a`, `ideas`,
  `show-and-tell` category တွေအတွက် form များ (file နာမည်က
  category slug နဲ့ တူရပါမယ်) နဲ့ pinned welcome post အတွက်
  မူရင်း draft ဖြစ်တဲ့ `docs/community/discussions-welcome.md`။

**Owner လုပ်ရမယ့် အဆင့်တွေ (GitHub Settings မှာ လုပ်ရမှာမို့
repo ကနေ လုပ်လို့ မရပါ):** Discussions ကို enable လုပ်ပြီး
category တွေ ဆောက်ပါ — Announcements (maintainer ပဲ တင်ရန်),
Q&A (အဖြေရွေးလို့ရတဲ့ ပုံစံ), Ideas, Show and tell, General —
slug တွေက `announcements`, `q-a`, `ideas`, `show-and-tell`,
`general` ဖြစ်ရပါမယ်။ ပြီးရင် welcome draft ကို post တင်ပြီး
pin လုပ်ပါ။ SECURITY.md link အလုပ်လုပ်ဖို့ private
vulnerability reporting ကို enable လုပ်ပါ (Security settings)။
Template တွေ သုံးတဲ့ label တွေ ဆောက်ပါ (`bug`, `enhancement`,
`documentation`, `translation`, `good first issue`,
`help wanted` — မရှိတဲ့ label တွေကို တိတ်တိတ် ဖယ်ချပါတယ်)။
အဲဒါတွေ မလုပ်ရသေးခင် template တွေထဲက Discussions/security
link တွေက မဖွင့်ရသေးတဲ့ feature တွေကို ညွှန်နေပါလိမ့်မယ်။
`FUNDING.yml` မပါပါ — sponsor လမ်းကြောင်း မဆုံးဖြတ်ရသေးလို့
တီထွင်ပြီး မထည့်ထားပါ။

## iOS FFI linking

v2.3 မတိုင်ခင်က iOS ဘက်မှာ Rust engine ကို ဘယ်လိုမှ load
လုပ်လို့ မရခဲ့ပါ — build script က static library ကို stage
လုပ်ထားပေမယ့် ဘာကမှ link မလုပ်ခဲ့ဘူး၊ Dart ကလည်း iOS မှာ
မရှိတဲ့ `libmm_ai_train_engine.dylib` file ကို dlopen လုပ်ဖို့
ကြိုးစားနေခဲ့တယ်။ အခု chain တစ်ခုလုံး wiring လုပ်ပြီးပါပြီ:

1. `bash scripts/build-ios-ffi.sh` (Mac + Xcode လိုပါတယ်) က device
   (`aarch64-apple-ios`) နဲ့ simulator
   (`aarch64-apple-ios-sim`, v2.6 ကစပြီး arm64 သာ — chapter
   25 ကြည့်ပါ; x86_64/Intel simulator slice မရှိ) အတွက်
   static library build ပြီး
   `app/native/ios/` အောက်မှာ stage လုပ်ပါတယ် (gitignore
   လုပ်ထားပါတယ်)။ `verify` က အခု လိုအပ်တဲ့ `mmte_*` symbol
   တွေကို `nm` နဲ့ပါ စစ်ပါတယ်။ `xcframework` mode အသစ်က
   တခြား Xcode project တွေမှာ ထည့်သုံးဖို့
   `MmAiTrainEngine.xcframework` ကိုပါ ထုတ်ပေးပါတယ် (Flutter
   app ကတော့ stage လုပ်ထားတဲ့ `.a` ကို တိုက်ရိုက် link
   လုပ်ပါတယ်)။
2. Runner target မှာ **Stage Rust engine (iOS)** script phase
   (ပထမဆုံး phase) ပါလာပြီး လက်ရှိ SDK အတွက် stage
   လုပ်ထားတဲ့ slice ကို `$(DERIVED_FILE_DIR)/mmte/` ထဲ
   ကူးထည့်ပါတယ်။ `OTHER_LDFLAGS` က အဲဒါကို `-force_load`
   လုပ်ပါတယ် (Rust std လိုအပ်တဲ့ Security/CoreFoundation
   framework တွေနဲ့ `-liconv` လည်း ပါပါတယ်)။ Export ၂၄
   ခုစီအတွက် `-Wl,-exported_symbol,_mmte_*` flag က symbol
   တွေကို executable ရဲ့ dynamic symbol table ထဲ ထည့်ပေးလို့
   `dlsym` (`DynamicLibrary.process()`) က ရှာတွေ့နိုင်ပါတယ် —
   `-force_load` တစ်ခုတည်းက အဲဒီ မြင်နိုင်မှုကို အာမ မခံပါ။
   `scripts/check-ffi-symbols.py` (CI `wasm` job, Mac မလိုပါ)
   က parity ကို စစ်ပါတယ် — Rust export တွေ = iOS exported
   symbol တွေ ဖြစ်ပြီး Dart lookup တိုင်း resolve ဖြစ်ပါတယ်
   (Dart က ၂၄ ခုထဲက ၂၃ ခု သုံးပါတယ်; `mmte_last_error` ကို
   မသုံးပါ)။
3. Dart က iOS မှာ symbol တွေကို `DynamicLibrary.process()`
   နဲ့ ရှာပါတယ် (`RustEngine.usesProcessLibraryFor` /
   `libraryCandidatesFor`, platform တိုင်းအတွက် unit test
   ရေးထားပါတယ်)။ တခြား platform တွေက file candidate
   တွေ အရင်အတိုင်း မပြောင်းပါ။
4. Library ကို stage မလုပ်ထားရင် script phase က stub
   archive အသေးစား တစ်ခု ထုတ်ပေးပါတယ် — app က ဆက်
   build လို့ရပြီး symbol lookup က သန့်ရှင်းစွာ fail ဖြစ်ကာ
   pure-Dart fallback က အရင်အတိုင်း run ပါတယ်။ Library
   မရှိရင် degrade ဖြစ်တာပဲ ရှိပြီး build ကို ဘယ်တော့မှ
   မပျက်စေပါ။

**ရိုးသားစွာ ပြောရရင် Apple hardware ပေါ်မှာ မစမ်းရသေးပါ။**
ဒါကို Linux ပေါ်မှာ ရေးပြီး syntax စစ်ထားတာပါ။ Mac,
simulator, iOS device ပေါ်မှာ run လုပ်တာ မရှိသေးသလို
signing/App Store setup လည်း မရှိသေးပါ။ CI မှာ `ios` job
ပါလာပါတယ် (macOS runner: library တွေ stage လုပ်,
`flutter build ios --simulator --no-codesign`, ပြီးရင်
`mmte_version`/`mmte_predict_json`/`mmte_evaluate_json` တွေ
Runner binary ထဲ ရောက်သွားကြောင်း `nm` နဲ့ စစ်)။
ပထမဆုံး အောင်တဲ့အထိ `continue-on-error` ထားထားပြီး
အောင်သွားရင် အဲဒီ flag ကို ဖြုတ်ရပါမယ်။ iOS release
ရှိတယ်လို့ မပြောပါနဲ့ဦး။

## WASM demo: forecast interval နဲ့ Evaluate

Browser demo (`web/`, အခန်း ၁၃) မှာ CLI မှာ ရှိပြီးသား
engine စွမ်းရည် နှစ်ခု ပေါ်လာပါတယ်:

- **Forecast interval။** Forecast section မှာ *Prediction
  interval* ရွေးစရာ (None / 80% / 90% / 95%, default 90%)
  ပါလာပါတယ်။ `mmte_wasm_forecast` က `interval_level`
  argument အသစ် ယူပါတယ် (0 = မထည့်ပါ; 80/90/95 မဟုတ်တဲ့
  တန်ဖိုးဆိုရင် clamp မလုပ်ဘဲ error အရှင်း ပြပါတယ်)။
  `interval: {level, calibration_windows, lower, upper}` ကို
  ပြန်ပေးပါတယ် — အခန်း ၂၀ က split-conformal bound တွေဖြစ်ပြီး
  train လုပ်ချိန်မှာ held-out validation window တွေနဲ့
  calibrate လုပ်ထားတာပါ။ မတောင်းရင် `interval: null`
  ပြန်ပေးပါတယ်။ Page က step/forecast/lower/upper table
  ပြပြီး coverage က အနီးစပ်ဆုံးပဲ ဖြစ်ကြောင်း၊ အာမခံချက်
  မဟုတ်ကြောင်း ပြောပါတယ်။ Compatibility: argument မပါဘဲ
  ခေါ်တဲ့ page အဟောင်းက level 0 နဲ့ `interval: null`
  ရပါတယ်။ `.wasm` အဟောင်းနဲ့ page အသစ်ဆိုရင် `interval`
  key မရှိတာကို တွေ့ပြီး "engine updating" မှတ်ချက်
  ပြပါတယ် — bound တွေကို JavaScript နဲ့ အတု ဘယ်တော့မှ
  မလုပ်ပါ။
- **Evaluate block။** CSV training result တွေမှာ engine ရဲ့
  `evaluate` module က `evaluate` object (အခန်း ၁၈/၁၉ metric
  များ) ပါလာပြီး prediction တွေအောက်မှာ ပြပါတယ်။
  Classification အတွက် accuracy, log loss, Brier,
  macro/weighted F1, ROC/PR AUC (macro one-vs-rest, မသတ်မှတ်
  နိုင်ရင် `n/a`), calibration ECE, class တစ်ခုချင်း
  precision/recall/F1/support နဲ့ confusion matrix;
  regression အတွက် MAE/RMSE/R² ပါ။ **Training rows**
  ပေါ်မှာပဲ တိုင်းတာပါ (`evaluate.scope` က `"training"`) —
  in-sample ဖြစ်ပြီး optimistic ဖြစ်ကြောင်း English နဲ့
  မြန်မာ နှစ်ဘာသာလုံး label တပ်ထားပါတယ်။ Train လုပ်ထားတဲ့
  MLP ကို page state မှာ သိမ်းထားပြီး **သီးခြား row များနဲ့
  အကဲဖြတ်ရန်** (`mmte_wasm_evaluate_csv`) က column တူတဲ့
  ဒုတိယ CSV paste ကို အကဲဖြတ်ပါတယ် (အစဉ် ပြောင်းလို့ရပြီး
  ပို column တွေကို လျစ်လျူရှုပါတယ်၊ မသိတဲ့ class ဆိုရင်
  error အရှင်း ပြပါတယ်) — metric အပြည့်အစုံနဲ့ training
  paste နဲ့ feature drift (PSI) ပါပါတယ်။ အဲဒီ row တွေက
  training paste ထဲမှာ မပါခဲ့မှသာ held-out ခန့်မှန်းချက်
  ဖြစ်ပါမယ် — engine က စစ်လို့ မရလို့ reply basis က
  `"pasted_eval_rows"` ဖြစ်ပြီး (`"held_out"` ဘယ်တော့မှ
  မဟုတ်ပါ) page ကလည်း အဲဒီအတိုင်း ပြောပါတယ်။ နမူနာ
  held-out set (center တူ, seed မတူ) ကို တစ်ချက် နှိပ်ရုံနဲ့
  ထည့်နိုင်ပါတယ်။ Cancel/timeout ဖြစ်ရင် GPT အပြင် train
  ထားတဲ့ MLP လည်း ပျက်သွားကြောင်း page က ပြောပါတယ်။

နှစ်ခုလုံးကို `web/test-wasm.mjs` က စစ်ပါတယ် — တကယ် compile
လုပ်ထားတဲ့ module ကို page ရဲ့ alloc/call/output protocol
အတိုင်း မောင်းတဲ့ Node smoke test ပါ (export များ, interval
အစဉ် lower ≤ point ≤ upper, 80% က 95% အတွင်း ရှိခြင်း,
မမှန်တဲ့ level error, evaluate metric/confusion စုစုပေါင်း,
held-out evaluate + drift + မသိတဲ့ class error)။ `src/wasm.rs`
ထဲက native unit test တွေလည်း ပါပါတယ် (module က အခု
`cfg(test)` အောက်မှာ compile ဖြစ်ပါတယ်)။ CI မှာ module ကို
build ပြီး Node check တွေနဲ့ FFI symbol parity script ကို
run တဲ့ `wasm` job (required gate) ပါလာပါတယ်။ Calibration
window ၂၀ အောက် နည်းရင် page က သတိပေးပါတယ် (width တွေ
ကြမ်းပါတယ်; 95% မှာ အကြီးဆုံး validation error နီးပါးပါ)။

## CI အမှန်အတိုင်း ပြောခြင်း

အခန်းအဟောင်းတွေမှာ `llama-cpp-verify` နဲ့ `onnx-verify`
CI job တွေ ဖော်ပြထားပါတယ်။ အဲဒီ job တွေက လက်ရှိ
`.github/workflows/ci.yml` ထဲမှာ **မပါပါ**။ ဒါကြောင့်
ဒီနေ့မှာ ဘာကိုမှ gate လုပ်မနေပါ (llama.cpp verification
ကိုယ်တိုင်ကတော့ v1.3 tree မှာ run ပြီး အောင်ခဲ့ပါတယ် —
အခန်း ၀၉ ကို ကြည့်ပါ — live CI gate မဟုတ်တာပဲ ရှိပါတယ်)။
README စာသားကို v2.3 မှာ ပြင်ထားပါတယ်။ အခု တကယ်ရှိတဲ့
job တွေက `rust` (Ubuntu/Windows/macOS), `flutter`,
`android`, `wasm`, နဲ့ `ios` (ပထမဆုံး အောင်တဲ့အထိ
continue-on-error) ပါ။

## v2.3 မှာ မပါတာ

iOS device/simulator verification နဲ့ App Store signing
(Mac နဲ့ Apple developer account လိုပါတယ်), MP3/OGG decoding
(audio က WAV/FLAC ပဲ ဆက်ဖြစ်ပါတယ်), sponsor/funding
လမ်းကြောင်း, WASM demo ထဲက held-out evaluate (သူ့ Evaluate
block က design အရ in-sample ပါ; app နဲ့ CLI က held-out ကို
မှန်မှန်ကန်ကန် လုပ်ပါတယ်) တို့ မပါပါ။
