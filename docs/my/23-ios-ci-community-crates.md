# iOS CI ပြင်ဆင်မှု၊ community launch ပြင်ဆင်မှုနှင့် crates.io အဆင်သင့်ဖြစ်မှု (v2.4)

Engine 2.4.0, app 1.21.0။ Model format နဲ့ CLI behaviour ဘာမှ
မပြောင်းပါ။ ဒီ release မှာ iOS FFI CI job ရဲ့ သိထားတဲ့ failure
mode တွေကို ပြင်တယ်၊ community launch (good-first-issue နဲ့
Discussions) ကို ပြင်ဆင်ထားတယ်၊ crates.io အဆင်သင့်ဖြစ်မှုကို
publish မလုပ်ဘဲ ပြန်စစ်တယ်၊ app About page မှာ Docs row
ထည့်ထားပါတယ်။

## iOS FFI CI job — ဘာမှားခဲ့လဲ၊ ဘာပြင်လိုက်လဲ

v2.3 `ios` CI job က macOS runner မှာ ပထမဆုံး run တုန်း fail
ဖြစ်ခဲ့တယ် (first green မရမချင်း `continue-on-error` ထားလို့
workflow က green ဖြစ်နေပေမယ့် job က fail ပါ)။ Wiring ကို static
audit လုပ်တော့ သီးခြား failure mode အများကြီး တွေ့တယ်။ Mac
မရှိတဲ့အတွက် v2.4 မှာ အားလုံးကို blind ပြင်ထားတယ် — နောက် run
က မှန်းဆချက်မဟုတ်ဘဲ တကယ့် test ဖြစ်အောင်ပါ။

1. **Debug-dylib symbol check (အဖြစ်နိုင်ဆုံး အကြောင်းရင်း)။**
   Runner Debug မှာ `SWIFT_VERSION` + `SWIFT_OPTIMIZATION_LEVEL =
   -Onone` ရှိပြီး `ENABLE_DEBUG_DYLIB` မရှိလို့ Xcode 16+ က YES
   လို့ default ယူတယ် — `-force_load` လုပ်ထားတဲ့ Rust archive
   အပါအဝင် app code အားလုံး `Runner.app/Runner.debug.dylib`
   ထဲ ရောက်ပြီး `Runner.app/Runner` က launcher stub ပဲ
   ကျန်တယ်။ CI က stub ကို `nm` run တော့ build ကောင်းပေမယ့်
   `mmte_*` symbol မတွေ့ဘူးလို့ report လုပ်တယ်။ နှစ်ဖက်လုံး
   ပြင်ထားတယ် — Runner Debug မှာ `ENABLE_DEBUG_DYLIB = NO`
   ထည့်တယ်၊ CI check ကလည်း `Runner` ရော
   `Runner.debug.dylib` ရော scan လုပ်တယ်၊ `nm` output ကို
   file ထဲ အရင်ဖမ်းတယ် (`pipefail` အောက်မှာ `nm | grep -q`
   SIGPIPE race မဖြစ်အောင်)၊ export **၂၄ ခုလုံး**ကို
   `scripts/check-ffi-symbols.py --nm-file` နဲ့ စစ်တယ်။
2. **CocoaPods က commit မလုပ်ထားဘဲ floating ဖြစ်နေတယ်။**
   `app/ios/Podfile` မရှိလို့ Flutter tool က CI မှာ ပြန်ထုတ်ပြီး
   `pod install` က အဲဒီနေ့ အသစ်ဆုံး pod version တွေ
   ဆွဲယူတယ်။ ပိုဆိုးတာက ဒီ app က document picking
   (`FileType.custom` + save) ပဲ လုပ်ပေမယ့် `file_picker` ရဲ့
   default media feature က DKImagePickerController /
   DKPhotoGallery / SDWebImage pod chain ကြီး ဆွဲလာတယ်။
   အခု Podfile ကို commit လုပ်ထားပြီ (platform iOS 13.0၊
   `Pod::PICKER_MEDIA = false`၊ `Pod::PICKER_AUDIO = false` —
   constant တွေကို file_picker 10.3.10 podspec နဲ့ တိုက်စစ်
   ထားတယ် — pod တွေအတွက် post-install 13.0 floor)၊ Pods
   xcconfig include တွေလည်း commit လုပ်ထားတယ်
   (optional-include မို့ pod မရှိတဲ့ checkout လည်း parse
   ရတယ်)၊ `pubspec.yaml` မှာ
   `enable-swift-package-manager: false` နဲ့ CocoaPods ကို
   pin လုပ်ထားလို့ Podfile ပျောက်တာကို SPM-migrated project
   လို့ မှားဖတ်စရာ မရှိတော့ပါ။ `Podfile.lock` ကတော့ Mac
   မရှိဘဲ ထုတ်လို့မရသေးပါ — first green run ပြီးမှ commit
   လုပ်ရပါမယ်။
3. **Stub က link လုပ်လို့မရခဲ့ပါ။** Rust library stage
   မလုပ်ထားရင် stage phase က `mmte_ios_stub` တစ်ခုတည်း
   define လုပ်တဲ့ stub ထုတ်တယ်၊ ဒါပေမယ့် literal
   `-Wl,-exported_symbol,_mmte_*` flag ၂၄ ခုက နာမည်တပ်ထားတဲ့
   symbol တိုင်း ရှိရမယ်လို့ တောင်းတယ် — ဒါကြောင့် ကြေညာ
   ထားတဲ့ pure-Dart fallback က link မှာ hard-fail ဖြစ်တယ်။
   အခု stub က export ၂၄ ခုလုံး define လုပ်ပြီး
   `mmte_version()` က `""` ပြန်တယ်၊ Dart က empty version ကို
   "engine မရှိ" လို့ ယူပြီး သန့်သန့်ရှင်းရှင်း fallback
   လုပ်တယ် (ကျန် stub symbol တွေကို lookup ပဲ လုပ်ပြီး
   ဘယ်တော့မှ မခေါ်ပါ)။ Stage script ကိုလည်း pbxproj ထဲကနေ
   commit လုပ်ထားတဲ့ `app/ios/stage-rust-engine.sh` ဆီ
   ရွှေ့ပြီး input/output ကြေညာထားလို့ link step နဲ့ Xcode
   ordering ရှင်းလင်းသွားပြီ။
4. **Runner drift။** Pin လုပ်ထားတဲ့ Flutter 3.35.7 အောက်မှာ
   `macos-latest` က ရွေ့နေတယ်။ အခု job က `macos-26` pin
   လုပ်ထားတယ်၊ timeout ၆၀ မိနစ်၊ toolchain version တွေ
   အရင် print လုပ်တယ်၊ build မလုပ်ခင် symbol-parity gate
   run တယ်၊ staged library တွေကို စစ်တယ် (symbol ၅ ခုမဟုတ်
   ၂၄ ခုလုံး)၊ verbose log နဲ့ build လုပ်ပြီး fail ရင် log ကို
   artifact အဖြစ် upload လုပ်တယ်။
5. **လမ်းကြုံတွေ့တဲ့ latent trap တွေ** — `SUPPORTED_PLATFORMS`
   ကို project config အားလုံးမှာ `"iphoneos iphonesimulator"`
   လုပ်ထားတယ် (အရင်က release simulator build က destination
   lookup fail ဖြစ်တယ်)၊ `scripts/build-ios-ffi.sh` က
   `--locked` နဲ့ build လုပ်တယ်၊ required-symbol စာရင်းကို
   `src/ffi.rs` ကနေ ထုတ်တယ်၊ `verify` မှာ
   `--print native-static-libs` print လုပ်လို့ system link dep
   (`Security` + `CoreFoundation` + `-liconv`) တွေ ရိုးသားစွာ
   ကျန်နေမယ်။
6. **Linux gate က သွားပေါက်လာပြီ။**
   `scripts/check-ffi-symbols.py` (Ubuntu `wasm` job မှာ run
   တယ်၊ Mac မလို) က အခု ဒါတွေပါ စစ်တယ် — config သုံးခုလုံး
   မှာ exported-symbol flag၊ `-force_load` အရေအတွက်၊ stage
   script + stub symbol set = Rust export များ၊
   `ENABLE_DEBUG_DYLIB = NO`၊ `SUPPORTED_PLATFORMS`၊ Podfile
   အကြောင်းအရာ၊ xcconfig include များ၊ pubspec CocoaPods pin၊
   CI shape (pinned runner၊ debug-dylib scan၊ `nm | grep -q`
   မရှိခြင်း)။

**ရိုးသားတဲ့ အခြေအနေ — Apple hardware ပေါ်မှာ အတည်မပြုရသေးပါ။**
အထက်ပါ fix အားလုံးက static-audit + Linux-simulated ပါ
(stage script branch နှစ်ခုလုံးကို fake `xcrun` နဲ့၊ stub ကို
host `cc` နဲ့ compile လုပ်ပြီး symbol ၂၄ ခု `nm` စစ်၊ gate ကို
mutation-test လုပ်ထားတယ်)။ Job က first green မရမချင်း
`continue-on-error` ဆက်ထားပြီး၊ green run ကို ဒီမှာ မှတ်တမ်း
တင်တဲ့ change မှာပဲ အဲဒီ flag ကို ဖြုတ်ရပါမယ်။ Simulator
green ရတာကလည်း device/App Store verification မဟုတ်သေးပါ။

**Update (v2.9): ပြီးပါပြီ။** ပထမဆုံး green က CI run #316 ဖြစ်တယ်
(macOS runner ပေါ်မှာ arm64 simulator build + nm symbol check) —
v2.9 မှာ job-level `continue-on-error` ကို ဖြုတ်လိုက်လို့ iOS job က
CI ကို gate လုပ်ပြီ။ Simulator သာ verified ဖြစ်ပြီး
device/signing/App Store က unverified ဖြစ်ဆဲ။ Chapter 28 ကို
ကြည့်ပါ။

## Community launch ပြင်ဆင်မှု

`docs/community/good-first-issues.md` က တင်ဖို့ အဆင်သင့် pack
ပါ — good-first-issue draft ၈ ခု (docs/translation ၃၊ tests ၃၊
example data၊ web focus-visible)၊ အစဉ်လိုက် owner checklist
(အရင် push → Discussions enable → slug အတိအကျ
`announcements`/`general`/`q-a`/`ideas`/`show-and-tell` နဲ့
category ၅ ခု → `good first issue`/`help wanted` အတိအကျ
အပါအဝင် label ၆ ခု → private vulnerability reporting → welcome
post + pin → seed post များ → issue များ ဖန်တီး → logged-out
smoke test)၊ final welcome post (EN + မြန်မာ အကျဉ်းချုပ်၊
`docs/community/discussions-welcome.md` မှာလည်း ရှိတယ်)၊ seed
post များ (v2.4.0 announcement၊ show-and-tell prompt၊ ideas
prompt၊ optional Q&A ဥပမာ)။ ဘာမှ အလိုအလျောက် မတင်ပါ —
Discussions enable လုပ်တာ၊ category/label ဖန်တီးတာ၊ pin
လုပ်တာတွေက repo file နဲ့ လုပ်လို့မရတဲ့ GitHub web-UI owner
step တွေပါ။ `SUPPORT.md` နဲ့ Q&A discussion template မှာ
chapter အရေအတွက်ကို ၂၃ လို့ ပြင်ထားပြီ။

## crates.io အဆင်သင့်ဖြစ်မှု (ပြန်စစ်ပြီး၊ publish မလုပ်ရသေး)

Metadata က အရင်ကတည်းက ရှိပြီးသား (chapter 14)၊ v2.4 မှာ
အစအဆုံး ပြန်စစ်ပြီး တကယ့် defect တစ်ခုကို ပြင်ထားတယ်။

- `cargo package --list` — file ၁၆၉ ခု၊ **`app/**` leakage
  လုံးဝမရှိ** (~61 MB Flutter app ကို exclude လုပ်ထားတယ်၊
  `web/` က ပါဝင်တယ်)။
- `cargo publish --dry-run` — **pass ဖြစ်တယ်** — file ၁၆၉ ခု
  package လုပ်တယ်၊ 3.5 MiB (compressed 883.2 KiB၊ 10 MiB
  limit ထက် အများကြီး နည်းတယ်)၊ packaged crate က သီးခြား
  compile ရတယ်။ ဘာမှ upload မလုပ်ပါ၊ dry-run က upload
  မလုပ်ခင် ရပ်အောင် design လုပ်ထားတာပါ။
- Binary နှစ်ခု ပါတယ် (`mm-ai-train` CLI + `mm-ai-train-engine`
  demo)၊ ဒါကြောင့် `default-run = "mm-ai-train"` ထည့်ထားတယ် —
  `cargo run` သက်သက်ဆိုရင် CLI ကို ဆိုလိုတယ်။ Demo banner
  ကလည်း "v0.2" လို့ မပြောတော့ဘဲ crate version ကို print
  လုပ်တယ်။
- နာမည် `mm-ai-train-engine` — crates.io/docs.rs မှာ ရှိတာ
  မတွေ့လို့ မယူရသေးဘူးလို့ ထင်ရပေမယ့်၊ အဲဒါကို ပထမဆုံး
  တကယ့် publish ကပဲ အတည်ပြုနိုင်ပြီး နာမည်ကို အမြဲတမ်း
  claim လုပ်သွားပါမယ်။
- Owner ပဲ လုပ်ရမှာတွေ — crates.io account + verified email +
  token၊ publish ဆုံးဖြတ်ချက်၊ README relative link တွေ
  crates.io မှာ အလုပ်လုပ်အောင် v2.4.0 ကို GitHub ဆီ အရင်
  push တာ။ အဲဒီအချိန်အထိ
  `documentation = "https://docs.rs/mm-ai-train-engine"` က
  ရည်မှန်းချက်ပဲ ဖြစ်ပြီး live လို့ link မလုပ်ပါနဲ့။

## App — About Docs row (1.21.0)

Settings → About မှာ engine-version row အောက်မှာ **Docs ·
လမ်းညွှန်** row ပါလာတယ် (EN+MY လမ်းညွှန်၊ chapter ၂၃ ခန်း၊
မေးခွန်း/bug ဘယ်မှာ တင်ရမလဲ)၊ engine မရှိရင် မရှိဘူးလို့
ရိုးသားစွာ ပြတဲ့ label က ဆက်ရှိနေတယ်။
`app/test/v24_about_docs_test.dart` က phone (360×640) နဲ့
desktop (1280×800) width၊ light နဲ့ dark mode နှစ်မျိုးလုံးမှာ
စစ်ထားတယ်။ Version string တွေ နေရာတိုင်းမှာ sync လုပ်ထားပြီ —
pubspec `1.21.0+23`၊ About၊ app README၊ issue/discussion
template placeholder များ။

## v2.4 မှာ မပါတာတွေ

iOS green run၊ device test၊ signing၊ App Store setup မရှိသေးပါ
(နောက် CI run က ဆုံးဖြတ်ပါမယ်)၊ `Podfile.lock` မရှိသေးပါ
(Mac လိုတယ်)၊ crates.io publish မလုပ်ရသေးပါ (owner
ဆုံးဖြတ်ချက်/token)၊ Discussions ကို repo ကနေ enable
မလုပ်ထားပါ (owner web-UI step များ၊ draft အဆင်သင့်)၊ MP3/OGG
decoding မပါပါ (audio က WAV/FLAC ပဲ ဆက်ဖြစ်နေမယ်)။
