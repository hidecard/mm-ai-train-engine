# Apple Podfile + release audit, macOS CI, version sweep (v3.0)

Engine 3.0.0, app 1.27.0။ Model format နဲ့ CLI behaviour ဘာမှ
မပြောင်းပါ။ ဒီ release က chapter 28 မှာ ကျန်ခဲ့တဲ့ Apple gap
တွေရဲ့ safe ဖြစ်တဲ့ တစ်ဝက်ကို ပိတ်တယ် — macOS မှာ committed
Podfile မရှိ၊ platform နှစ်ခုလုံးမှာ committed `Podfile.lock`
မရှိ၊ `release.yml` က floating `macos-latest` runner ပေါ်မှာ
Apple app ဘာမှ မဆောက်ပါ။ iOS job က required ဖြစ်ပြီး green
ရပြီ (CI run #330) — ဒီမှာ ထည့်တာအားလုံးက Mac မရှိဘဲ ရေးထား
တာမို့ macOS CI run က သက်သေမပြမချင်း အဲဒီအတိုင်း label
တပ်ထားတယ်။

## macOS Podfile gap — file အနေနဲ့ ပိတ်ပြီး၊ build မသက်သေရသေး

- `app/macos/Podfile` ကို commit လုပ်ပြီ — Flutter 3.35.7
  `Podfile-macos` template ကနေ: `platform :osx, '10.15'`
  (project config ၃ ခုလုံးက `MACOSX_DEPLOYMENT_TARGET = 10.15`
  နဲ့ ကိုက်တယ်), `flutter_macos_podfile_setup`,
  `flutter_install_all_macos_pods`, Runner + RunnerTests
  target များ။ Native plugin က `file_picker` တစ်ခုတည်း —
  Rust engine က pod မဟုတ်ပါ၊ cdylib ကို Runner script phase က
  `app/native/macos/` ကနေ bundle လုပ်တယ်။
- `post_install` က pod တိုင်းကို `MACOSX_DEPLOYMENT_TARGET`
  10.15 floor တပ်တယ် (file_picker macOS podspec က 10.13
  ကြေညာထားတယ်) — iOS 13.0 floor ရဲ့ macOS twin။
- Podfile ရှိရင် Flutter tool က inject လုပ်တဲ့ Pods xcconfig
  include တွေကို `app/macos/Flutter/Flutter-Debug.xcconfig` /
  `Flutter-Release.xcconfig` မှာ ကြို commit လုပ်ထားတယ်
  (`#include? "Pods/Target Support Files/Pods-Runner/..."`) —
  ပထမဆုံး Mac build က working tree ကို မပြင်တော့ပါ။
- `macos` CI job အသစ် (pinned `macos-26`, debug သာ) က ios
  job ကို mirror လုပ်တယ် — diagnostics, gate,
  `cargo build --release --lib` ကို `app/native/macos/` သို့
  stage, `Flutter-Generated.xcconfig` ရှိမရှိ assert လုပ်တဲ့
  `flutter pub get`, Podfile.lock handling ပါတဲ့ explicit
  verbose `pod install`, verbose
  `flutter build macos --debug`, ပြီးရင် bundle ထဲက
  `Contents/Frameworks/libmm_ai_train_engine.dylib` မှာ
  `mmte_*` export အားလုံး defined ဖြစ်ကြောင်း nm check။
  Run တိုင်းမှာ failure summary + log/lock artifact။
- **ပထမဆုံး green မရမချင်း masked:** job မှာ job-level
  `continue-on-error: true` ပါတယ် — CI run #316 မတိုင်ခင် iOS
  မှာ ရှိခဲ့တဲ့ rule အတိုင်းပဲ။ ပထမဆုံး green run နောက်
  release မှာ ဖြုတ်ပြီး run number ကို `ci.yml` မှာ မှတ်ပါ။
  Gate က job-level mask ကို ဒီ job မှာသာ ခွင့်ပြုပြီး ios job
  မှာ ပြန်ပါလာရင် fail မယ်။
- **Debug သာ, ရိုးရိုးသားသား:** Debug က `ONLY_ACTIVE_ARCH`
  (runner ပေါ်မှာ arm64)။ Release build က universal ဖြစ်ပေမယ့်
  staged Rust dylib က single-arch မို့ Release/universal macOS
  က fat (arm64 + x86_64) dylib stage လုပ်ပြီး CI မှာ
  မဆောက်မချင်း unproven ပဲ။ Gate က အဲဒီအထိ CI ထဲမှာ
  `flutter build macos --release` ကို တားထားတယ်။ Runner
  Embed phase ကလည်း staged dylib arch တွေက `$ARCHS` ကို
  cover ဖြစ်ကြောင်း `lipo -archs` နဲ့ စစ်ပြီး mismatch ဆို
  ကျယ်ကျယ်လောင်လောင် fail မယ် (universal app ထဲက
  single-arch dylib က Dart fallback သို့ တိတ်တိတ် degrade
  မဖြစ်ရပါ — Linux-simulated) — `scripts/build-ffi.sh desktop`
  က macOS dylib ကို Embed phase ဖတ်တဲ့ `app/native/macos/`
  သို့ stage လုပ်တယ်၊ `app/build/ffi/` တည်းမဟုတ်ပါ။

## Podfile.lock handling prep (iOS + macOS)

Platform နှစ်ခုလုံးမှာ lock commit မလုပ်ရသေးသလို အတုလည်း
မလုပ်ပါ — lock အစစ်မှာ Mac (`pod install`) ကသာ ထုတ်နိုင်တဲ့
CocoaPods spec checksum တွေ ပါတယ်။ v3.0 က ပြင်ထားတာက:

1. `app/ios/.gitignore` နဲ့ `app/macos/.gitignore` နှစ်ခုလုံးက
   lock ကို explicit un-ignore လုပ်တယ် (`!Podfile.lock`) —
   `Pods/` ကတော့ ignored ဆက်ဖြစ်တယ်။ Generate လုပ်ပြီးသား
   lock ကို အမြဲ commit လုပ်လို့ရတယ်။
2. CI job နှစ်ခုလုံးက lock ကို တစ်ပုံစံတည်း handle လုပ်တယ် —
   lock commit ထားရင် `pod install --deployment --verbose`
   (resolution pin, drift ဖြစ်ရင် ကျယ်ကျယ်လောင်လောင် fail),
   lock မရှိရင် plain verbose `pod install` က generate လုပ်ပြီး
   step က SHA-256 နဲ့အတူ print, `ios-build-log` /
   `macos-build-log` artifact က upload လုပ်တယ်။
3. Owner အဆင့်: artifact က lock ကို download, မပြင်ဘဲ
   `app/ios/Podfile.lock` / `app/macos/Podfile.lock` အဖြစ်
   commit — နောက် run က `--deployment` သို့ သူ့ဘာသာ
   ပြောင်းမယ်။ Checksum တွေကို လက်နဲ့ မပြင်ပါနဲ့။
4. Gate: `scripts/check-ffi-symbols.py` က commit လုပ်ထားတဲ့
   lock တိုင်းဟာ CocoaPods lock အစစ် ဖြစ်ကြောင်း
   (`PODS:` / `DEPENDENCIES:` / `SPEC CHECKSUMS:` /
   `PODFILE CHECKSUM:` / `COCOAPODS:` section များ,
   `file_picker` resolved, 40-hex podfile checksum) စစ်ပြီး
   placeholder ဆို fail မယ်။ Linux ပေါ်မှာ negative-test
   လုပ်ပြီး။

## Release Apple gap audit

`release.yml` audit (v3.0) — safe fix တွေ လုပ်ပြီး၊ ကျန်တာ gate:

| Gap | v3.0 |
|---|---|
| macOS CLI က floating `macos-latest` ပေါ်မှာ | **ပြင်ပြီး:** `macos-26` pin (release + CI rust matrix), gate-checked — archive နာမည် မပြောင်း၊ binary က နာမည်အတိုင်း arm64 ဖြစ်ကြောင်း assert, build job 60m timeout |
| Release မှာ macOS app မပါ | မထည့်သေး — macOS debug CI green အရင်၊ ပြီးရင် Release/universal + fat dylib, ပြီးရင် signing/notarization (owner Apple ID/cert) ပြီးမှ app zip တင်မယ် |
| Release မှာ iOS app/IPA မပါ | မထည့်သေး — iOS က simulator-verified သာ — device build က signing/provisioning (owner) လိုတယ်၊ TestFlight/App Store က နောက်မှ |
| macOS CLI unsigned/unnotarized | မပြောင်း, မှတ်တမ်းတင်ပြီး — Gatekeeper က သတိပေးမယ် — Developer ID signing + notarization က owner certificate လိုတယ် |
| Android APK signing | မပြောင်း — owner keystore မရှိမချင်း debug-signed (chapter 10) |

Unproven Apple app ကို release ထဲ တင်တာက ဘာမှ မတင်တာထက်
ဆိုးတယ် — အစဉ်က CI green → universal/fat → signing →
release artifact, အဆင့်တိုင်း သက်သေနဲ့။

## Version sweep + app About (1.27.0)

Surface အားလုံး ကိုက်ညီသွားပြီ — engine 3.0.0,
`app/pubspec.yaml` 1.27.0+29, About app/build/engine label
များ, Docs row "29 chapters", README + docs index (chapter 29
EN+MY စာရင်းပါ), app README, SUPPORT, issue/Q&A template
များ, labels list, community pack ကို v3.0.0/29 chapters သို့
refresh (file များသာ — ဘာမှ post/create မလုပ်ပါ — welcome/
seed iOS status က chapter 28 နဲ့ ကိုက်အောင်
simulator-verified လို့ ပြောင်းပြီး)။ Historical
chapter/changelog entry တွေက သူတို့ version အတိုင်း
ထားတယ်။ `app/test/v30_about_docs_test.dart` က phone/desktop
width, light/dark mode မှာ honest absent-engine label အပါအဝင်
cover လုပ်ထားတယ်။

## v3.0 မှာ မပါတာတွေ

Platform နှစ်ခုလုံးမှာ committed `Podfile.lock` မရှိသေး (CI
artifact ကနေ commit လုပ်ပါ — prep အပေါ်မှာ) — macOS app
build က `macos` CI job ပထမဆုံး green မရမချင်း unproven
(အဲဒီအထိ masked) — Release/universal macOS, fat Rust dylib,
Developer ID signing/notarization, iOS
device/signing/TestFlight/App Store — အားလုံး ကျန်သေးပြီး
claim မလုပ်ပါ — `release.yml` မှာ Apple app မပါသေး (CLI သာ,
အခု pinned) — crates.io publish မလုပ်သေး (owner
decision/token) — labels နဲ့ Discussions ကို repo ကနေ
create/post မလုပ်သေး (owner web-UI step များ) — Intel x86_64
iOS simulator slice မရှိ — MP3/OGG decoding မရှိ (audio က
WAV/FLAC သာ)။
