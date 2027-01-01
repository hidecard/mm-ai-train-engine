# iOS CI late-failure hardening နှင့် version sweep (v2.8)

Engine 2.8.0, app 1.25.0။ Model format နဲ့ CLI behaviour ဘာမှ
မပြောင်းပါ။ iOS CI job က အခု 4m25 လောက် run ပြီးမှ exit 1
ဖြစ်တယ် — v2.5 (Xcode select, ~15s), v2.6 (x86_64 rust-std
target), v2.7 (bare script invocation) တို့မှာ ပြင်ခဲ့တဲ့ early
failure တွေနဲ့ မတူဘဲ pod install / xcodebuild / link အထိ
နက်နက်ရှိုင်းရှိုင်း ရောက်ပြီးမှ fail တာပါ။ ဒီ release က late
stage အားလုံးကို static audit လုပ်ပြီး ဖြစ်နိုင်တဲ့ failure
တစ်ခုချင်းစီကို harden လုပ်တယ် — ပြီးတော့ version surface
အားလုံးကို engine 2.8.0 / app 1.25.0 / docs 27 chapters သို့
sweep လုပ်တယ်။

## Audit: ဖြစ်နိုင်တဲ့ late failure များ (အစဉ်လိုက်)

1. **x86_64 simulator slice vs arm64-only Rust archive (အဖြစ်နိုင်
   ဆုံး)။** `EXCLUDED_ARCHS` ဘယ်နေရာမှာမှ မရှိခဲ့ဘူး။ Staged
   simulator library က `aarch64-apple-ios-sim` သာ ဖြစ်တယ်
   (v2.6 ကတည်းက x86_64 slice မရှိ) — Xcode/CocoaPods က x86_64
   simulator slice ကိုပါ build လုပ်ရင် `-force_load` က `ld`
   ထဲမှာ `mmte_*` symbol ပျောက်လို့ fail မယ်။ Build စပြီး
   မိနစ်အနည်းငယ်ကြာမှ fail တဲ့ observed timing နဲ့ အတိအကျ
   ကိုက်တယ်။
2. **`Podfile.lock` မရှိဘဲ implicit `pod install`။** Pods ကို
   `flutter build` အတွင်းမှာ install လုပ်ပြီး run တိုင်း fresh
   resolve လုပ်နေတယ် (lock commit မလုပ်ရသေး — generate
   လုပ်ဖို့ Mac လိုတယ်)။ Resolve / specs-repo / Ruby-CocoaPods
   failure က Flutter log ထဲမှာ ပုန်းနေပြီး compile failure
   နဲ့ ခွဲမရဘူး။
3. **Stage script က arch မစစ်ဘူး။** Xcode link လုပ်မယ့် arch
   တွေ staged slice ထဲမှာ ပါမပါ မစစ်ဘဲ copy လုပ်တယ် — ဒါကြောင့်
   failure (1) က အကြောင်းရင်း မပေါ်ဘဲ cryptic link error
   အဖြစ်သာ ပေါ်တယ်။
4. **Deployment target က project level မှာသာ။** Runner နဲ့
   RunnerTests က 13.0 ကို inherit လုပ်ထားတယ် — pod xcconfig
   ဒါမှမဟုတ် template drift က effective target ကို တိတ်တိတ်
   ပြောင်းနိုင်တယ်။
5. **nm check / app-bundle path။** Hardened ပြီးသား (file
   capture, debug-dylib scan) — ဆက်ထားပြီး linked arch တွေ
   log ထဲ ပေါ်အောင် `lipo -archs` output ထပ်ထည့်တယ်။

## Hardening

- **Simulator arch:** `project.pbxproj` configuration 9 ခုလုံး
  (project + Runner + RunnerTests × Debug/Release/Profile)
  မှာ `"EXCLUDED_ARCHS[sdk=iphonesimulator*]" = x86_64`၊ Podfile
  `post_install` မှာ pod target တိုင်းအတွက်
  `EXCLUDED_ARCHS[sdk=iphonesimulator*] = 'i386 x86_64'`။
  `IPHONEOS_DEPLOYMENT_TARGET = 13.0` ကိုလည်း configuration
  9 ခုလုံးမှာ explicit ထားပြီ။
- **Stage script:** platform/archs/deployment target ကို print
  လုပ်ပြီး staged archive ထဲမှာ `$ARCHS` arch အားလုံး ပါမပါ
  `lipo -archs` နဲ့ စစ်တယ် — မကိုက်ရင် `EXCLUDED_ARCHS` ကို
  fix အဖြစ် နာမည်တပ်ပြီး ချက်ချင်း fail တယ် (Linux မှာ fake
  `xcrun` နဲ့ simulate လုပ်ပြီး: arm64 pass, arm64+x86_64 က
  named error နဲ့ fail)။
- **Split, named, verbose CI step များ:** toolchain diagnostics
  → Rust targets → FFI parity → build+stage Rust → verify staged
  libraries → Flutter setup → `flutter pub get`
  (`Generated.xcconfig` ရှိမရှိ assert — Podfile က လိုတယ်) →
  **CocoaPods install (explicit, verbose)** → resolved build
  settings (non-fatal: `ARCHS`/`EXCLUDED_ARCHS`/deployment
  target) → simulator build (verbose) → nm symbol check →
  failure summary (error lines + log tails) → artifact upload
  **always**။
- **Podfile.lock handling:** lock ရှိရင် `pod install
  --deployment --verbose` က resolution ကို pin လုပ်ပြီး drift
  ရှိရင် fail မယ် — မရှိရင် plain `pod install --verbose` က
  generate လုပ်မယ်၊ step က `Podfile.lock` + `Pods/` ရှိမရှိ
  assert လုပ်ပြီး lock နဲ့ SHA-256 ကို print လုပ်တယ်၊
  artifact upload မှာ `app/ios/Podfile.lock` ကို run တိုင်း
  ထည့်ထားတယ် — ဒါကြောင့် lock generate ဖြစ်တဲ့ ပထမဆုံး run
  က commit လုပ်ရမယ့် file ကို ထုတ်ပေးပြီး နောက်ပိုင်း
  `--deployment` က ဆက်ယူမယ်။ `--repo-update` မသုံးပါ (spec-repo
  clone နှေးတယ်)။
- **Gate:** `scripts/check-ffi-symbols.py` (Ubuntu, Mac မလို) က
  9× `EXCLUDED_ARCHS` + 9× deployment target, Podfile exclusion,
  stage-script arch check, pub-get → pods → build → nm အစဉ်နဲ့
  named step များ, pod-install form နှစ်မျိုးလုံး, lock artifact
  တို့ကို require လုပ်ပြီး `--repo-update` ကို တားတယ်။
  Negative-test လုပ်ပြီး: `EXCLUDED_ARCHS` တစ်ခုဖြုတ်တာ,
  `--deployment` form ဖြုတ်တာ, Podfile exclusion ဖြုတ်တာ
  တစ်ခုချင်းစီ gate fail ဖြစ်တယ်။

**Honest limit: Apple hardware မှာ unverified ဖြစ်ဆဲ။** ဒါက
static audit + Linux gate/simulation သာ ဖြစ်တယ် — iOS job က
Mac runner မှာ ပထမဆုံး green မဖြစ်မချင်း `continue-on-error`
ဆက်ထားမယ်၊ simulator green ကလည်း device/App Store
verification မဟုတ်သေးပါ။ နောက် run မှာ ဆက် fail ရင် named
step + failure summary + uploaded logs/lock က stage နဲ့
အကြောင်းရင်းကို တိုက်ရိုက် ပြလိမ့်မယ်။

## Version sweep + app About (1.25.0)

Surface အားလုံး ကိုက်ညီသွားပြီ — engine 2.8.0,
`app/pubspec.yaml` 1.25.0+27, About app/build/engine label များ,
Docs row "27 chapters", README + docs index (chapter 27 EN+MY
စာရင်းပါ), SUPPORT, issue/Q&A template များ, labels list,
community pack ကို v2.8.0/27 chapters သို့ refresh (file များသာ
— ဘာမှ post/create မလုပ်ပါ)။ Historical chapter/changelog
entry တွေက သူတို့ version အတိုင်း ထားတယ်။
`app/test/v28_about_docs_test.dart` က phone/desktop width,
light/dark mode မှာ honest absent-engine label အပါအဝင်
cover လုပ်ထားတယ်။

## v2.8 မှာ မပါတာတွေ

iOS green run, device test, signing, App Store setup မပါသေး
(နောက် CI run က ဆုံးဖြတ်မယ် — generated `Podfile.lock` ပေါ်လာရင်
`ios-build-log` artifact ကနေ commit လုပ်ပါ) — crates.io
publish မလုပ်သေး (owner decision/token) — labels နဲ့
Discussions ကို repo ကနေ create/post မလုပ်သေး (owner web-UI
step များ, list နဲ့ checklist အဆင်သင့်) — Intel x86_64 simulator
slice မရှိ (arm64 simulator သာ) — MP3/OGG decoding မရှိ (audio က
WAV/FLAC သာ)။ Parallel audit က ထပ်တွေ့ပြီး နောက် release
အတွက် ထားခဲ့တာများ — macOS မှာ committed Podfile မရှိ (ပထမဆုံး
`flutter build macos` က auto-generate လုပ်မယ်; Release က
universal build လုပ်ပေမယ့် staged Rust dylib က single-arch),
`release.yml` က Apple app ဘာမှ မဆောက်ပါ (macOS entry က
floating `macos-latest` ပေါ်က Rust CLI သာ)။
