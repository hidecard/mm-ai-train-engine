# Desktop release bundle များ၊ macOS CI first green နှင့် version sweep (v3.1)

Engine 3.1.0, app 1.28.0။ Model format နဲ့ CLI behaviour မပြောင်းပါ။
ဒီ release က v3.0 release-asset ကွက်လပ်ကို ပြင်တာပါ — v3.0 GitHub
Release မှာ CLI archive ၃ ခုနဲ့ Android APK ပဲ ပါပြီး desktop app
သုံးသူတွေ download လုပ်စရာ bundle မရှိခဲ့ပါ။ `release.yml` ကို v2.9
နဲ့ တိုက်စစ်ကြည့်တော့ desktop bundle တွေက အရင်ကတည်းက မပါခဲ့တာပါ
(v3.0 မှာ ပျောက်သွားတာ မဟုတ်ပါ) — workflow က CLI matrix နဲ့ APK
ပဲ အမြဲ build လုပ်ခဲ့တာပါ။ v3.1 မှာ desktop job တွေ ထည့်ပြီး
publish step ကို exact asset set နဲ့ gate လုပ်ကာ macOS CI first
green ပြီးနောက် mask ကို ဖြုတ်ပါတယ်။

## Release asset ၇ ခု (exact set, gate ပါပြီး)

Release တိုင်းမှာ အောက်ပါ ၇ ခုနဲ့ အားလုံးကို လွှမ်းတဲ့
`SHA256SUMS` ပဲ တင်ပါတယ်:

| Asset | ဘာလဲ |
|---|---|
| `mm-ai-train-app-linux-x64.tar.gz` | Flutter Linux bundle + Rust engine (`lib/libmm_ai_train_engine.so`) |
| `mm-ai-train-app-windows-x64.zip` | Flutter Windows bundle + Rust engine (exe ဘေးက `mm_ai_train_engine.dll`) |
| `mm-ai-train-app-macos-universal.zip` | Flutter macOS `.app`, universal (arm64 + Intel), `Contents/Frameworks/` ထဲမှာ fat Rust dylib |
| `mm-ai-train-linux-x64.tar.gz` | CLI သာ |
| `mm-ai-train-windows-x64.zip` | CLI သာ |
| `mm-ai-train-macos-arm64.tar.gz` | CLI သာ (arm64) |
| `mm-ai-train-android.apk` | Android app (owner keystore မရှိမချင်း debug-signed, အခန်း ၁၀) |

Publish job က တခြား set ဆိုရင် release မလုပ်ပါ — gate step က
download လုပ်ထားတဲ့ artifact တွေကို မျှော်လင့်ထားတဲ့ စာရင်းအတိအကျနဲ့
တိုက်စစ်ပြီး (လိုနေရင်ဖြစ်ဖြစ် ပိုနေရင်ဖြစ်ဖြစ် diff ပြပြီး fail),
asset တိုင်း empty မဟုတ်ကြောင်း စစ်ကာ asset တစ်ခုကို တစ်ကြောင်းနှုန်း
`SHA256SUMS` ရေးပြီး `sha256sum -c` နဲ့ အတည်ပြုပြီးမှ တင်ပါတယ်
(`fail_on_unmatched_files: true`)။ Upload step တိုင်းမှာ
`if-no-files-found: error` ပါပြီး release job/step ဘယ်မှာမှ
`continue-on-error` မရှိပါ — bundle တစ်ခု fail ရင် မပါဘဲ
ထွက်သွားမယ့်အစား release တစ်ခုလုံး fail ပါတယ်။ v3.0 က အဲဒီလိုပဲ
မပြည့်ဘဲ ထွက်သွားခဲ့တာပါ။

## Desktop bundle တစ်ခုချင်း ဘယ်လို build လုပ်လဲ

- **Linux** (`desktop-linux`, ubuntu): GTK3 desktop build
  dependency တွေ (`clang cmake ninja-build pkg-config
  libgtk-3-dev liblzma-dev libstdc++-12-dev`) တင်ပြီး Rust cdylib ကို build ကာ
  `app/native/linux/` မှာ stage လုပ်ပါတယ် (`linux/CMakeLists.txt`
  က `bundle/lib/` ထဲ ထည့်ပေးတယ်)၊ ပြီးရင်
  `flutter build linux --release`။ Executable, `lib/libapp.so`
  (debug မဟုတ် release), `lib/libmm_ai_train_engine.so` သုံးခုလုံး
  bundle ထဲ ပါကြောင်း စစ်ပြီးမှ package လုပ်ပါတယ် — Rust engine
  မပါတဲ့ bundle က Dart fallback ကို တိတ်တိတ်လေး ပြောင်းသုံးမှာမို့
  အဲဒါမျိုး မတင်ဘဲ fail လုပ်ပါတယ်။
- **Windows** (`desktop-windows`, windows-latest):
  `mm_ai_train_engine.dll` ကို `app/native/windows/` မှာ stage
  (`windows/CMakeLists.txt` က loader ရှာတဲ့ exe ဘေးမှာ ထားပေးတယ်)၊
  `flutter build windows --release`၊ exe + DLL + `data/app.so`
  စစ်ပြီး bundle folder ကို zip လုပ်ပါတယ်။
- **macOS** (`desktop-macos`, `macos-26` pin): Release build က
  universal မို့ stage လုပ်ထားတဲ့ Rust dylib က **fat** ဖြစ်ရပါမယ် —
  `aarch64-apple-darwin` နဲ့ `x86_64-apple-darwin` နှစ်ခုလုံး build
  ပြီး `lipo -create` နဲ့ `app/native/macos/` ထဲ ပေါင်းကာ slice
  နှစ်ခုလုံး ပါကြောင်း assert လုပ်တယ်၊ CI နဲ့ အတူတူ explicit
  verbose `pod install` (Podfile.lock handling ပါပြီး) လုပ်ပြီး
  `flutter build macos --release`။ Bundle ထဲက
  `Contents/Frameworks/libmm_ai_train_engine.dylib` မှာ arch
  နှစ်ခုလုံးနဲ့ `mmte_*` symbol အကုန် (nm + gate script) ပါကြောင်း
  စစ်ပြီး `.app` ကို `ditto -c -k --keepParent` နဲ့ zip လုပ်ပါတယ်
  (bundle မပျက်အောင်)။ App က **unsigned/ad-hoc** ပါ — Developer ID
  signing + notarization က owner certificate လိုသေးလို့ ပထမဆုံး
  ဖွင့်ရင် Gatekeeper သတိပေးပါမယ် (right-click → Open)။ ဒီ
  ကန့်သတ်ချက်ကို ဖုံးမထားဘဲ ရေးထားပါတယ်။
- Local build တွေလည်း staging အတူတူရပါတယ်:
  `scripts/build-ffi.sh desktop` က `app/native/linux/` နဲ့
  `app/native/windows/` ကိုပါ stage လုပ်ပေးပြီ (macOS က အရင်က
  လုပ်ပြီးသား)၊ ဒါကြောင့် local `flutter build linux/windows
  --release` က fallback မဟုတ်ဘဲ Rust engine ကို bundle လုပ်ပါတယ်။

`scripts/check-ffi-symbols.py` က ဒါအားလုံးကို Linux ပေါ်မှာတင်
gate စစ်ပေးပါတယ် — desktop job သုံးခု, asset နာမည်များ (build job,
asset gate, SHA256SUMS command သုံးနေရာလုံးမှာ ပါရမယ်), staging
path များ, fat-dylib step များ, publish `needs`, gate → checksums →
upload အစဉ်, `release.yml` ထဲမှာ `continue-on-error` လုံးဝ
မရှိခြင်းတို့ပါ။ Negative-test လုပ်ထားပါတယ် (desktop job တစ်ခု
ဖြုတ်ရင် fail တယ်)။

## macOS CI first green — mask ဖြုတ်ပြီး (CI run #348)

v3.0 မှာ ထည့်တဲ့ `macos` CI job က first green မရမချင်း job-level
`continue-on-error` ပါခဲ့ပါတယ် — iOS က CI run #316 အထိ ရှိခဲ့တဲ့
စည်းမျဉ်းအတိုင်းပါ။ **First green က CI run #348 ပါ** — commit
ထားတဲ့ Podfile, explicit pod install, staged cdylib, debug build,
bundled-dylib nm check အားလုံး တကယ့် macOS runner ပေါ်မှာ
အောင်ခဲ့ပါတယ်။ v3.1 မှာ mask ဖြုတ်လိုက်လို့ macOS fail ရင်
workflow fail ပါပြီ၊ gate က `ci.yml` ထဲ job-level
`continue-on-error` ကို နောက်ထပ် လုံးဝ တားပါတယ်
(negative-test လုပ်ထားပြီး)။ CI က macOS debug (arm64,
`ONLY_ACTIVE_ARCH`) ပဲ build ဆက်လုပ်ပြီး universal Release build
က အပေါ်က release job ထဲမှာပါ။ iOS မပြောင်းပါ — simulator သာ
verified ပါ။

## Version sweep + app About (1.28.0)

Surface အားလုံး တူညီပါပြီ — engine 3.1.0, `app/pubspec.yaml`
1.28.0+30, About app/build/engine label များ, Docs row
"30 chapters", desktop bundle တွေ နာမည်တပ်ထားတဲ့ About
**Downloads** row အသစ်, README Download အပိုင်း (asset ၇ ခု +
SHA256SUMS) နဲ့ အခန်းစာရင်း, docs index (အခန်း ၃၀ EN+MY),
app README, SUPPORT, issue/Q&A template များ, labels စာရင်း,
v3.1.0/30 chapters သို့ refresh လုပ်ပြီး seed announcement
အသစ်ရေးထားတဲ့ community pack (file များသာ — ဘာမှ post/create
မလုပ်ပါ)။ သမိုင်းဝင် အခန်း/changelog entry တွေက သူတို့ version
အတိုင်းပါ။ Phone နဲ့ desktop width, light နဲ့ dark mode မှာ
`app/test/v31_about_docs_test.dart` က စစ်ပေးပါတယ် —
absent-engine label အမှန်အတိုင်း ပြတာပါ ပါပါတယ်။

## v3.1 မှာ မပါသေးတာများ

Windows/macOS desktop bundle တွေကို release workflow က သူတို့
runner ပေါ်မှာ build လုပ်တာပါ — v3.1 tag ရဲ့ release run green
ဖြစ်မှ သက်သေရမှာပါ၊ အရင်က မဟုတ်ပါ။ Linux bundle ကိုတော့ local
မှာပါ build လုပ်ပြီး စစ်ထားပါတယ်။ Apple platform နှစ်ခုလုံးမှာ
commit ထားတဲ့ `Podfile.lock` မရှိသေးပါ (CI artifact ကနေ commit
လုပ်ပါ၊ အခန်း ၂၉)။ Developer ID signing/notarization, iOS
device/signing/TestFlight/App Store — owner-gated ပဲ ရှိသေးပြီး
မပြောထားပါ။ Android APK က owner keystore မရှိမချင်း
debug-signed ပါ။ crates.io publish မလုပ်သေးပါ (owner
decision/token)။ Labels နဲ့ Discussions ကို repo ကနေ
create/post မလုပ်ပါ (owner web-UI step များ)။ Intel x86_64 iOS
simulator slice မရှိပါ။ MP3/OGG decoding မရှိပါ (audio က
WAV/FLAC ပဲ)။
