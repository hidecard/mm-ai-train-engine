# Windows desktop runner pin နှင့် version sweep (v3.1.2)

Engine 3.1.2, app 1.28.2။ Model format, CLI behaviour, asset
name နဲ့ release job ဘာမှ မပြောင်းပါ။ ဒီ patch က v3.1
(အခန်း ၃၀) က Windows desktop bundle job ကို ပြင်တာပါ — အဲဒီ
job က `windows-latest` runner image ပေါ်မှာ float လုပ်နေပြီး
အဲဒီ image က သူ့အောက်မှာ ရွေ့သွားခဲ့ပါတယ်။

## Bug: windows-latest က Visual Studio အသစ်ဆီ float ဖြစ်သွားခြင်း

`release.yml` ထဲက `desktop-windows` job က `windows-latest`
ပေါ်မှာ run ပါတယ်။ `-latest` label ဆိုတာ version မဟုတ်ပါ —
GitHub က အချိန်နဲ့အမျှ image အသစ်တွေဆီ ပြန်ညွှန်းပြီး အခု
ညွှန်းနေတဲ့ image မှာ pinned Flutter 3.35.7 Windows/CMake
build က သုံးလို့မရတဲ့ Visual Studio ပါလာပါတယ် (v3.1.1
release run က VS16 failure)။ ဒါကြောင့် job က packaging
မလုပ်ခင် Flutter Windows build step မှာပဲ သေသွားပါတယ် —
`mm-ai-train-app-windows-x64.zip` မထွက်ဘဲ publish job ရဲ့
exact 7-asset gate (အခန်း ၃၀) က Windows bundle မပါတဲ့
release ကို တင်ဖို့ မှန်မှန်ကန်ကန် ငြင်းခဲ့ပါတယ်။ Bundle
code, staged Rust DLL နဲ့ packaging step တွေဆီ မရောက်ခဲ့ပါ
— သူတို့မှာ ဘာမှ မမှားပါ၊ မြေပြင်က ရွေ့သွားတာပါ။

ဒါက Apple job တွေ ကာကွယ်ပြီးသား failure ပုံစံအတူတူပါ —
pinned toolchain အောက်က floating runner က red release
build ကို ပြန်ထုတ်လို့မရအောင် လုပ်ပါတယ်၊ ဒါကြောင့် macOS
job တွေက `macos-latest` အစား `macos-26` ကို pin ထားတာပါ
(v3.0, အခန်း ၂၉)။

## ပြင်ဆင်မှု: desktop-windows အတွက်သာ windows-2022 pin

```yaml
  desktop-windows:
    name: Build (mm-ai-train-app-windows-x64)
    # v3.1.2: pinned windows-2022 (known-good VS for the
    # pinned Flutter 3.35.7 build); windows-latest floated
    # to a Visual Studio it cannot use (VS16 failure).
    runs-on: windows-2022
```

`windows-2022` က ဒီ toolchain အတွက် known-good image ပါ —
သူ့ Visual Studio က pinned Flutter 3.35.7 build မျှော်လင့်တဲ့
တစ်ခုဖြစ်လို့ `flutter build windows --release` က float
မဖြစ်ခင်ကလို configure/build လုပ်ပါတယ်။ Pin ကို ဒီ job
တစ်ခုတည်းအတွက်သာ ရည်ရွယ်ပြီး ကန့်သတ်ထားပါတယ်။ Workflow
အတူတူထဲက Rust CLI matrix entry နဲ့ `ci.yml` matrix က
`windows-latest` ပေါ်မှာပဲ ဆက်ရှိပါတယ် — သူတို့က Rust သာ
compile လုပ်ပြီး Visual Studio/CMake မပါဘဲ fail လည်း
မဖြစ်ခဲ့ပါ၊ သူတို့ကိုပါ pin ရင် အကြောင်းမဲ့ freeze လုပ်ရုံပဲ
ဖြစ်ပါမယ်။ Flutter pin က Visual Studio အသစ်ကို support
လုပ်တဲ့ version ဆီ ရွေ့တဲ့အခါ ဒီ job လည်း သူနဲ့အတူ ရွေ့နိုင်ပါတယ်
— ရည်ရွယ်ပြီး သူ့ change သီးသန့်နဲ့ ရွေ့ရမှာဖြစ်ပြီး label က
တိတ်တိတ်လေး ပြန်ညွှန်းလို့ ရွေ့တာ မဟုတ်ပါ။

`scripts/check-ffi-symbols.py` က plain Linux ပေါ်မှာ gate
စစ်ပါတယ် — `desktop-windows` job block (`desktop-macos`
အထိ) အတွင်းမှာသာ ကန့်သတ်ပြီး `runs-on: windows-2022`
လိုအပ်ကာ အဲဒီထဲမှာ `windows-latest` ကို တားပါတယ်၊ ဒါကြောင့်
job က နောက်ပိုင်း edit မှာ ပြန် float လို့ မရဘဲ CLI matrix
entry ကတော့ သူ့ `windows-latest` ကို ဆက်ထားနိုင်ပါတယ်
(negative-tested: job ထဲ `windows-latest` ပြန်ထည့်ရင် gate
fail ပြီး matrix entry တစ်ခုတည်းဆိုရင် မ� fail ပါ)။

## မပြောင်းတာများ

Release က v3.1 က asset ၇ ခုနဲ့ `SHA256SUMS` အတိအကျပဲ
ဖြစ်ဆဲပါ — desktop app bundle ၃ ခု (Linux tar.gz, Windows
zip, fat Rust dylib ပါတဲ့ macOS universal zip), CLI archive
၃ ခုနဲ့ Android APK ဖြစ်ပြီး checksum မရေးခင် exact set နဲ့
gate လုပ်ပါတယ် (အခန်း ၃၀)၊ v3.1.1 archive listing fix
(အခန်း ၃၁) ကိုလည်း မထိပါ။ Signing ကန့်သတ်ချက်တွေ
မပြောင်းပါ — macOS unsigned/ad-hoc (Gatekeeper သတိပေးတယ်),
Android က owner keystore မရှိမချင်း debug-signed, iOS က
simulator သာ verified ပါ။

## Version sweep + app About (1.28.2)

Surface အားလုံး တူညီပါပြီ — engine 3.1.2, `app/pubspec.yaml`
1.28.2+32, About app/build/engine label များ, Docs row
"32 chapters", README version line နဲ့ အခန်းစာရင်း, docs
index (အခန်း ၃၂ EN+MY), app README, SUPPORT, issue/Q&A
template များ, labels list နဲ့ community pack ကို
v3.1.2/32 chapters သို့ refresh (file များသာ — ဘာမှ
post/create မလုပ်ပါ)။ သမိုင်းဝင် အခန်း/changelog entry တွေက
သူတို့ version အတိုင်း ထားပါတယ်။
`app/test/v312_about_docs_test.dart` က phone/desktop width,
light/dark mode မှာ စစ်ထားပြီး absent-engine label
အမှန်အတိုင်း ပြတာလည်း ပါပါတယ်။

## v3.1.2 မှာ မပါသေးတာများ

Windows bundle က tag ရဲ့ release run က runner တွေပေါ်မှာ
green ဖြစ်မှသာ proven ပါ၊ အရင်မဟုတ်ပါ — ဒီ pin က
known-good image ကို ပြန်ထားပေးတာဖြစ်ပြီး bundle ကို
သူ့ဘာသာ proven မလုပ်ပါ။ Apple platform နှစ်ခုစလုံးမှာ
committed `Podfile.lock` မရှိသေးပါ (အခန်း ၂၉)၊ Developer
ID signing/notarization, iOS device/signing/TestFlight/App
Store နဲ့ Android release keystore က owner-gated ဖြစ်ဆဲပြီး
claim မလုပ်ပါ၊ crates.io publish မလုပ်ရသေး (owner
decision/token)၊ label နဲ့ Discussion တွေကို repo ကနေ
create/post မလုပ်ပါ (owner web-UI step များ)။
