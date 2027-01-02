# Release listing SIGPIPE ပြင်ဆင်မှုနှင့် version sweep (v3.1.1)

Engine 3.1.1, app 1.28.1။ Model format, CLI behaviour, asset
name နဲ့ release job ဘာမှ မပြောင်းပါ။ ဒီ patch က v3.1 desktop
bundle job များ (အခန်း ၃၀) က archive တွေ အမှန်တကယ် ကောင်းနေပေမယ့်
release ကို fail စေနိုင်တဲ့ နည်းတစ်ခုကို ပြင်တာပါ — bundle listing
preview ကို `head` ဆီ pipe လုပ်ထားတာပါ။

## Bug: pipefail အောက်က listing | head

Package လုပ်ပြီးနောက် desktop job နှစ်ခုက archive အတွင်းပါတာကို
log မှာ preview ပြပါတယ်:

```bash
# desktop-linux (v3.1)
tar -tzf mm-ai-train-app-linux-x64.tar.gz | head -20
# desktop-windows (v3.1)
python -m zipfile -l mm-ai-train-app-windows-x64.zip | head -20
```

Step နှစ်ခုစလုံး `set -euo pipefail` အောက်မှာ run ပါတယ်။
Listing က pipe buffer ထက် ကြီးလာရင် (Flutter desktop bundle
မှာ file ၂၀ ထက် အများကြီး ပိုပါပါတယ်) ဒီ ပေါင်းစပ်မှုက ထောင်ချောက်
ဖြစ်ပါတယ် — `head` က ၂၀ ကြောင်း ပြပြီး ထွက်သွားတယ်၊ producer က
ဖတ်သူမရှိတဲ့ pipe ထဲ ဆက်ရေးနေပြီး သေသွားတယ် — `tar` က SIGPIPE
(exit 141), `zipfile` က `BrokenPipeError` (exit 1) နဲ့ပါ။
`pipefail` က pipeline တစ်ခုလုံးကို၊ ဒါကြောင့် step နဲ့ release
job ကိုပါ fail စေပါတယ် — archive က မှန်မှန်ကန်ကန် ဆောက်ပြီးသား
ဖြစ်ပြီး bundle မှာ ဘာမှ မမှားပေမယ့်ပါ။ Listing အသေးတွေက pipe
buffer ထဲ ဆန့်လို့ pass ပါတယ် — ဒါကြောင့် ဒီ bug မျိုးက bundle
ကြီးလာတဲ့အထိ ပုန်းနေတတ်ပါတယ်။

မပြင်ခင် local မှာ အတည်ပြုပြီးသားပါ — entry ၅,၀၀၀ ပါတဲ့ archive
ကို `set -euo pipefail` အောက်မှာ စမ်းတော့ tar ပုံစံဟောင်း exit
141, zipfile ပုံစံဟောင်း `BrokenPipeError` နဲ့ exit 1 ဖြစ်ပြီး
အောက်က ပုံစံသစ်က နှစ်ခုစလုံး exit 0 ပါ။

## ပြင်ဆင်မှု: temp file သို့ redirect, ပြီးမှ head

```bash
# desktop-linux (v3.1.1)
tar -tzf mm-ai-train-app-linux-x64.tar.gz > /tmp/linux-bundle-listing.txt
head -20 /tmp/linux-bundle-listing.txt
# desktop-windows (v3.1.1)
python -m zipfile -l mm-ai-train-app-windows-x64.zip > /tmp/windows-bundle-listing.txt
head -20 /tmp/windows-bundle-listing.txt
```

Listing ကို temp file ထဲ အပြည့်အဝ ရေးပါတယ် (archive ကို အစကနေ
အဆုံး ဖတ်လို့ရကြောင်းလည်း သက်သေပြပါတယ် — ပြတ်တောက်/ပျက်စီးနေတဲ့
archive ဆိုရင် ဒီမှာ fail ဆဲပါ၊ fail သင့်ပါတယ်)၊ ပြီးမှ `head` က
file ကို ဖတ်ပါတယ်။ Log မှာ ၂၀ ကြောင်း preview အတူတူပဲ၊ producer
ကျိုးနိုင်တဲ့ pipe မရှိတော့ပါ။ ဒါက iOS CI job က `nm` output အတွက်
လိုက်နာပြီးသား စည်းမျဉ်းအတူတူပါ (file ထဲ capture လုပ်၊
`nm | grep -q` ဘယ်တော့မှ မလုပ်၊ အခန်း ၂၃)။

`scripts/check-ffi-symbols.py` က plain Linux ပေါ်မှာ gate စစ်ပါတယ်
— listing|head ပုံစံ (`tar -t... | head` သို့မဟုတ်
`zipfile -l ... | head`) ကို `release.yml` ဘယ်နေရာမှာမှ ခွင့်မပြု၊
အထက်က redirect ပုံစံ နှစ်ခုစလုံး လိုအပ်ပါတယ်၊ ဒါကြောင့် pipe က
နောက်ပိုင်း edit မှာ ပြန်ဝင်လာလို့ မရပါ (negative-tested:
`| head` ပြန်ထည့်ရင် gate fail ပါတယ်)။

## မပြောင်းတာများ

Release က v3.1 က asset ၇ ခုနဲ့ `SHA256SUMS` အတိအကျပဲ ဖြစ်ဆဲပါ —
desktop app bundle ၃ ခု (Linux tar.gz, Windows zip, fat Rust
dylib ပါတဲ့ macOS universal zip), CLI archive ၃ ခုနဲ့ Android
APK ဖြစ်ပြီး checksum မရေးခင် exact set နဲ့ gate လုပ်ပါတယ်
(အခန်း ၃၀)။ macOS bundle step မှာ ဒီ bug မရှိခဲ့ပါ — listing
မပြဘဲ zip ကို `ls` ပဲ ပြပါတယ်။ Signing ကန့်သတ်ချက်တွေ မပြောင်းပါ
— macOS unsigned/ad-hoc (Gatekeeper သတိပေးတယ်), Android က owner
keystore မရှိမချင်း debug-signed, iOS က simulator သာ verified ပါ။

## Version sweep + app About (1.28.1)

Surface အားလုံး တူညီပါပြီ — engine 3.1.1, `app/pubspec.yaml`
1.28.1+31, About app/build/engine label များ, Docs row
"31 chapters", README version line နဲ့ အခန်းစာရင်း, docs index
(အခန်း ၃၁ EN+MY), app README, SUPPORT, issue/Q&A template များ,
labels list နဲ့ community pack ကို v3.1.1/31 chapters သို့ refresh
(file များသာ — ဘာမှ post/create မလုပ်ပါ)။ သမိုင်းဝင်
အခန်း/changelog entry တွေက သူတို့ version အတိုင်း ထားပါတယ်။
`app/test/v311_about_docs_test.dart` က phone/desktop width,
light/dark mode မှာ စစ်ထားပြီး absent-engine label အမှန်အတိုင်း
ပြတာလည်း ပါပါတယ်။

## v3.1.1 မှာ မပါသေးတာများ

Desktop bundle တွေက tag ရဲ့ release run က runner တွေပေါ်မှာ
green ဖြစ်မှသာ proven ပါ၊ အရင်မဟုတ်ပါ — ဒီ fix က အဲဒီ run က
သိပြီးသား false-failure နည်းတစ်ခုကို ဖယ်တာဖြစ်ပြီး bundle တွေကို
သူ့ဘာသာ proven မလုပ်ပါ။ Apple platform နှစ်ခုစလုံးမှာ committed
`Podfile.lock` မရှိသေးပါ (အခန်း ၂၉)၊ Developer ID
signing/notarization, iOS device/signing/TestFlight/App Store နဲ့
Android release keystore က owner-gated ဖြစ်ဆဲပြီး claim မလုပ်ပါ၊
crates.io publish မလုပ်ရသေး (owner decision/token)၊ label နဲ့
Discussion တွေကို repo ကနေ create/post မလုပ်ပါ (owner web-UI
step များ)။
