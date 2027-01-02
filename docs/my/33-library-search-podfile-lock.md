# Library search/filter/sort, Podfile.lock freshness gate နှင့် version sweep (v3.2)

Engine 3.2.0, app 1.29.0. Model format နဲ့ CLI behaviour
မပြောင်းပါ။ ဒီ release က app polish နဲ့ Apple lockfile တွေအတွက်
နောက်ထပ် ရိုးသားတဲ့ အဆင့်ပါ — library ကို ရှာလို့ရလာပြီး၊ commit
လုပ်ထားတဲ့ `Podfile.lock` က ရှိရုံတင်မဟုတ်ဘဲ fresh ဖြစ်ကြောင်း
သက်သေပြရပါမယ်။

## App: model library search, kind filter, sort (1.29.0)

Model library page ရဲ့ list အပေါ်မှာ ထပ်ပါလာတာတွေက —

- **Search** — model နာမည်, kind label, format တွေနဲ့
  case-insensitive တိုက်ရှာတယ် (`fruit`, `FORECAST`, `gguf`
  အကုန်ရတယ်), clear ခလုတ်ပါတယ်။ မြန်မာ/English နာမည်နှစ်မျိုးလုံး
  substring အနေနဲ့ ကိုက်တယ်။
- **Kind chips** — `All` နဲ့ library ထဲမှာ တကယ်ရှိတဲ့ kind
  တစ်ခုချင်းစီ (MLP, Text Q&A, Image, Audio, Forecast,
  Ensemble), phone မှာ အလျားလိုက် scroll လုပ်လို့ရတယ်။
- **Sort** — Newest first (အရင်အစီအစဉ်), Name A–Z, Largest
  first။ View-only ပါ — sort လုပ်တာက library index ကို
  မပြင်ဘူး, tie ဖြစ်ရင် နာမည်ပြီးရင် id နဲ့ စီလို့ rebuild
  တိုင်းမှာ အစီအစဉ် တည်ငြိမ်တယ်။
- `X of Y models` count အရှင်နဲ့၊ library အလွတ် state နဲ့
  မတူတဲ့ no-match state + **Clear search & filters** ခလုတ်။

Logic က `app/lib/library.dart` ထဲက pure function
`filterSavedModels` ပါ (input list ကို မပြင်ဘူး), unit test
တိုက်ရိုက်နဲ့ phone (360×640) / desktop (1280×800) light+dark
widget test (`app/test/v32_library_search_test.dart`) နဲ့
စစ်ထားတယ် — search → no-match → clear နဲ့ kind chips အပါအဝင်။
Rename/delete/Use in Bot မပြောင်းပါ။

## Podfile.lock: freshness gate + commit runbook

Apple platform နှစ်ခုလုံးမှာ committed `Podfile.lock` အခုထိ
မရှိသေးဘူး, အဲဒါ တမင်ပါ — lock ကို Mac (သို့) macOS CI runner
ပေါ်မှာ CocoaPods က generate လုပ်ရတယ်, လက်ရေးရေးတာက
`pod install --deployment` က ငြင်းမယ့် placeholder ဖြစ်မယ်။
v3.2 က ထပ်ထည့်တာက commit လုပ်ပြီးရင် အဲဒီ lock က committed
Podfile အတွက် တကယ့် lock ဖြစ်ကြောင်း သက်သေပါ —

`scripts/check-ffi-symbols.py` က committed
`app/ios/Podfile.lock` / `app/macos/Podfile.lock` ရှိရင်
ထပ်လိုအပ်တာတွေက —

- `PODFILE CHECKSUM` က ဘေးက `Podfile` ရဲ့ SHA-1 နဲ့ တူရမယ် —
  CocoaPods က အဲဒီလိုတွက်တာမို့ stale lock (generate ပြီးမှ
  Podfile ပြင်ထားတာ) သို့ လက်ရေး� lock က Linux ပေါ်မှာတင်
  fail ဖြစ်မယ်, Mac run က `--deployment` မှာ မိနစ်အတော်ကြာမှ
  သေတာမျိုး မဖြစ်တော့ဘူး;
- `SPEC CHECKSUMS` value တိုင်း 40-hex SHA-1 ဖြစ်ရမယ်;
- `COCOAPODS:` က version ဖော်ပြရမယ်။

Negative-test လုပ်ပြီး — PODFILE CHECKSUM မှားတဲ့ lock က gate
fail, SHA-1 မှန်တဲ့ ပုံစံတူက pass။ (Test lock ကို ပြန်ဖျက်ပြီး —
ဒီ change က lock ဘာမှ commit မလုပ်ပါ။)

### တကယ့် lock တွေ commit လုပ်နည်း (owner/CI step, လမ်းကြောင်း မပြောင်း)

1. `main` ပေါ်က CI run တစ်ခု green ပြီးအောင် စောင့်ပါ —
   `ios` နဲ့ `macos` job တွေက explicit verbose
   `pod install` run ပြီး generate ဖြစ်တဲ့ `Podfile.lock`
   တစ်ခုချင်းစီကို SHA-256 နဲ့တကွ print ထုတ်ကာ artifact
   အဖြစ် upload လုပ်ထားပြီးသား (`app/ios/Podfile.lock`,
   `app/macos/Podfile.lock`)။
2. အဲဒီ run ရဲ့ artifact ကနေ lock နှစ်ခုလုံး download လုပ်ပြီး
   အဲဒီ path အတိအကျမှာ commit လုပ်ပါ (platform တစ်ခုချင်းစီရဲ့
   `.gitignore` မှာ explicitly un-ignore လုပ်ထားပြီးသား)။
3. `python3 scripts/check-ffi-symbols.py` run ပါ — အပေါ်က
   freshness check တွေ pass ရမယ်။
4. အဲဒီနောက်ပိုင်း CI က `pod install --deployment` သုံးလို့ pod
   resolution pin ဖြစ်သွားမယ်; Podfile သို့ `file_picker` pin
   ပြောင်းတိုင်း lock တွေ regenerate + re-commit လုပ်ပါ။

## Community seed pack

v3.2.0 / app 1.29.0 / 33 chapters သို့ refresh (welcome,
good-first-issues, labels, library search နဲ့ lock-freshness
gate ကို ဖော်ပြတဲ့ seed announcement)။ File များသာ — ဘာမှ
post/create မလုပ်ပါ; Discussions, labels, seed post တွေက
owner web-UI step အဖြစ်ပဲ ကျန်တယ်, အစီအစဉ်က
`docs/community/good-first-issues.md` checklist အတိုင်း။

## Version sweep + app About (1.29.0)

နေရာတိုင်း ကိုက်ညီပြီ — engine 3.2.0, `app/pubspec.yaml`
1.29.0+33, About app/build/engine label များ, Docs row
"33 chapters", README version line, docs index (chapter 33
EN+MY), app README, SUPPORT, issue/Q&A template များ, labels
စာရင်း, community pack။ Historical chapter/changelog
entry တွေက ကိုယ့် version အတိုင်း ကျန်တယ်။
`app/test/v32_about_docs_test.dart` နဲ့ phone/desktop
light+dark စစ်ထားတယ်, honest absent-engine label အပါအဝင်။

## v3.2 မှာ မပါတာ

Committed `Podfile.lock` အခုထိ မရှိ (အပေါ် runbook; CI
artifact သို့ Mac လိုတယ်)။ Developer ID
signing/notarization, iOS device/signing/TestFlight/App
Store, Android release keystore, crates.io publish တွေက
owner-gated အဖြစ်ပဲ ကျန်ပြီး claim မလုပ်ပါ။ Labels နဲ့
Discussions ကို repo ကနေ create/post မလုပ်ပါ။ v3.1 ရဲ့
desktop bundle များ, exact 7-asset gate, `SHA256SUMS`
မပြောင်း, v3.1.1 listing fix နဲ့ v3.1.2 windows-2022 pin
လည်း မပြောင်းပါ။
