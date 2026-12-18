# Android release signing

[Docs index](../README.md) · [English](../en/10-signing.md)

Android app တိုင်းကို install လုပ်လို့ရဖို့ cryptographic key တစ်ခုနဲ့
sign ထိုးရပါတယ်။ Debug build တွေက Android tooling က အလိုအလျောက်
ဖန်တီးပေးတဲ့ shared debug key ကို သုံးပါတယ်။ GitHub Releases၊ ကိုယ့်
website၊ ဒါမှမဟုတ် Google Play မှာ ထုတ်ဝေမယ့် **release** build ကိုတော့
ကိုယ်ပိုင် private key နဲ့ sign ထိုးရပြီး အဲဒီ key ကို **keystore** file
(`.jks` / `.keystore`) ထဲမှာ သိမ်းထားပါတယ်။

Signing က update တစ်ခုဟာ မူရင်း author ဆီက တကယ်လာတာ ဖြစ်ကြောင်း
သက်သေပြပါတယ် — Android က app တစ်ခုအပေါ် update တင်ပေးတာဟာ နှစ်ခုစလုံး
key အတူတူနဲ့ sign ထိုးထားမှသာ ဖြစ်ပါတယ်။ တခြားသူက ပြင်ထားတဲ့ copy ကို
ကိုယ့် app ရဲ့ update အနေနဲ့ ထုတ်ဝေတာကိုလည်း တားပေးပါတယ်။

> **အရေးကြီးဆုံး စည်းကမ်းတစ်ခု:** keystore file နဲ့ သူ့ password တွေဟာ
> လျှို့ဝှက်ချက်တွေပါ။ Git ထဲ ဘယ်တော့မှ မထည့်ပါနဲ့၊ ဘယ်သူ့ကိုမှ
> မမျှဝေပါနဲ့၊ chat၊ issue၊ CI log တွေထဲ ဘယ်တော့မှ paste မလုပ်ပါနဲ့။
> Keystore ကို ကိုယ့်စက်ပေါ်မှာ ကိုယ်တိုင် ဖန်တီးပြီး backup လုပ်ထားပါ
> (အောက်က "Keystore ကို backup လုပ်ပါ" အပိုင်းကို ကြည့်ပါ)။

## ဒီ project မှာ ဘယ်လို စီစဉ်ထားလဲ

Release signing config က `app/android/app/build.gradle.kts` ထဲမှာ ရှိပြီး
`app/android/key.properties` ကို ဖတ်ပါတယ်။

- **`app/android/key.properties` ရှိရင်** → release build ကို အဲဒီ file
  ထဲမှာ ညွှန်ထားတဲ့ keystore နဲ့ sign ထိုးပါတယ်။
- **`app/android/key.properties` မရှိရင်** (clone အသစ်၊ secret မပါတဲ့ CI)
  → release build က **debug** signing config ကို ပြန်သုံးပါတယ်၊ ဒီ setup
  မရှိခင်ကလိုပါပဲ။ Local build တွေ၊ `flutter run --release` နဲ့ CI က
  မပြောင်းဘဲ ဆက်အလုပ်လုပ်ပါတယ် — ဒါပေမယ့် debug-signed APK က စမ်းသပ်ဖို့သာ
  ဖြစ်ပြီး release အနေနဲ့ ဘယ်တော့မှ မထုတ်ဝေပါနဲ့။
- **`key.properties` ရှိပေမယ့် မပြည့်စုံရင်**၊ ဒါမှမဟုတ် သူ့ `storeFile`
  က မရှိရင် → debug signing ကို တိတ်တိတ်လေး ပြန်မသုံးဘဲ **error ရှင်းရှင်းနဲ့
  build ပျက်ပါတယ်**။ ဒါကြောင့် debug-signed build ကို မတော်တဆ ထုတ်ဝေမိတာ
  မဖြစ်နိုင်ပါဘူး။

`key.properties`, `*.jks`, `*.keystore` တွေကို gitignore လုပ်ထားပါတယ်
(root `.gitignore` နဲ့ `app/android/.gitignore`)။ Commit လုပ်ထားတဲ့
template `app/android/key.properties.example` ထဲမှာ placeholder တွေသာ
ပါပါတယ်။

## 1. Keystore ဖန်တီးပါ (တစ်ခါတည်း)

ဒါကို ကိုယ့်စက်ပေါ်မှာ ကိုယ်တိုင် run ပါ။ `keytool` က JDK နဲ့အတူ
ပါလာပါတယ် (Android Studio နဲ့ ပါလာတဲ့ JDK လည်း ရပါတယ်)။ ခိုင်မာတဲ့
password တွေ ရွေးပြီး password manager ထဲမှာ သိမ်းထားပါ — ဒီနေရာမှာရော
`key.properties` ထဲမှာပါ ရိုက်ထည့်ရမှာဖြစ်ပြီး တခြားဘယ်သူမှ
မမြင်သင့်ပါဘူး။

```sh
keytool -genkeypair -v \
  -keystore upload-keystore.jks \
  -keyalg RSA -keysize 2048 -validity 10000 \
  -alias upload
```

- `-validity 10000` က ရက်ပေါင်း ၁၀၀၀၀ (၂၇ နှစ်ခန့်) ပါ။ Key က app
  ထက် အသက်ရှည်ရပါမယ်။ Google Play က app အသစ်တွေအတွက် အနည်းဆုံး
  2033 အထိ သက်တမ်းရှိဖို့ လိုအပ်ပါတယ်။
- `-alias upload` က keystore ထဲက key ကို နာမည်ပေးတာပါ။ တခြား alias
  လည်း ရွေးလို့ရပါတယ်။ ဘာရွေးရွေး `key.properties` ထဲမှာ `keyAlias`
  အနေနဲ့ ထည့်ရပါမယ်။
- `keytool` က keystore password၊ နာမည်/အဖွဲ့အစည်း အချက်အလက်တွေ
  (ဒါတွေက signing certificate ထဲမှာ ပေါ်ပါတယ်) နဲ့ key password ကို
  မေးပါလိမ့်မယ်။ Key password မေးတဲ့အခါ Enter နှိပ်ရင် keystore
  password ကိုပဲ ပြန်သုံးပြီး အဲဒါက အဆင်ပြေပြီး ပိုလွယ်ပါတယ်။
- ရလာတဲ့ `upload-keystore.jks` ကို ဖြစ်နိုင်ရင် **repository အပြင်ဘက်မှာ**
  (ဥပမာ `~/keystores/`) ထားပါ၊ ဒါမှမဟုတ် gitignore လုပ်ထားတဲ့
  `app/android/` ထဲမှာ ထားပါ။ Repo အပြင်မှာ ထားတာက ပိုစိတ်ချရပါတယ် —
  မတော်တဆ commit လုပ်မိလို့ မရပါဘူး။

ဒါကို **တစ်ခါတည်း** လုပ်ပါ။ နောင်ထွက်မယ့် release တိုင်းကို ဒီ
keystore၊ ဒီ alias နဲ့ပဲ sign ထိုးရပါမယ်။

## 2. `app/android/key.properties` ဖန်တီးပါ

Template ကို copy လုပ်ပြီး ကိုယ့်တန်ဖိုးတွေ ဖြည့်ပါ။

```sh
cp app/android/key.properties.example app/android/key.properties
```

```properties
storeFile=/absolute/path/to/upload-keystore.jks
storePassword=YOUR_KEYSTORE_PASSWORD
keyAlias=upload
keyPassword=YOUR_KEY_PASSWORD
```

- `storeFile` က absolute path ဖြစ်နိုင်သလို **`app/android/` နဲ့
  နှိုင်းယှဉ်တဲ့ path** (`key.properties` ရှိတဲ့ folder) လည်း ဖြစ်နိုင်ပါတယ်။
  ဥပမာ `storeFile=upload-keystore.jks` ဆိုတာ
  `app/android/upload-keystore.jks` ကို ဆိုလိုပြီး
  `storeFile=../../keystores/upload-keystore.jks` ဆိုတာ အဲဒီနေရာကနေ
  အပေါ်ကို တက်သွားတာပါ။ Windows မှာဆို forward slash သုံးပါ —
  `storeFile=C:/Users/you/keystores/upload-keystore.jks`။
- `storePassword` က keystore password၊ `keyPassword` က key password
  (အပေါ်မှာ Enter နှိပ်ခဲ့ရင် တန်ဖိုးအတူတူပါ)၊ `keyAlias` က အဆင့် ၁ က
  alias ပါ။
- တန်ဖိုးတွေမှာ quote မထည့်ပါနဲ့၊ `=` ပတ်လည်မှာ space မထားပါနဲ့။

ဒီ file ကို gitignore လုပ်ထားပါတယ်။ ဘာမှ commit မလုပ်ခင် ပြန်စစ်ပါ။

```sh
git status --short          # key.properties / *.jks မပေါ်ရပါဘူး
git check-ignore app/android/key.properties
```

## 3. Signed release build လုပ်ပါ

Repository root ကနေ —

```sh
cd app
flutter build apk --release        # APK — GitHub Releases / တိုက်ရိုက် install အတွက်
flutter build appbundle --release  # AAB — Google Play အတွက်
```

ထွက်လာမယ့် file တွေ —

- APK: `app/build/app/outputs/flutter-apk/app-release.apk`
- AAB: `app/build/app/outputs/bundle/release/app-release.aab`

`key.properties` မရှိရင် ဒီ command တွေ အောင်မြင်နေဦးမှာဖြစ်ပေမယ့်
ရလဒ်က **debug-signed** ဖြစ်နေပါလိမ့်မယ်။ မထုတ်ဝေခင် အမြဲ စစ်ဆေးပါ
(နောက်အပိုင်း)။

ရှိပြီးသား user တွေအတွက် တစ်ခါတည်း သတိပြုရန် — ပထမဆုံး
release-signed APK က debug-signed install တစ်ခုအပေါ်ကို တင်လို့
**မရပါဘူး** (signature မတူလို့ပါ)။ ဒါကြောင့် အရင် debug-signed build ကို
install လုပ်ထားသူတိုင်း အရင် uninstall လုပ်ပြီးမှ signed build ကို
install လုပ်ရပါမယ်။ အဲဒီနောက်ပိုင်းမှာတော့ release key နဲ့ sign ထိုးထားတဲ့
update တွေက တစ်ခုအပေါ်တစ်ခု ပုံမှန်တင်လို့ရပါတယ်။ Signed build ကို
ပထမဆုံး ထုတ်တဲ့အခါ release note ထဲမှာ user တွေကို ဒါကို သတိပေးပါ။

## 4. Signature ကို စစ်ဆေးပါ

`apksigner` က Android SDK build-tools ထဲမှာ ရှိပါတယ်
(`$ANDROID_HOME/build-tools/<version>/apksigner`; Windows မှာဆို
`apksigner.bat`)။

```sh
apksigner verify --verbose --print-certs \
  app/build/app/outputs/flutter-apk/app-release.apk
```

Output ကို စစ်ပါ —

- `Verified using v2 scheme ...: true` (tooling အသစ်တွေမှာ v3 လည်း)။
- Signer certificate မှာ အဆင့် ၁ က **ကိုယ့်** နာမည်/အဖွဲ့အစည်း ပေါ်ရပါမယ် —
  `CN=Android Debug` မဟုတ်ပါဘူး။ Android Debug လို့ ပေါ်နေရင်
  `key.properties` ကို မဖတ်မိဘဲ debug signing ကို ပြန်သုံးထားတာဖြစ်လို့
  မထုတ်ဝေပါနဲ့။
- Signer ရဲ့ SHA-256 certificate fingerprint ကို မှတ်ထားပါ။ နောင်ထုတ်မယ့်
  release တိုင်းမှာ အတူတူပဲ ဖြစ်ရပါမယ်။

AAB အတွက်ဆို `jarsigner` (JDK က) ကို သုံးပါ။

```sh
jarsigner -verify -verbose -certs \
  app/build/app/outputs/bundle/release/app-release.aab
```

Keystore ကိုယ်တိုင်ကိုလည်း အချိန်မရွေး စစ်ကြည့်လို့ရပါတယ်။

```sh
keytool -list -v -keystore /path/to/upload-keystore.jks -alias upload
```

သူ့ SHA-256 fingerprint က `apksigner` ပြတဲ့ fingerprint နဲ့ တူရပါမယ်။

## Keystore ကို backup လုပ်ပါ

**Keystore (ဒါမှမဟုတ် သူ့ password တွေ) ပျောက်သွားရင် အဲဒီ key နဲ့
sign ထိုးထားတဲ့ build ကို install လုပ်ထားသူတွေအတွက် app ကို
နောက်ထပ် update လုပ်လို့ ဘယ်တော့မှ မရတော့ပါဘူး။** Android က key
မတူဘဲ sign ထိုးထားတဲ့ update ကို ငြင်းပယ်ပြီး ပြန်ရယူစရာ၊ reset
လုပ်စရာ မရှိသလို ကိုယ့် key ကို ပြန်ထုတ်ပေးနိုင်သူလည်း မရှိပါဘူး။
ရှေ့ဆက်ဖို့ တစ်ခုတည်းသော နည်းလမ်းက app အသစ် (package name အသစ်)
ဖြစ်ပြီး ရှိပြီးသား user တွေက uninstall လုပ်ပြီး ပြန် install ရမှာဖြစ်လို့
app data ပျောက်ပါလိမ့်မယ်။

ဒါကြောင့် ဖန်တီးပြီးတာနဲ့ ချက်ချင်း —

- မတူညီတဲ့ နေရာနှစ်ခုမှာ အနည်းဆုံး copy နှစ်ခု ထားပါ (ဥပမာ ကိုယ့်
  computer နဲ့ encrypted USB drive၊ ဒါမှမဟုတ် password manager ရဲ့
  file storage)။ Public cloud link မှာ ဘယ်တော့မှ မထားပါနဲ့၊ git repo
  ထဲမှာလည်း မထားပါနဲ့။
- Password တွေကို password manager ထဲမှာ သိမ်းပါ။ ဖြစ်နိုင်ရင် keystore
  backup နဲ့ သီးခြားထားပါ။
- Backup ကို တစ်ခါ စမ်းပါ — temp folder တစ်ခုထဲ ပြန် copy လုပ်ပြီး
  သိမ်းထားတဲ့ password တွေနဲ့ `keytool -list` run ကြည့်ပါ။

## Google Play မှတ်ချက်

- Play က app အသစ်တွေအတွက် APK မဟုတ်ဘဲ **AAB** upload
  (`flutter build appbundle --release`) ကိုသာ လက်ခံပါတယ်။
- Play Console မှာ app ဖန်တီးတဲ့အခါ **Play App Signing** မှာ စာရင်းသွင်းပါ။
  အဲဒီအခါ ကိုယ့် keystore က **upload key** ဖြစ်သွားပါတယ် — AAB ကို
  သူနဲ့ sign ထိုးပြီး Google က သူထိန်းထားတဲ့ app signing key နဲ့ ပြန်
  sign ထိုးပေးပါတယ်။ Upload key ပျောက်သွားရင် Google support က reset
  လုပ်ပေးနိုင်ပါတယ် — အဲဒီ လုံခြုံရေးကွန်ရက်က Play အတွင်းမှာသာ ရှိပြီး
  ကိုယ်တိုင် ဖြန့်ဝေတဲ့ APK တွေ (GitHub Releases၊ တိုက်ရိုက် download)
  အတွက် မရှိပါဘူး။ အဲဒီမှာဆို key ပျောက်တာက update ပျောက်တာပါပဲ။
- ပထမဆုံး upload လုပ်တဲ့ AAB က app အတွက် upload key ကို သတ်မှတ်လိုက်တာမို့
  အသစ်မဖန်တီးဘဲ အဆင့် ၁ က keystore အတူတူကို သုံးပါ။

## CI မှတ်ချက် (GitHub Actions)

CI က လောလောဆယ် `key.properties` မပါဘဲ build လုပ်နေလို့ CI release
build တွေက debug-signed ဖြစ်ပါတယ် — signing secret တွေ မချိတ်ရသေးခင်
ဒါက ရည်ရွယ်ထားတာပါ။ **ဒီ setup က CI signing ကို မချိတ်ထားပါဘူး။**
ချိတ်ဖို့ ဆုံးဖြတ်တဲ့အခါ —

- Secret တွေကို repo ထဲမှာ မဟုတ်ဘဲ GitHub **Actions secrets** (repository
  Settings → Secrets and variables → Actions) ထဲမှာ သိမ်းပါ။ ဥပမာ
  `ANDROID_KEYSTORE_BASE64` (keystore file ကို base64 encode လုပ်ထားတာ)၊
  `ANDROID_KEYSTORE_PASSWORD`၊ `ANDROID_KEY_ALIAS`၊ `ANDROID_KEY_PASSWORD`။
- Workflow ထဲမှာ keystore ကို workspace checkout အပြင်က temporary
  file တစ်ခုထဲ decode လုပ်ပါ၊ secret တွေကနေ
  `app/android/key.properties` ရေးပါ၊ build လုပ်ပါ၊ ပြီးရင် ပျက်သွားရင်တောင်
  run မယ့် cleanup step မှာ နှစ်ခုစလုံး ဖျက်ပါ။ Secret တန်ဖိုးတွေကို
  ဘယ်တော့မှ `echo` မလုပ်ပါနဲ့။ GitHub က သိပြီးသား secret တွေကို log
  ထဲမှာ ဖုံးပေးပေမယ့် အဲဒါကို အားမကိုးပါနဲ့။
- Workflow ကို run/ပြင် နိုင်သူတွေကို ကန့်သတ်ထားပါ။ Workflow file ကို
  ပြောင်းနိုင်သူတိုင်းက သူသုံးတဲ့ secret တွေကို ခိုးထုတ်နိုင်တယ်ဆိုတာ
  သတိရပါ — workflow အပြောင်းအလဲတွေကို keystore ကိုယ်တိုင်လိုပဲ
  သတိထားကိုင်တွယ်ပါ။
- CI က ထုတ်တဲ့ APK ကို release မှာ မတွဲခင် local build လိုပဲ
  `apksigner` နဲ့ စစ်ပါ (အပိုင်း ၄)။

## စစ်ဆေးရန်စာရင်း

1. `keytool` keystore ကို ကိုယ်တိုင် ဖန်တီးပြီး password တွေကို password
   manager ထဲ သိမ်းထားပြီး။
2. Keystore ကို နေရာနှစ်ခုမှာ backup လုပ်ပြီး `keytool -list` နဲ့ backup
   ကို စမ်းပြီး။
3. `app/android/key.properties` ကို template ကနေ ဖန်တီးပြီး၊ `git status`
   မှာ သူရော `*.jks` / `*.keystore` တစ်ခုမှ မပေါ်။
4. `flutter build apk --release` (နှင့်/သို့မဟုတ် `appbundle`) အောင်မြင်။
5. `apksigner verify --print-certs` မှာ `CN=Android Debug` မဟုတ်ဘဲ ကိုယ့်
   certificate ပေါ်ပြီး SHA-256 fingerprint က မှတ်ထားတာနဲ့ တူ။
6. ပထမဆုံး signed release — release note မှာ debug-signed user တွေကို
   install မလုပ်ခင် uninstall လုပ်ဖို့ သတိပေး။
