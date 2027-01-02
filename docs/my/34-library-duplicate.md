# Library duplicate နှင့် version sweep (v3.3)

Engine 3.3.0, app 1.30.0. Model format နဲ့ CLI behaviour
မပြောင်းပါ။

## App: သိမ်းထားသော model ပွားပါ (1.30.0)

Model library card menu မှာ **Duplicate** ပါလာပြီ (Use in Bot /
Rename / Delete ဘေး)။ Model file ကို — MLP GGUF ဆိုရင် companion
JSON ပါ — id အသစ်နဲ့ ကူးပြီး "<name> copy", နောက် "<name> copy 2"
လို့ နာမည်ပေးတယ်။ Copy က သီးခြားပဲ: တစ်ခုကို နာမည်ပြောင်း/ဖျက်ရင်
နောက်တစ်ခု မထိဘူး၊ နှစ်ခုလုံး Bot မှာ သုံးလို့ရတယ်။

Test: `app/test/v33_library_duplicate_test.dart`။

## Owner လုပ်ရမယ့်ဟာများ

ဖုန်းစမ်း, Android signing keystore, Telegram live, crates.io
publish, iOS device/signing, macOS signing/notarization,
Podfile.lock commit။
