# Audio augmentation, cross-validation, ensemble (v1.7)

Engine 1.7.0, app 1.14.0။ Data နည်းနည်းနဲ့ model ကို ပိုမှန်ကန်၊
ပိုခိုင်မာအောင် လုပ်နည်း ၃ ခု — audio train clip တွေ augment လုပ်ခြင်း၊
k-fold cross-validation နဲ့ score တည်ငြိမ်မှု တိုင်းခြင်း၊ model
အများကြီးကို ensemble တစ်ခုအဖြစ် ပျမ်းမျှခြင်း။

## Audio augmentation — `train-audio --augment`

```sh
mm-ai-train train-audio --data sounds --out sounds.gguf --augment --aug-copies 2
```

**Training** clip တစ်ခုချင်းစီကို `--aug-copies` မိတ္တူ (default 2,
အများဆုံး 10) ထပ်ထည့်ပြီး အောက်ပါတို့ကို seed အလိုက် ကျပန်း
ပေါင်းစပ် ပြောင်းလဲပေးပါတယ် —

- SNR သတ်မှတ်ထားတဲ့ white Gaussian noise (default 20 dB)
- gain ပြောင်းခြင်း (−6…+6 dB)
- time stretch 0.9–1.1× (ကိုယ်တိုင်ရေး WSOLA-lite; pitch မပြောင်း)
- pitch shift −2…+2 semitone (duration မပြောင်း)
- time shift ±100 ms အထိ (silence ဖြည့်၊ အမြီးဖြတ်)

Validation clip တွေကို **လုံးဝ augment မလုပ်**ပါ၊ augmented မိတ္တူလည်း
validation ထဲ မဝင်လို့ validation accuracy သန့်ရှင်းပါတယ်။
`--seed` တူရင် augmented clip လည်း တူပါတယ်။

ကန့်သတ်ချက် အမှန်အတိုင်း — noise က white/stationary ပဲ (အခန်းအသံ၊
နောက်ခံစကားသံ မပါ)၊ WSOLA-lite က transient တွေ ဝါးနိုင်ပြီး
အသံနိမ့်တဲ့ tone မှာ warble ဖြစ်နိုင်ပါတယ်၊ pitch shift က formant
ရွှေ့ပြီး အပေါ်ရွှေ့ရင် alias ဖြစ်နိုင်ပါတယ်။ Test audio က volume/
speed/pitch/hiss နည်းနည်း ကွာတဲ့အခါ အထောက်အကူပြုပါတယ် —
speaker အသစ်၊ စကားလုံးအသစ် တီထွင်ပေးနိုင်တာ မဟုတ်ပါ။ MP3/OGG
input မရသေးပါ (WAV/FLAC အရင် ပြောင်းပါ) — MP3/Opus decoder က
codec အကြီးကြီးမို့ အတုမလုပ်ထားပါ။

## Cross-validation — `cv`

```sh
mm-ai-train cv --data examples/sample.csv --label label --folds 5
mm-ai-train cv --data prices.csv --label price --task regression --folds 5
```

Data ကို k ပိုင်း (2–20, default 5) ခွဲပြီး fold တစ်ခုချင်းစီအတွက်
ကျန် fold တွေနဲ့ MLP အသစ် train ကာ held-out fold မှာ စမ်းပါတယ်။
Row တိုင်း တစ်ကြိမ်စီ validation ဖြစ်ပါတယ်။ Classification မှာ
**stratified** (class တိုင်း အညီအမျှ ခွဲဝေ) ဖြစ်ပါတယ်။ Fold အလိုက်
accuracy (regression ဆို RMSE/MAE) နဲ့ mean ± std ထုတ်ပေးပါတယ်။

မှတ်ချက် —

- `cv` က score တည်ငြိမ်မှု တိုင်းတာပါ၊ model မသိမ်းပါ။ Setting
  နှိုင်းယှဉ်ဖို့ သုံးပြီး အနိုင်ရတာကို `train` နဲ့ အကုန် train ပါ။
- Standardization က row အကုန်သုံးလို့ score နည်းနည်း ပိုကောင်းနေနိုင်
  ပါတယ် — နှိုင်းယှဉ်ဖို့ မှန်ပေမယ့် အာမခံချက် မဟုတ်ပါ။
- Class တစ်ခုမှာ fold အရေအတွက်ထက် row နည်းရင် error မှာ
  သုံးလို့ရတဲ့ အများဆုံး fold ပြောပေးပါတယ်။

App Train page (CSV mode) မှာလည်း **Cross-validation (CV)** toggle
(folds 3/5/10) ရှိပါတယ် (FFI `mmte_cv_json`)။ Rust engine မရှိရင်
မြန်မာ+English နဲ့ အမှန်ပြောပြီး Dart မှာ metric အတု မလုပ်ပါ။

## Ensemble — `train --ensemble N`

```sh
mm-ai-train train --data examples/sample.csv --label label \
  --ensemble 5 --out ensemble.gguf
mm-ai-train predict --model ensemble.gguf --input "1.2,3.4"
mm-ai-train inspect --model ensemble.gguf
```

Member MLP N ခု (1–16, hidden layer တစ်ထပ်) ကို seed မတူဘဲ၊
default အနေနဲ့ **bootstrap** resampling (bagging; class မပျောက်အောင်
stratified) နဲ့ train ပါတယ်။ `--no-bootstrap` ဆို seed/init
ကွဲပြားမှုပဲ ရှိပါတယ်။ Member အကုန်လုံး **GGUF bundle တစ်ဖိုင်**ထဲမှာ
ပါလို့ (`mmte-ensemble`) `--out` က `.gguf` ဖြစ်ရပါမယ်။

Predict လုပ်ရင် member တွေ ပျမ်းမျှပါတယ် — classification ဆို mean
softmax probability၊ regression ဆို mean output။ `predict`
(text/json/csv) နဲ့ `inspect` က bundle ကို တိုက်ရိုက် နားလည်ပါတယ်။

ကန့်သတ်ချက် —

- Tabular MLP ပဲ ရပါတယ် (text/image/audio/forecast ensemble မရသေး)။
- `--resume`, `--patience`, `--val-split`, `--schedule`, `--clip`,
  `--warmup` နဲ့ တွဲသုံးလို့ မရပါ (error ရှင်းရှင်း ပြပါတယ်)။
- ပြတဲ့ train accuracy/RMSE က training row ပေါ်မှာပါ — held-out
  အမှန်သိချင်ရင် `cv` သုံးပါ။
- Export/ONNX/bot/serve က ensemble bundle မဖတ်ရသေးပါ။

App Train page (CSV mode) မှာ **Ensemble** toggle (members 3/5/7)
ရှိပါတယ် (FFI `mmte_train_ensemble_json`)။ `val_metric` က 20%
holdout ensemble score ပါ (row ≥10 ဆိုရင်)၊ သိမ်းတဲ့ ensemble က
row အကုန်နဲ့ ပြန် train ထားတာပါ။ `model_json` ကို တမင် **မပို့**ပါ —
member တစ်ခုရဲ့ JSON ပို့ရင် Bot အဖြေက bundle နဲ့ တိတ်တိတ်
ကွာသွားမှာမို့ပါ။ ဒါကြောင့် app Bot မှာ အမှန်ပြောပြီး GGUF save/
library ရပါတယ်၊ CLI `predict` က bundle ကိုယ်တိုင် run ပါတယ်။
