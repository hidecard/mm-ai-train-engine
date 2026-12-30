# Tune search, multivariate forecast, image augmentation (v1.6)

Engine 1.6.0, app 1.13.0.

## Hyperparameter search: `tune`

`mm-ai-train tune` က tabular MLP အတွက် learning rate × hidden width ×
epoch အရေအတွက် အကောင်းဆုံးတွဲဖက်မှုကို ကိုယ်တိုင်ခန့်မှန်းစရာ မလိုဘဲ
ရှာပေးပါတယ်။

```sh
mm-ai-train tune --data examples/sample.csv --label label --out tuned.bin
mm-ai-train tune --data examples/sample.csv --label label \
  --search random --trials 12 --log-uniform-lr --lr-range 0.0001,0.1
mm-ai-train tune --data houses.csv --label price --task regression
```

Trial တစ်ခုစီက data အပိုင်းတစ်ပိုင်းနဲ့ train ပြီး မမြင်ရသေးတဲ့
validation row တွေနဲ့ အမှတ်ပေးပါတယ် (`--val-fraction` default 0.2) —
classification ဆို accuracy၊ regression ဆို RMSE ပါ။ Trial table
အကုန်ပြပေးပြီး အနိုင်ရတဲ့ parameter တွေကို row **အကုန်လုံး**နဲ့ ပြန်
train ပြီး `train` သိမ်းသလိုပဲ သိမ်းပေးပါတယ် (standardization stats
file ထဲမှာ ပါပြီး `--out` extension အလိုက် `.bin`/`.json`/`.gguf`)
ဒါကြောင့် `predict`/`bot`/`export` ဒီအတိုင်း သုံးလို့ရပါတယ်။

Grid search က `--lrs` × `--hidden` × `--epochs` တွဲဖက်မှုအကုန်
run ပါတယ် (default 0.001,0.01,0.05 × 16,32 × 50 = trial 6 ခု)။
Random search က `--trials` အရေအတွက် ကျပန်းရွေးပြီး learning rate ကို
log-uniform ရွေးလို့ရပါတယ် (`--log-uniform-lr`, `--lr-range lo,hi`)။
`--seed` တူရင် ရလဒ် အမြဲတူပါတယ်။

ကန့်သတ်ချက်များ: **hidden layer တစ်လွှာတည်းပဲ** ရှာပါတယ် — width
ပဲရှာပြီး depth မရှာပါဘူး၊ activation (`--activation` က search
တစ်လျှောက် fixed)၊ batch size၊ schedule တွေ မရှာပါဘူး။ CSV ပဲ
ရပါတယ် (JSONL/SQLite ဆို `train` သုံးပါ)။ Search တစ်ခုကို trial
အများဆုံး 200 ပါ။

App: CSV Train mode မှာ tune toggle (grid/random, trials, seed)
ပါလာပြီး Rust `mmte_tune_json` FFI နဲ့ run ပါတယ် — classification
ပဲ၊ CSV 256 KB အထိ၊ trial အများဆုံး 100၊ device work budget
ရှိပါတယ်။ အကောင်းဆုံး parameter နဲ့ trial အကုန် ပြပေးပြီး best
model ကို Bot page / library ပို့လို့၊ GGUF save လို့ရပါတယ်။

## Multivariate forecast

`train-forecast` က column အများကြီး ဖတ်လို့ရလာပါတယ်။ Model က
column **တိုင်း**ရဲ့ နောက်ဆုံး `--window` step ကို ကြည့်ပြီး
**target column တစ်ခုတည်း**ရဲ့ နောက် `--horizon` တန်ဖိုးကို
ခန့်မှန်းပါတယ်။

```sh
mm-ai-train train-forecast --data sales.csv \
  --columns sales,temp,rain --target sales --out sales-multi.gguf
mm-ai-train predict-forecast --model sales-multi.gguf --data sales.csv
```

`--model mlp` ရော `--model gru` ရော ရပါတယ်။ Column တိုင်းကို
ကိုယ်ပိုင် mean/std နဲ့ normalize လုပ်ပါတယ် (train split stats ပဲ၊
validation leak မရှိပါ)၊ naive baseline က target နောက်ဆုံးတန်ဖိုး
ထပ်ခါပြတာပဲ ဖြစ်ပါတယ်။ Column နာမည်တွေ၊ target index၊
column အလိုက် stats တွေကို `mmte-forecast` GGUF ထဲမှာ သိမ်းထားလို့
`predict-forecast --data` က နာမည်နဲ့ ရှာတွေ့ပါတယ် (`--columns` နဲ့
ရှာရမယ့်နာမည်တွေ override လို့ရပါတယ်)။ Multivariate model က
`--input` ကို ငြင်းပါတယ် (flat list တစ်ခုနဲ့ column အများကြီး
ပေးလို့မရပါ)၊ univariate model က `--columns` ကို ငြင်းပါတယ် —
တိတ်တိတ်လေး column တစ်ခုတည်းနဲ့ ဘယ်တော့မှ မခန့်မှန်းပါဘူး။

ကန့်သတ်ချက်များ: ကျန် column တွေက input ပဲ ဖြစ်ပြီး
**ခန့်မှန်းမပေးပါဘူး** — horizon က target column အတွက်ပဲ ဖြစ်ပြီး
input column တွေရဲ့ အနာဂတ်တန်ဖိုး မလိုပါ၊ မခန့်မှန်းပါ။
v2.1 ကစပြီး `--future-exog` (v2.2 ကစပြီး MLP + GRU) နဲ့ train ထားတဲ့ model ကတော့
predict လုပ်ချိန်မှာ သိပြီးသား future input တန်ဖိုးတွေ
**လိုအပ်ပါတယ်**၊ `--interval 80|90|95` နဲ့ split-conformal
prediction အပိုင်းအခြားလည်း ထည့်လို့ရပါတယ် —
[20-forecast-intervals-exog-evaluate.md](20-forecast-intervals-exog-evaluate.md)
ကို ကြည့်ပါ။ Column အများဆုံး 64 ခုပါ။ အရင်
univariate forecast GGUF တွေ ဒီအတိုင်း load/predict ရပါတယ်။

App: Forecast mode မှာ target column နဲ့ extra column တွေ
ထည့်လို့ရပါတယ် (time step တစ်ခု row တစ်ကြောင်း paste လုပ်ပါ၊
ဒါမှမဟုတ် header ပါတဲ့ CSV)၊ Bot page က multivariate model
အတွက် multi-column row တွေ တောင်းပါတယ်။ FFI:
`mmte_train_forecast_json` က `rows`+`columns`+`target` လက်ခံပြီး
echo ပြန်ပေးပါတယ်၊ `mmte_predict_forecast_json` က `rows`
လက်ခံပါတယ်၊ `mmte_model_info_json` က multivariate model အတွက်
`columns`/`target` ပြပေးပါတယ်။ အရင် univariate request/reply
တွေ မပြောင်းပါ။

Browser demo: WASM page မှာ forecast section ပါလာပါတယ်
(`mmte_wasm_forecast`) — numeric column တစ်ခု paste လုပ်ရင်
held-out validation MAE ကို naive baseline နဲ့ နှိုင်းပြပြီး နောက်
တန်ဖိုးတွေ ထုတ်ပေးပါတယ်။ Caps: input 256 KB၊ window ≤ 512၊
horizon ≤ 128၊ epochs ≤ 1000၊ work budget လည်း ရှိပါတယ် —
အကုန် error နဲ့ ထိန်းပြီး တိတ်တိတ်လေး ဖြတ်မချပါဘူး။

## Image augmentation

`train-image --augment` က **training split ကိုပဲ** ပုံတစ်ပုံစီရဲ့
ပြောင်းလဲထားတဲ့ copy တွေနဲ့ ချဲ့ပေးပါတယ် (horizontal flip,
integer shift, brightness/contrast, rotation အနည်းငယ်, random
crop — copy တိုင်း ကျပန်းရွေးပြီး `--seed` တူရင် ရလဒ်တူပါတယ်)။

```sh
mm-ai-train train-image --data data/shapes --augment --out shapes.bin
mm-ai-train train-image --data data/shapes --aug-copies 5 --out shapes.bin
```

`--aug-copies N` (1..=16, default 3) ပေးရင် `--augment` အလိုလို
ပါပါတယ်။ Training set က `train × (1 + N)` ဖြစ်သွားပြီး ချဲ့တဲ့
အရေအတွက် ပြပေးပါတယ်။ Augmentation က validation split
**ပြီးမှ** run လို့ validation accuracy က တကယ့်ပုံ၊ မမြင်ရသေးတဲ့
ပုံတွေနဲ့ပဲ တိုင်းပါတယ် — augmented copy တွေ validation ထဲ
ဘယ်တော့မှ မရောက်ပါ။

ကန့်သတ်ချက်: flip လုပ်တာက **chiral** class တွေအတွက် အဓိပ္ပာယ်
ပြောင်းသွားပါတယ် — ဂဏန်းတွေ၊ အက္ခရာတွေ၊ ဘယ်/ညာ၊ မြားတွေ။
အဲဒါတွေမှာ `--augment` မသုံးပါနဲ့။ Flip လုပ်ထားတဲ့ `2` က `2`
မဟုတ်တော့ဘဲ model က အမှားကို ယုံကြည်မှုအပြည့်နဲ့ သင်ယူသွားပါမယ်။
Augmentation က dataset ထဲမှာ မရှိတဲ့ variation (background အသစ်၊
pose အသစ်၊ အလင်းဦးတည်ချက် အသစ်) ကိုလည်း တီထွင်မပေးနိုင်ပါ —
CNN ကို shift အနည်းငယ်နဲ့ brightness အပြောင်းအလဲကို
ခံနိုင်ရည် ရှိစေရုံပဲ ဖြစ်ပါတယ်။
