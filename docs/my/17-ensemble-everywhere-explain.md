# Ensemble နေရာတိုင်းမှာ၊ text augmentation နှင့် explain (v1.8)

Engine 1.8.0, app 1.15.0။ v1.7 က ensemble bundle
(`train --ensemble`, `mmte-ensemble` GGUF တစ်ဖိုင်) ကို အခု
single MLP သုံးလို့ရတဲ့ နေရာတိုင်းမှာ သုံးလို့ရပါပြီ၊
`train-text` မှာ training document တွေကို augment လုပ်လို့ရပြီး၊
tabular model က feature ဘယ်ဟာကို တကယ် အားကိုးနေလဲ တိုင်းပေးတဲ့
`explain` command အသစ် ပါလာပါတယ်။

## Ensemble ကို bot / serve / telegram / app မှာ

```sh
mm-ai-train train --data examples/sample.csv --label label \
  --ensemble 5 --out ensemble.gguf
mm-ai-train bot --model ensemble.gguf
mm-ai-train serve --model ensemble.gguf --port 8080
mm-ai-train telegram --model ensemble.gguf
```

အားလုံးက `predict` လိုပဲ member တွေကို ပျမ်းမျှပါတယ် —
classification ဆို mean softmax probability, regression ဆို
mean output ပါ။ Terminal bot က feature တစ်ခုချင်း အမည်နဲ့
မေးပါတယ် (တန်ဖိုးအကုန် ကော်မာခြားပြီး တစ်ခါတည်း ရိုက်ထည့်လို့လည်း
ရပါတယ်)၊ `serve` က `POST /api/predict` ကို
`{"features": [...]}` နဲ့ ဖြေပြီး `/api/info` မှာ
`kind: "ensemble"` နဲ့ member အရေအတွက်၊ feature နှင့်
class/output တွေ ပြပါတယ်၊ Telegram bot ကတော့ single MLP
အတိုင်း feature တန်ဖိုး flow ကိုပဲ သုံးပြီး အဖြေမှာ member
အရေအတွက် ဖော်ပြပါတယ်။ `inspect` နှင့် `predict` က bundle ကို
v1.7 ကတည်းက နားလည်ပြီးသားပါ။

Flutter app မှာတော့ Bot page မှာ **Pick GGUF ensemble
model** ရှိပါတယ် — bundle ကို ရွေးပြီး feature တန်ဖိုးတွေကို
feature အစဉ်အတိုင်း ကော်မာခြား ရိုက်ထည့်ကာ **Predict**
နှိပ်ပါ၊ ပျမ်းမျှထားတဲ့ အဖြေကို class တစ်ခုချင်း probability
bar တွေ (classification) သို့မဟုတ် ပျမ်းမျှ output တွေ
(regression) နဲ့ member ဘယ်နှခု ပျမ်းမျှထားလဲ ဖော်ပြပြီး
ပြပါတယ်။ Train page မှာ ensemble train ပြီး **Use in Bot**
နှိပ်ရင် အခု GGUF bundle ကိုယ်တိုင်ကို အဲဒီ mode ဆီ ပို့ပေးပါတယ်။
Member တစ်ခုရဲ့ model JSON ကို ဘယ်တော့မှ အစားထိုး မသုံးပါ —
member တစ်ခုရဲ့ အဖြေက ensemble ရဲ့ အဖြေ မဟုတ်လို့ပါ။
Ensemble prediction က Rust engine မှာပဲ run ပါတယ်
(`mmte_predict_ensemble_json`, base64 twin က
`mmte_predict_ensemble_base64_json`)၊ အဲဒီ engine build မပါရင်
app က မြန်မာ + English နဲ့ ရှင်းပြပြီး MLP bot က ဆက်အလုပ်လုပ်ပါတယ် —
ပျမ်းမျှကို အတုလုပ်တဲ့ Dart fallback မရှိပါ။

## Ensemble export — GGUF quantization နှင့် ONNX

```sh
mm-ai-train export --model ensemble.gguf --out ensemble-q8.gguf \
  --quantize q8_0
mm-ai-train export --model ensemble.gguf --out ensemble-q4.gguf \
  --quantize q4_0
mm-ai-train export --model ensemble.gguf --out first-member.onnx
```

`.gguf` ကို export ရင် **bundle တစ်ခုလုံး**ကို ပြန် quantize
လုပ်ပါတယ် — `--quantize q8_0` / `q4_0` က အရည်အချင်းပြည့်တဲ့
member tensor တိုင်းကို ချုံ့ပေးပါတယ် (tensor က element အနည်းဆုံး
32 ခု၊ 32 ရဲ့ မြှောက်လဒ် ဖြစ်ရပါမယ်၊ tensor အသေးတွေက F32
အတိုင်းပဲ ကျန်ပြီး export log မှာ tensor ဘယ်နှခု quantize
ဖြစ်လဲ ပြောပေးပါတယ် — တစ်ခုမှ မဖြစ်ရင် bundle က F32 အတိုင်းပဲ
ကျန်ပြီး log က အတုမလုပ်ဘဲ သတိပေးပါတယ်)။ Quantization က
lossy ပါ — single model လိုပဲ ကိုယ့် data နဲ့ quantized bundle ရဲ့
prediction ကို စစ်ပြီးမှ ship လုပ်ပါ။ Ensemble ကို `.json` /
`.bin` export လုပ်တာကို ငြင်းပါတယ် — bundle က GGUF သီးသန့်ပါ၊
အဓိပ္ပာယ်တူတဲ့ single-model JSON မရှိလို့ပါ။

> **သတိ — ONNX export က first member only ပါ။** ဒီ engine က
> ပျမ်းမျှထားတဲ့ ensemble ONNX graph မထုတ်ပါ။ Ensemble bundle ကို
> `.onnx` export ရင် **member 0 တစ်ခုတည်း**ကိုပဲ ရေးပြီး ကျန်
> member အကုန် ချန်ထားခဲ့ပါတယ်။ Export log မှာ member ဘယ်နှခု
> ချန်ခဲ့လဲ သတိပေးစာ print ထုတ်ပြီး၊ အဲဒီ သတိပေးစာကိုပဲ ဖိုင်ရဲ့
> `mmte.ensemble_warning` metadata ထဲ ထည့်ထားပါတယ်
> (`mmte.ensemble_members` /
> `mmte.ensemble_exported_member` /
> `mmte.ensemble_omitted_members` နဲ့အတူ) — log နဲ့ ဝေးသွားလည်း
> သတိပေးစာ ကျန်နေအောင်ပါ။ အဲဒီ ONNX ဖိုင်ရဲ့ prediction က
> member တစ်ခုရဲ့ဟာပါ၊ ensemble ပျမ်းမျှ မဟုတ်ပါ — "ensemble
> model" ဆိုပြီး ship မလုပ်ပါနဲ့။ တကယ့် ensemble prediction
> အတွက် GGUF bundle ကို သုံးပါ (CLI `predict` / `bot` /
> `serve` / `telegram` သို့မဟုတ် app)။ Member တစ်ခုတည်းရှိတဲ့
> ensemble ဆိုရင် ဘာမှ မချန်ခဲ့ဘဲ သတိပေးစာမှာ အဲဒီအတိုင်း
> ပြောပေးပါတယ်။

## Text augmentation — `train-text --augment`

```sh
mm-ai-train train-text --data qa.jsonl --out qa.gguf --augment
mm-ai-train train-text --data qa.jsonl --out qa.gguf \
  --aug-copies 2 --aug-dropout 0.05 --aug-swap 0.02
```

Training document တစ်ခုချင်းစီကို မိတ္တူ ထပ်ထည့်ပေးပါတယ်
(default 1, အများဆုံး 16၊ `--aug-copies` က `--augment` ကို
အလိုလို ဖွင့်ပေးပါတယ်) — seed အလိုက် word dropout (default
စကားလုံး 5% ဖျက်ပါတယ်၊ မိတ္တူက နောက်ဆုံး စကားလုံးကိုတော့
ဘယ်တော့မှ မဆုံးရှုံးပါ) နှင့် ကပ်လျက် စကားလုံး swap (default
2%) ပါ။ `--seed` တူရင် augmented document လည်း တူပါတယ်။
စကားလုံးဆိုတာ space ခြားထားတဲ့ token ဖြစ်ပြီး တစ်ခုလုံးကိုပဲ
ဖျက်/ရွှေ့တာမို့ မြန်မာ combining mark တွေနဲ့ emoji တွေ
ရေးထားတဲ့အတိုင်း အတိအကျ ကျန်ပါတယ်။ ပြောင်းပြန်အနေနဲ့ —
စကားလုံးကြား space မပါတဲ့ စာသား (မြန်မာ prose အများစု) က
word granularity မဟုတ်ဘဲ phrase granularity နဲ့ augment
ဖြစ်ပါတယ်။

Default ဖွင့်ထားတဲ့ ကာကွယ်မှု ၂ ခုက အဓိကပါ —

- **Q&A ဆို question only။** မေးခွန်းကိုပဲ augment လုပ်ပြီး
  အဖြေကို အတိအကျ ကူးထားပါတယ်။ Prompt က training loss ကနေ
  mask လုပ်ထားတာမို့ အသံဆူထားတဲ့ မေးခွန်းက user တွေ
  မေးတတ်တဲ့ ပုံစံအမျိုးမျိုးကို ခံနိုင်ရည် သင်ပေးပြီး supervised
  target — အချက်အလက်တွေ — က အတိအကျ ကျန်ပါတယ်။ အဖြေကို
  augment လုပ်ရင် model ထုတ်ဖို့ train လုပ်ထားတဲ့ စာသားကိုယ်တိုင်
  ပျက်သွားမှာမို့ (negation ပြုတ်ကျ၊ အမည် လဲသွား) CLI က
  အဲဒါကို မပေးထားပါ။
- **Numeric token တွေ ကာကွယ်ထားပါတယ်။** ဂဏန်းပါတဲ့ token
  (ASCII သို့မဟုတ် မြန်မာ ၀–၉) ကို ဘယ်တော့မှ မဖျက်၊ မပွား၊
  မရွှေ့ပါ — ရက်စွဲ၊ ပမာဏ၊ အရေအတွက်တွေ augmentation မှာ
  မပြောင်းဘဲ ကျန်ပါတယ်။

ကန့်သတ်ချက် — document တစ်ခုကို မိတ္တူ အများဆုံး 16 ခု၊
per-document character cap (Rust API default 100,000 chars)
ကျော်တဲ့ document တွေက run ကို fail မလုပ်ဘဲ augment မလုပ်ဘဲ
ဖြတ်သွားပါတယ်။ `--augment` ကို `--resume` နဲ့ တွဲမရပါ
(exact resume က data အတူတူ လိုလို့ပါ)၊ augmentation က
training data ကိုပဲ သက်ရောက်ပြီး validation ကို ဘယ်တော့မှ
မထိပါ။

ကန့်သတ်ချက် အမှန်အတိုင်း — ဒါတွေက surface perturbation ပါ၊
paraphrase မဟုတ်ပါ။ Data နည်းနည်းနဲ့ အတိအကျ ပုံစံကို
အလွတ်ကျက်တာကို regularise လုပ်ပေးပါတယ်၊ အချက်အလက် အသစ်၊
ဝါကျ ပုံစံ အသစ် မဖန်တီးပေးနိုင်ပါ၊ rate မြင့်ရင် စကားလုံး
အစဉ်နဲ့ function word တွေ အရေးမကြီးဘူးလို့ပဲ သင်ပေးသလို
ဖြစ်ပါတယ်။ တိုင်းတာထားတဲ့ အကြောင်းရင်း မရှိရင် default
အတိုင်းပဲ ထားပါ။

Rust API: `text_augment::{TextAugmentConfig, QaAugmentTarget,
augment_text, augment_qa, augment_documents}`။

## Explain — permutation feature importance

```sh
mm-ai-train explain --model model.gguf --data heldout.csv
mm-ai-train explain --model ensemble.gguf --data heldout.csv --json
mm-ai-train explain --model model.json --data data.csv \
  --label label --repeats 30 --seed 42
```

`explain` က CSV ကို အတိုင်းအတာ score လုပ်ပါတယ် (baseline)၊
ပြီးရင် feature column တစ်ခုချင်းကို row တွေကြား shuffle
လုပ်ပြီး — label နဲ့ ဆက်နွယ်မှုကို ဖြတ်ပြီး distribution ကို
ထားခဲ့ပြီး — ပြန် score လုပ်ပါတယ်။ ကျသွားတဲ့ ပမာဏက အဲဒီ
feature ရဲ့ importance ပါ — classification ဆို accuracy
ဆုံးရှုံးမှု၊ regression ဆို RMSE တိုးမှုမို့ positive ဆိုရင်
"ဒီ feature မရှိရင် model ပိုဆိုးသွားတယ်" လို့ အမြဲ
အဓိပ္ပာယ်ရပါတယ်။ Feature တစ်ခုချင်းကို `--repeats` ကြိမ်
(1–100, default 10, seed နဲ့) shuffle လုပ်ပြီး report မှာ
mean drop ± std နှင့် **share** ပြပါတယ် — positive importance
စုစုပေါင်းရဲ့ အချိုးပါ (feature တစ်ခုခု အရေးပါရင် share
ပေါင်းလဒ် 1, တစ်ခုမှ မပါရင် အကုန် 0)။ Feature တွေကို
အရေးအပါဆုံးကနေ စပြီး စီထားပါတယ်။ `--label` က default
model ရဲ့ label column ကိုပဲ သုံးပါတယ်။ Single tabular MLP ရော
ensemble bundle ရော explain ရပြီး `--json` က machine-readable
ပုံစံ ထုတ်ပေးပါတယ်။

App မှာတော့ CSV model (သို့မဟုတ် tune winner) train ပြီးရင်
**Explain features** ခလုတ်က အခု CSV စာသားပေါ်မှာ တူညီတဲ့
တိုင်းတာမှုကို Rust engine ကနေ run ပြီး (`mmte_explain_json`,
background isolate) ranked share bar တွေကို importance ± std
နဲ့ ပြပါတယ်။ အဲဒီ engine build မပါရင် app က မြန်မာ + English
နဲ့ ရှင်းပြပြီး Dart မှာ importance ဂဏန်း အတု မဖန်တီးပါ။
App explain က single trained model အတွက်ပါ၊ ensemble bundle
ကို explain ချင်ရင် အပေါ်က CLI `explain` ကို သုံးပါ။

သတိပြုရန် — ranking ကို ကြည့်ပြီး ဆုံးဖြတ်ခင် ဒါတွေ ဖတ်ပါ —

- Importance က **ဒီ model က ဒီ dataset ပေါ်မှာ အားကိုးနေမှု**ကို
  တိုင်းတာပါ၊ causality မဟုတ်ပါ။ Feature တစ်ခုက label ကို
  leak လုပ်နေလို့ ပထမ ဖြစ်နေတာမျိုး ရှိနိုင်ပါတယ်၊
  အကြောင်းရင်း ဖြစ်လို့ မဟုတ်ပါ။
- **Correlated feature တွေ အချင်းချင်း ဖုံးကွယ်ပါတယ်** —
  တစ်ခုကို shuffle လုပ်ရင် အမွှာက အတိုင်းကျန်နေလို့ နှစ်ခုလုံး
  အရေးမပါသလို ထင်ရပေမယ့် အတူတကွ prediction ကို
  သယ်ထားတာမျိုး ရှိပါတယ်။ Feature တစ်ခုကို အသုံးမဝင်ဘူး
  မဆုံးဖြတ်ခင် correlated column တွေကို ဖြုတ်/စုပြီး ပြန် run ပါ။
- Model train မလုပ်ခဲ့တဲ့ **held-out row** တွေကို ပိုသုံးပါ။
  Training data ပေါ်မှာ overfit model က အလွတ်ကျက်ထားတဲ့
  noise ကို အားကိုးနေသလို ထင်ရနိုင်ပါတယ်။ App ခလုတ်က
  ထည့်ထားတဲ့ training CSV ပေါ်မှာပဲ explain လုပ်တာမို့
  ranking ကို ပထမ အကြည့်အဖြစ်ပဲ သဘောထားပါ၊ သက်သေ မဟုတ်ပါ။
- Constant column က အမြဲ အတိအကျ 0 ရပြီး၊ importance
  negative အနည်းငယ်က shuffle noise ပါ၊ "အန္တရာယ်ရှိတဲ့
  feature" မဟုတ်ပါ။ ± std ကို ကြည့်ပါ — နောက် feature ရဲ့
  importance နဲ့ ထပ်နေရင် အစဉ် မသေချာသေးပါ၊ `--repeats`
  တိုးပါ။
- Work ကို ကန့်သတ်ထားပါတယ် (rows × (1 + features × repeats),
  ensemble ဆို member အရေအတွက်နဲ့ မြှောက်)၊ ကျော်ရင်
  အကန့်အသတ်မရှိ run မလုပ်ဘဲ repeats သို့မဟုတ် row လျှော့ဖို့
  error မှာ ပြောပေးပါတယ်။

Rust API: `explain::{ExplainConfig, permutation_importance_model_file,
permutation_importance_ensemble, permutation_importance_mlp}`။
