# Evaluate, prune နှင့် ensemble library routing (v1.9)

Engine 1.9.0, app 1.16.0။ CLI command အသစ် နှစ်ခုက train
ပြီးနောက် လုပ်ငန်းစဉ်ကို ပိတ်ပေးပါတယ် — `evaluate` က tabular
model ကို CSV ပေါ်မှာ သေချာ အမှတ်ပေးပါတယ် (accuracy တစ်ခုတည်း
မဟုတ်ပါ)၊ အဲဒီ CSV ကို reference CSV နဲ့ နှိုင်းပြီး data drift
လည်း စစ်လို့ရပါတယ်၊ `prune` ကတော့ MLP သို့မဟုတ် ensemble ရဲ့
အသေးဆုံး weight တွေကို သုည ထားပေးပြီး လိုအပ်ရင် fine-tune
recovery pass နဲ့ ပြန်လေ့ကျင့်ပေးပါတယ်။ App မှာလည်း library
ထဲ သိမ်းထားတဲ့ ensemble တွေကို မှန်မှန် route လုပ်ပေးပြီး
explain လုပ်လို့လည်း ရပါပြီ။

## App library ensemble — kind, Bot routing, Explain

App မှာ train ပြီး model library ထဲ သိမ်းထားတဲ့ ensemble က
အခု single model လို မဆက်ဆံတော့ဘဲ သူ့ kind အမှန်
(`ensemble`) ကို ထိန်းထားပါတယ်။ Library ကနေ ဖွင့်လိုက်ရင်
Bot page ရဲ့ ensemble mode ဆီ route လုပ်ပေးပါတယ် — GGUF
bundle ကိုယ်တိုင်ကို ပို့ပေးပြီး member တွေကို ပျမ်းမျှပါတယ်၊
v1.8 က **Pick GGUF ensemble model** အတိုင်းပါပဲ၊ member
တစ်ခုတည်းကို bundle အစား ဘယ်တော့မှ အစားထိုး မသုံးပါ။
**Explain features** ကလည်း အခု app မှာ ensemble တွေအပေါ်
အလုပ်လုပ်ပါပြီ (v1.8 app explain က single trained model
ကိုပဲ ကာမိခဲ့ပြီး CLI ကတော့ bundle တွေကို explain လုပ်ပြီးသားပါ) —
အခန်း 17 က permutation-importance တိုင်းတာမှုကိုပဲ member
တွေအပေါ် ပျမ်းမျှပြီး ranked share bar တွေနဲ့ ပြပါတယ်။
Rust engine build မပါရင် app က မြန်မာ + English နဲ့
ရှင်းပြနေဆဲဖြစ်ပြီး importance ကိန်းဂဏန်းတွေကို Dart မှာ
ဘယ်တော့မှ အတု မလုပ်ပါ။

## Evaluate — `evaluate`

```sh
mm-ai-train evaluate --model model.gguf --data heldout.csv
mm-ai-train evaluate --model ensemble.gguf --data heldout.csv --json
mm-ai-train evaluate --model model.json --data data.csv \
  --label label --reference train.csv
```

`evaluate` က model ကို CSV ရဲ့ row တိုင်းအပေါ် run ပြီး
score တစ်ခုတည်းအစား metric အစုံအလင် report ထုတ်ပေးပါတယ်။
`--label` က model ရဲ့ label column ကို default ယူပါတယ်။
Model train **မလုပ်ခဲ့တဲ့** row တွေကို သုံးပါ — training
data ပေါ်မှာဆို အောက်က metric တိုင်းက အကောင်းဘက် လွန်နေပြီး
overfit ဖြစ်နေတဲ့ model က ပြည့်စုံသလို ထင်ရနိုင်ပါတယ်။

**Classification** အတွက် report မှာ ပါတာတွေက —

- **Accuracy** — မှန်အောင် predict လုပ်နိုင်တဲ့ row အချိုး။
- **Class တစ်ခုချင်း precision / recall / F1** — precision
  ဆိုတာ "ဒီ class လို့ predict လုပ်ထားတဲ့ row တွေထဲမှာ
  တကယ် ဟုတ်တာ ဘယ်နှခု"၊ recall ဆိုတာ "တကယ် ဒီ class
  ဖြစ်တဲ့ row တွေထဲမှာ ရှာတွေ့တာ ဘယ်နှခု"၊ F1 ကတော့
  အဲဒီနှစ်ခုရဲ့ harmonic mean ပါ။ Overall accuracy မြင့်နေပေမယ့်
  class တစ်ခုကို ဘယ်တော့မှ predict မလုပ်တာမျိုး ရှိနိုင်ပြီး
  ဒီ table မှာပဲ အဲဒါ ပေါ်လာတာပါ။
- **Confusion matrix** — row က true class၊ column က
  predicted class ဖြစ်လို့ diagonal ပြင်ပ cell တွေက ဘယ်
  class တွေ အချင်းချင်း ရောထွေးနေလဲ အတိအကျ ပြောပြပါတယ်။
- **Log loss** — ယုံကြည်မှုမြင့်ပြီး မှားတဲ့ probability တွေကို
  accuracy ထက် အများကြီး ပိုဒဏ်ပေးပါတယ်၊ နည်းလေ ကောင်းလေပါ။
  Accuracy တူတဲ့ model နှစ်ခု ဒီနေရာမှာ အများကြီး ကွာနိုင်ပြီး
  log loss နည်းတဲ့ဟာက ပို့ဖို့ ပိုစိတ်ချရလေ့ ရှိပါတယ်။
- **ROC AUC** — threshold အားလုံးအပေါ် ranking အရည်အသွေးပါ —
  0.5 ဆို ကျပန်း၊ 1.0 ဆို ပြည့်စုံတဲ့ ခွဲခြားမှုပါ။ Binary
  model အတွက် တိုက်ရိုက်၊ multiclass အတွက် class တစ်ခုချင်း
  one-vs-rest နဲ့ report ထုတ်ပေးပါတယ်။

**Regression** အတွက် report မှာ **MAE** (mean absolute
error၊ target ရဲ့ ကိုယ်ပိုင် unit နဲ့)၊ **RMSE** (root mean
squared error — လွဲချော်မှု ကြီးတာတွေကို ပိုဒဏ်ပေးပါတယ်) နှင့်
**R²** (target variance ရဲ့ ရှင်းပြနိုင်တဲ့ အချိုး၊ 1.0 ဆို
ပြည့်စုံ၊ 0 ဆို "mean ကို predict လုပ်တာထက် မသာဘူး"၊
အနှုတ်ဆို ပိုဆိုးပါတယ်) ပါပါတယ်။

`--json` က အဲဒီ report ကိုပဲ machine ဖတ်လို့ရတဲ့ ပုံစံနဲ့
ထုတ်ပေးပါတယ်၊ script တွေနဲ့ CI gate တွေအတွက် (ဥပမာ —
ပုံသေ held-out CSV ပေါ်မှာ accuracy သို့မဟုတ် AUC က
ကြမ်းပြင်အောက် ကျရင် build fail လုပ်တာ)။

### Reference CSV နဲ့ data drift နှိုင်းယှဉ်ခြင်း

```sh
mm-ai-train evaluate --model model.gguf --data new.csv \
  --reference train.csv
```

`--reference` ပေးရင် report မှာ reference CSV (များသောအားဖြင့်
training data၊ သို့မဟုတ် ပြီးခဲ့တဲ့လက production data) နဲ့
`--data` (data အသစ်) ကြား feature တစ်ခုချင်း drift
နှိုင်းယှဉ်ချက် ထပ်ပါလာပါတယ် — feature တိုင်းရဲ့ **mean နှင့်
standard-deviation shift**၊ ပြီးတော့ feature တစ်ခုချင်း
**PSI** (population stability index) heuristic score ပါ။
PSI က 0 နားမှာဆို feature ရဲ့ distribution က သိပ်မရွေ့သေးဘူး၊
တန်ဖိုး ကြီးလေ အများကြီး ရွေ့သွားလေပါ။ ဒီနေရာက PSI ကို
အဆုံးအဖြတ်အနေနဲ့ မဟုတ်ဘဲ မီးခိုးသတိပေးချက်အနေနဲ့ သဘောထားပါ —
binned distribution တွေအပေါ် heuristic တစ်ခုဖြစ်ပြီး row
အရေအတွက်နဲ့ binning အပေါ် sensitive ဖြစ်ပါတယ်၊ ပြီးတော့
drift ဖြစ်နေတဲ့ feature က model က အဲဒါကို တကယ်
အားကိုးနေမှသာ (အခန်း 17 က `explain` က အဲဒါ ဖြေပေးပါတယ်)
အထက်က metric တွေ တကယ် ပိုဆိုးသွားမှသာ အရေးပါတာပါ။
Label column ရဲ့ drift က feature တွေရဲ့ drift နဲ့ မေးခွန်း
မတူပါ — metric တွေကို အရင် စစ်ပြီး၊ drift ကို *ဘာကြောင့်*
ရွေ့သွားလဲ ရှင်းပြဖို့ သုံးပါ။

## Prune — `prune`

```sh
mm-ai-train prune --model model.gguf --out model-pruned.gguf \
  --sparsity 0.5
mm-ai-train prune --model ensemble.gguf --out ensemble-pruned.gguf \
  --sparsity 0.5 --data train.csv --label label --epochs 20
mm-ai-train prune --model model.gguf --out model-pruned.gguf \
  --sparsity 0.3 --json
```

`prune` က magnitude pruning ပါ — အသေးဆုံး magnitude weight
တွေကို တောင်းဆိုထားတဲ့ `--sparsity` အချိုး (0.5 = တစ်ဝက်)
သုည ဖြစ်တဲ့အထိ အတိအကျ သုည ထားပေးပါတယ်။ Single tabular
MLP ရော ensemble bundle ရော prune လုပ်လို့ရပါတယ် (member
တစ်ခုချင်း prune လုပ်ပါတယ်)။ Report မှာ တကယ် ရရှိတဲ့
sparsity — prune ပြီးနောက် သုည ဖြစ်နေတဲ့ weight အချိုး — ကို
ဖော်ပြပေးလို့ flag ကိုပဲ ယုံမနေဘဲ တောင်းဆိုချက် ပြည့်မပြည့်
စစ်လို့ရပါတယ်။ `--json` က report ကို machine ဖတ်လို့ရတဲ့
ပုံစံနဲ့ ထုတ်ပေးပါတယ်။ `--scope global` (default) က member
တစ်ခုချင်းအတွင်း layer အကုန်ပေါင်းပြီး rank လုပ်ပါတယ်၊
`--scope per-layer` က layer တိုင်းကို sparsity တူတူ ဖြတ်ပါတယ်။
`--out` က `--model` နဲ့ format family တူရပါမယ်၊
`--sparsity` အများဆုံး 0.95 ပါ။

Recovery မပါဘဲ prune လုပ်ရင် များသောအားဖြင့် accuracy
ကျပါတယ်။ `--data` (လိုရင် `--label` နဲ့အတူ) နှင့်
`--epochs` ပေးရင် prune ပြီးနောက် fine-tune လုပ်ပေးပါတယ် —
အဲဒီ CSV အပေါ် training ဆက်လုပ်ပြီး prune လုပ်ထားတဲ့
weight တွေကို mask နဲ့ သုညမှာ ထိန်းထားလို့ ကျန်တဲ့ weight
တွေက လျော်ကြေး ပေးနိုင်ပါတယ်။ မလုပ်ခင်/လုပ်ပြီးကို held-out
row တွေပေါ်မှာ `evaluate` နဲ့ နှိုင်းပါ — prune လုပ်၊
fine-tune လုပ်၊ evaluate လုပ်ပြီး၊ ကိုယ် ဂရုစိုက်တဲ့ metric
တွေ ကျန်ခဲ့မှသာ pruned model ကို သိမ်းပါ။ Sparsity မြင့်တိုင်း
အလိုအလျောက် ပိုကောင်းတာ မဟုတ်ပါ၊ တစ်နေရာကျော်ရင် model က
အပေါက်တွေ အများစု ဖြစ်သွားပြီး ဘယ် fine-tune ကမှ ပြန်မရနိုင်ပါ။

> **File အရွယ်အစား အမှန်အတိုင်း — prune လုပ်ရုံနဲ့ file
> မသေးသွားပါ။** Pruned model က dense အနေနဲ့ပဲ သိမ်းထားဆဲပါ —
> သုည weight က တခြား weight လိုပဲ byte အတူတူ ယူလို့
> GGUF/JSON အရွယ်အစား သိပ်မရွေ့ပါ။ တကယ် အရွယ်အစား
> သက်သာတာက pruning ကို quantization နဲ့ ပေါင်းမှပါ —
> `prune` ကိုယ်တိုင်မှာ `--quantize q8_0` / `q4_0` ပေးတာ (GGUF အဝင်/အထွက်) သို့မဟုတ် နောက်မှ export
> လုပ်ပါ (အခန်း 5၊ ensemble ဆို bundle တစ်ခုလုံး ပြန်
> quantize လုပ်ပါတယ်၊ အခန်း 17) — သို့မဟုတ် sparse format
> ကနေပါ၊ ဒီ engine က အဲဒါ မထုတ်ပါ။ Pruning က ဒီနေ့
> တကယ် ပေးတာက fine-tune လုပ်ရင် မူလ accuracy နားအထိ
> ပြန်ရောက်လေ့ရှိပြီး quantize လုပ်ရတာ ပိုခံတဲ့ ပိုကျဲတဲ့
> model တစ်ခုပါ၊ သူ့ချည်းပဲ file သေးသွားမယ် မျှော်ပြီး
> မပို့ပါနဲ့။

သတိထားစရာများ —

- Magnitude က အစားထိုး တိုင်းတာချက်ပါ၊ importance မဟုတ်ပါ။
  Scale ကြီးတဲ့ feature ပေါ်က weight သေးသေးလေးက scale
  သေးသေးလေး feature ပေါ်က weight ကြီးကြီးထက် ပိုအရေးပါနိုင်ပါတယ်၊
  prune ပြီးနောက် `evaluate` က စစ်ဆေးချက်ဖြစ်ပြီး sparsity
  ကိန်းဂဏန်းက မဟုတ်ပါ။
- Training row တွေနဲ့ fine-tune လုပ်ပြီး held-out row
  တွေနဲ့ evaluate လုပ်ပါ။ CSV တစ်ခုတည်းနဲ့ fine-tune
  လုပ်ပြီး အဲဒါနဲ့ပဲ အကဲဖြတ်ရင် training accuracy လိုပဲ
  pruned model ကို အကောင်းဘက် လွန်စေပါတယ်။
- မူလ model ကို သိမ်းထားပါ။ `prune` က `--out` ဆီ
  ရေးပေးပြီး `--model` ကို နေရာမှာ ဘယ်တော့မှ မပြင်လို့
  မူလဟာက နှိုင်းယှဉ်ဖို့ သို့မဟုတ် ပြန်သုံးဖို့ ကျန်နေပါတယ်။
