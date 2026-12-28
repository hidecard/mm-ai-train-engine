# Calibration, distillation နှင့် active learning (v2.0)

Engine 2.0.0, app 1.17.0။ Tabular classification model တွေကို
ယုံကြည်စိတ်ချရအောင်၊ သေးအောင် လုပ်ဖို့ သုံးခု ထပ်ပါလာပါတယ် —
`evaluate` မှာ probability အရည်အသွေး (Brier, PR AUC,
calibration)၊ ensemble ကို MLP တစ်ခုတည်းဖြစ်အောင် `distill`၊
label တပ်ဖို့ အသင့်တော်ဆုံး row ရွေးပေးတဲ့ `active`။

## Evaluate: Brier, PR AUC, calibration

```sh
mm-ai-train evaluate --model model.gguf --data heldout.csv
mm-ai-train evaluate --model ensemble.gguf --data heldout.csv --calibration-bins 10 --json
```

v1.9 metric တွေအပြင် classification report မှာ ပါလာတာတွေ:

- **Brier score** — probability အမှား၏ mean squared တန်ဖိုး။
  Multiclass မှာ 0..=2၊ binary မှာ 0..=1။ နည်းလေ ကောင်းလေ။
  ယုံကြည်မှုမြင့်ပြီး မှားတဲ့အဖြေကို log loss လို ဒဏ်ပေးပေမယ့်
  တန်ဖိုး အကန့်အသတ်ရှိပါတယ်။
- **PR AUC (average precision)** — precision-recall ranking
  အရည်အသွေး။ Chance level က 0.5 မဟုတ်ဘဲ class **prevalence**
  ဖြစ်လို့ class မညီမျှရင် ပိုရိုးသားတဲ့ metric ပါ။
- **Calibration bins + ECE** — predicted probability အလိုက်
  bin ခွဲပြီး (`--calibration-bins` 2..=50, default 10) bin
  တစ်ခုချင်းမှာ ပျမ်းမျှ predicted နဲ့ တကယ် မှန်တဲ့ အချိုးကို
  နှိုင်းပြပါတယ်။ ECE က အဲဒီကွာဟမှုရဲ့ weighted mean ပါ —
  0 ဆိုရင် "80% လို့ ပြောရင် 80% မှန်တယ်" ဆိုတဲ့ သဘောပါ။

အမှန်ပြောရရင် ECE က bin အရေအတွက်ပေါ် မူတည်ပြီး eval row
နည်းရင် (100 အောက်) ယုံကြည်လို့ မရပါဘူး — report ထဲမှာလည်း
ပြောထားပါတယ်။ Bin အလွတ်တွေက `n/a` (JSON `null`) ပြပြီး
NaN ဘယ်တော့မှ မထွက်ပါဘူး။

## Distill — `distill`

```sh
mm-ai-train train --data train.csv --label label --ensemble 5 --out ensemble.gguf
mm-ai-train distill --teacher ensemble.gguf --data rows.csv --out student.gguf
mm-ai-train predict --model student.gguf --input "1.2,3.4"
```

`distill` က teacher (ensemble bundle သို့မဟုတ် model တစ်ခု) ရဲ့
soft probability တွေကို student MLP တစ်ခုတည်းက သင်ယူအောင်
train ပေးပါတယ် (`--temperature` default 2၊ `--alpha` default
0.7 က soft term အလေးချိန်)။ Transfer CSV မှာ label မပါလည်း
ရပါတယ် — အဲဒီအခါ hard term ကို ဖြုတ်ပြီး report မှာ
`alpha_effective = 1` လို့ အမှန်ပြောပါတယ်။ Student ကို
`--out` extension အလိုက် သိမ်းပြီး predict/bot/serve/export
အကုန် သုံးလို့ရပါတယ်။

Student accuracy က teacher နဲ့ နီးစပ်ပေမယ့် ပုံမှန်အားဖြင့်
နည်းနည်း နိမ့်ပါတယ် — accuracy နည်းနည်း စွန့်ပြီး သေးပြီး
မြန်တဲ့ model တစ်ခု ရတာပါ။ Classification ပဲ ရပါတယ်။

## Active learning — `active` နှင့် `predict --uncertainty`

```sh
mm-ai-train active --model ensemble.gguf --data pool.csv --top-k 50 --out to-label.csv
mm-ai-train predict --model model.gguf --data rows.csv --uncertainty
```

`active` က label မတပ်ရသေးတဲ့ row တွေကို model မသေချာမှု
အလိုက် စီပြီး top-k ရွေးပေးပါတယ် — အမသေချာဆုံး row တွေက
label တစ်ခုချင်းစီအတွက် အသင်ပေးနိုင်ဆုံး ဖြစ်လေ့ရှိပါတယ်။
Strategy တွေက `entropy` (default), `margin`,
`least-confidence`, `disagreement` (ensemble member
သဘောမတူမှု၊ member ≥2 လို)။ `--out` က ရွေးထားတဲ့ row
တွေကို **မူရင်း column အကုန်** ပါအောင် ရေးပေးလို့ label
တပ်ပြီး training data ထဲ ပြန်ထည့်ရုံပါပဲ။
`predict --uncertainty` က row တစ်ခုချင်း entropy/margin
ပြပေးပါတယ်။

Uncertainty score တွေက heuristic ပါ၊ calibrated error
probability မဟုတ်ပါဘူး — row တစ်ခုက တကယ် ambiguous
ဖြစ်လို့၊ label မှားလို့လည်း မသေချာနိုင်ပါတယ်။ Ranking ကို
မျက်စိမှိတ် မယုံခင် `evaluate` နဲ့ calibration စစ်ပါ။
Classification ပဲ ရပါတယ်။
