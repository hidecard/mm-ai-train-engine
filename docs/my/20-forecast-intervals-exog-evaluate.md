# Forecast interval, future exogenous input နှင့် app Evaluate (v2.1)

Engine 2.1.0, app 1.18.0။ သုံးခု ထပ်ပါလာပါတယ် — forecast model
တွေက point forecast ဘေးမှာ prediction **အပိုင်းအခြား** (range)
ပြပေးနိုင်လာတယ်၊ multivariate forecast model တွေက input column
တွေရဲ့ သိပြီးသား **အနာဂတ်** တန်ဖိုးတွေကို သုံးနိုင်လာတယ်၊
app ရဲ့ Train page မှာ CLI မလိုဘဲ train ပြီးသား model ကို
**evaluate** လုပ်နိုင်လာပါတယ်။

## Prediction interval — `predict-forecast --interval`

```sh
mm-ai-train train-forecast --data sales.csv --column sales --out sales.gguf
mm-ai-train predict-forecast --model sales.gguf --data sales.csv \
  --column sales --interval 90
```

`--interval` က `80`, `90`, `95` (ရာခိုင်နှုန်း) သုံးခုပဲ လက်ခံပါတယ်။
Horizon step တိုင်းမှာ point forecast နဲ့အတူ အောက်/အပေါ်
အပိုင်းအခြား ပြပေးပါတယ် — 90 ဆိုရင် *အနာဂတ်က calibration
ကာလနဲ့ တူညီစွာ ပြုမူမယ်ဆိုရင်* တကယ့်တန်ဖိုးကို အချိန် 90%
ခန့် အပိုင်းအခြားထဲမှာ ပါအောင် တည်ဆောက်ထားတာပါ။

အလုပ်လုပ်ပုံ (split-conformal ပုံစံ): train လုပ်ချိန်မှာ model ကို
held-out နောက်ဆုံး 20% validation window တွေပေါ်မှာလည်း
run ပြီး horizon step တိုင်းရဲ့ absolute residual ကို စုပါတယ်။
Step တစ်ခုရဲ့ အပိုင်းအခြား တစ်ဝက်အကျယ်က အဲဒီ residual တွေရဲ့
သက်ဆိုင်ရာ quantile ပါ — horizon step အလိုက် အကျယ် တစ်ခုစီ
ဖြစ်လို့ နောက်ကျ step တွေက ပုံမှန်အားဖြင့် ပိုကျယ်ပါတယ်။
အဲဒါက ရိုးသားပါတယ် — ပိုဝေးလေ ပိုမသေချာလေပါ။ Calibration
quantile တွေကို model file ထဲမှာ သိမ်းထားလို့ predict လုပ်ချိန်မှာ
ဒေတာ ထပ်မလိုပါ။

ရိုးသားတဲ့ ကန့်သတ်ချက်များ:

- **Coverage က အနီးစပ်ဆုံးပဲ ဖြစ်ပြီး အာမ မခံပါ။** စာအုပ်ထဲက
  conformal အာမခံချက်တွေက calibration point တွေ exchangeable
  (independent, identically distributed) ဖြစ်တယ်လို့ ယူဆပါတယ်။
  Forecast validation window တွေက အချင်းချင်း ထပ်နေပြီး
  time series တွေက အချိန်အလိုက် မှီခိုနေလို့ အဲဒီ ယူဆချက်က
  အတိအကျ မမှန်ပါ။ "90%" ကို "validation ကာလနဲ့ တူတဲ့ ဒေတာမှာ
  90% ခန့်" လို့ပဲ သဘောထားပါ၊ ကတိ မဟုတ်ပါ။
- Train ပြီးနောက် အခြေအနေ ရုတ်တရက် ပြောင်းလဲမှု (ဈေးပြောင်းတာ၊
  ဆိုင်အသစ်၊ sensor ပျက်တာ) က point forecast ကို ပျက်စီးစေသလို
  အပိုင်းအခြားကိုလည်း ပျက်စီးစေပါတယ်။ လတ်တလော ဒေတာနဲ့
  ပြန် train လုပ်ပါ။
- Series တိုရင် window နည်းနည်းနဲ့ပဲ calibrate လုပ်ရလို့
  အကျယ်တွေကိုယ်တိုင်က ဆူညံပါတယ်။ သမိုင်း ပိုရှည်လေ
  အပိုင်းအခြား ပိုငြိမ်လေပါ။
- **Model အဟောင်းတွေ ပြန် train ရပါမယ်။** v2.1 မတိုင်ခင်
  train ထားတဲ့ forecast model တွေမှာ calibration quantile
  မပါပါ။ အဲဒါတွေကို `--interval` တောင်းရင် ပြန် train ဖို့
  ပြောတဲ့ ရှင်းလင်းတဲ့ error ထွက်ပါတယ် — တိတ်တိတ်လေး
  တီထွင်ထားတဲ့ အပိုင်းအခြား ဘယ်တော့မှ မပြပါ။
- 80/90/95 သုံးခုပဲ ရှိပါတယ်။ တခြား level (ဥပမာ
  `--interval 99`) က ရှင်းလင်းတဲ့ error ပါ၊ နီးစပ်ရာ
  ခန့်မှန်းပေးတာ မဟုတ်ပါ။

## Future exogenous input — `--future-exog` / `--future-data`

သာမန် multivariate model (အခန်း 15) က column တိုင်းရဲ့ အတိတ်ကို
ကြည့်ပြီး target ကိုပဲ ခန့်မှန်းပါတယ်။ တခါတလေ input column
တစ်ခုရဲ့ အနာဂတ်တန်ဖိုးကို ကြိုသိနေတတ်ပါတယ် — မနက်ဖြန်
ရာသီဥတု ခန့်မှန်းချက်၊ နောက်အပတ် စီစဉ်ထားတဲ့ ဈေးနှုန်း၊
အားလပ်ရက် ပြက္ခဒိန်။ `--future-exog` က horizon အတွင်းမှာ
အဲဒီ အနာဂတ် input တန်ဖိုးတွေကို သုံးတတ်အောင် model ကို
train ပေးပါတယ်:

```sh
mm-ai-train train-forecast --data sales.csv \
  --columns sales,temp --target sales --future-exog \
  --out sales-exog.gguf
mm-ai-train predict-forecast --model sales-exog.gguf \
  --data sales.csv --future-data future.csv --interval 90
```

`future.csv` မှာ exogenous column တွေပဲ ပါပါတယ် (`--columns`
ထဲက target မဟုတ်တဲ့ အကုန်)၊ horizon step တစ်ခုကို row
တစ်ကြောင်း၊ အချိန်အစဉ်အတိုင်းပါ:

```csv
temp
31.5
32.0
30.8
```

Header က exogenous column နာမည်တွေ ဖြစ်ရပြီး file မှာ
**အတိအကျ `horizon` row** ရှိရပါမယ် — နည်းရင် ဒါမှမဟုတ်
များရင် ရှင်းလင်းတဲ့ error ပါ၊ တိတ်တိတ်လေး ဖြည့်တာ/ဖြတ်တာ
မလုပ်ပါ။ `--future-exog` နဲ့ train ထားတဲ့ model က predict
ချိန်မှာ `--future-data` လိုအပ်ပြီး၊ မပါဘဲ train ထားတဲ့
model က `--future-data` ကို ငြင်းပါတယ်။ Mode နှစ်ခု
တိတ်တိတ်လေး ဘယ်တော့မှ မရောပါ။

ရိုးသားတဲ့ ကန့်သတ်ချက်များ:

- **v2.1 မှာ MLP ပဲ ရပါတယ်။** `--future-exog` ကို `--model gru`
  နဲ့ သုံးရင် v2.1 မှာ error ပါ။ GRU support က v2.2 မှာ
  ရောက်လာပါတယ် (chapter 21)။
- အနာဂတ်တန်ဖိုးတွေက **သိပြီးသား ဒါမှမဟုတ် စီစဉ်ထားတဲ့**
  input တွေ ဖြစ်ရပါမယ် — ရာသီဥတု ခန့်မှန်းချက်၊ ကိုယ်တိုင်
  သတ်မှတ်တဲ့ ဈေးနှုန်း၊ ပြက္ခဒိန်။ Input column ကိုယ်တိုင်ကို
  အရင် ခန့်မှန်းရမယ်ဆိုရင် ဒီ feature က အဲဒီ ပြဿနာကို
  မဖယ်ရှားပေးပါ — ရွှေ့ပေးရုံပဲပါ။
- **Future input မှားရင် forecast မှားပါမယ်။** Model က
  `future.csv` ကို လုံးဝ ယုံကြည်ပါတယ်။ ရာသီဥတု ခန့်မှန်းချက်
  မှားရင် ရောင်းအား ခန့်မှန်းချက် မှားထွက်ပါမယ်၊ prediction
  interval ကလည်း input အမှားကို ထည့်မတွက်ပါ — အဲဒါက
  တကယ့် future input တွေနဲ့ calibrate လုပ်ထားတာပါ။
- Target column ကပဲ ခန့်မှန်းခံရတာပါ။ Exogenous column တွေက
  သုံးခံရရုံပဲ ဖြစ်ပြီး ဘယ်တော့မှ မခန့်မှန်းပါ။

## App Evaluate — Train page ခလုတ်

App ထဲမှာ tabular model train ပြီးရင် Train page မှာ
**Explain features** ဘေးမှာ **Evaluate** ခလုတ် ပါလာပါတယ်
(Explain က အရင်ကတည်းက ရှိပြီးသားပါ၊ Evaluate က app 1.18.0
မှာ အသစ်ပါ)။ Engine ရဲ့ tabular metric အစုံအလင်ကို FFI
`mmte_evaluate_json` ကနေ run ပြီး ပြပေးပါတယ်:

- classification: accuracy, class တစ်ခုချင်း precision /
  recall / F1, confusion matrix, log loss, ROC AUC, PR AUC,
  Brier score, calibration ECE;
- regression: MAE / RMSE / R²။

App ထဲမှာပဲ ပြောထားတဲ့ ရိုးသားတဲ့ ကန့်သတ်ချက်: Evaluate က
**load လုပ်ထားတဲ့ training data** ကိုပဲ အမှတ်ပေးတာပါ —
model train ခဲ့တဲ့ row တွေပါပဲ။ အဲဒါက **in-sample**
evaluation ဖြစ်လို့ ကိန်းဂဏန်းတိုင်းက optimistic ဖြစ်ပြီး
overfit ဖြစ်နေတဲ့ model က ပြည့်စုံသလို ထင်ရနိုင်ပါတယ်။
Sanity check အနေနဲ့ပဲ သုံးပါ ("training က တစ်ခုခု သင်ယူခဲ့ရဲ့လား၊
ဘယ် class တွေ ရောနေလဲ")၊ အရည်အသွေး ခန့်မှန်းချက်အနေနဲ့
မဟုတ်ပါ။ ရိုးသားတဲ့ ကိန်းဂဏန်းအတွက် row တချို့ကို training
ထဲ မထည့်ဘဲ ချန်ထားပြီး CLI နဲ့ run ပါ:

```sh
mm-ai-train evaluate --model model.gguf --data heldout.csv
```

Metric အဓိပ္ပာယ်တွေအတွက် အခန်း 18 ကို၊ Brier / PR AUC /
calibration အတွက် အခန်း 19 ကို ကြည့်ပါ။
