# GRU future exogenous, held-out app Evaluate, sampling control နှင့် UI polish (v2.2)

Engine 2.2.0, app 1.19.0. အသစ် ၄ ခု: GRU forecast model က known
future exogenous input သုံးလို့ရပြီ (MLP ပဲ မဟုတ်တော့), app မှာ
**held-out** CSV နဲ့ evaluate လုပ်ပြီး data drift ကြည့်လို့ရပြီ, text
generation မှာ **top-p** နဲ့ **repetition penalty** control ပါပြီ,
app Train/Bot page UI/UX polish လုပ်ထားပါတယ်။

## GRU + `--future-exog`

```sh
mm-ai-train train-forecast --data sales.csv --model gru \
  --columns sales,temp --target sales --future-exog \
  --out sales-gru-exog.gguf
mm-ai-train predict-forecast --model sales-gru-exog.gguf \
  --data sales.csv --future-data future.csv --interval 90
```

`future.csv` format က chapter 20 အတိုင်းပဲ (exogenous column တွေပဲ,
header + `horizon` row အတိအကျ)။ GRU က ဘယ်လို သုံးလဲ: sequence က
အတိတ် `window` step (column အကုန်) နောက်မှာ အနာဂတ် `horizon` step
ဆက်ပါတယ်။ အနာဂတ် step တိုင်းမှာ exogenous တန်ဖိုးအမှန်တွေ ပါပြီး
target နေရာမှာ target ရဲ့ training mean (normalize လုပ်ရင် 0)
ထည့်ထားပါတယ် — အနာဂတ် target က ခန့်မှန်းရမယ့်ဟာမို့ placeholder
ပဲ ဖြစ်ပြီး အမှန်တန်ဖိုး leak မဖြစ်ပါဘူး။ နောက်ဆုံး hidden state ကနေ
linear head နဲ့ horizon အကုန် ထုတ်ပါတယ်။ Interval calibration
(chapter 20) လည်း အရင်အတိုင်း ရပါတယ်။

ကန့်သတ်ချက်: future တန်ဖိုးက တကယ် သိထား/စီစဉ်ထားတာ ဖြစ်ရပါမယ်။
မှားတဲ့ future input ဆို forecast မှားပါမယ်, interval က input
အမှားကို မကာကွယ်ပါဘူး။ GRU unroll/memory cap က `window +
horizon` step နဲ့ တွက်တော့ window+horizon ရှည်ပြီး hidden ကျယ်ရင်
`--hidden` လျှော့ရနိုင်ပါတယ်။

Library: `ForecastModel::train_gru_multi_future_exog`,
`train_multi_with_kind_future_exog` (နှစ်မျိုးလုံး), GGUF မှာ
`mmte.forecast_future_exog = true` + kind `gru` round-trip ရပါတယ်။

## App held-out Evaluate + drift

Train page မှာ **Model evaluation** section အသစ် ပါပြီး ရွေးစရာ
၂ ခု ရှင်းရှင်း ခွဲထားပါတယ်:

- **Training data** — v2.1 in-sample စစ်တာ။ ကိန်းဂဏန်း ကောင်းလွန်း
  တတ်လို့ sanity check ပဲ။
- **Held-out CSV** — model train **မလုပ်ထားတဲ့** labelled CSV
  ရွေးပါ (feature + label column အတူတူ)။ ဒါက ရိုးသားတဲ့ quality
  ခန့်မှန်းချက်ပါ။ Single model ရော ensemble ရော ရပါတယ်။

Training CSV load ထားရင် drift reference အဖြစ် ပို့ပေးပြီး result
မှာ **Data drift** view ပါလာပါတယ် — feature တိုင်းအတွက် PSI
(population stability index) အကြီးဆုံးကနေ စီပြပြီး mean shift ကို
reference standard deviation ယူနစ်နဲ့ ပြပါတယ်။ App မှာ ပြတဲ့ PSI
အဆင့် (< 0.1 နည်း, 0.1–0.25 အလတ်, > 0.25 များ) က အသုံးများတဲ့
**heuristic** ပဲ ဖြစ်ပြီး statistical guarantee မဟုတ်ပါဘူး။ File
သေးရင် PSI က noisy ဖြစ်တတ်ပါတယ်။ Drift များရင် held-out data က
training data နဲ့ မတူတော့ဘူးလို့ ဆိုလိုပြီး metric တွေ တကယ့်အသုံးမှာ
မကိုက်နိုင်ပါဘူး။

FFI: `mmte_evaluate_json` က optional `reference_csv` string
လက်ခံပါတယ် (`csv` လို 256 KB cap)။ Reply ရဲ့ `drift` field က
`null` အစား တန်ဖိုး ပါလာပါမယ်။

## Sampling control — top-p + repetition penalty

`generate` နဲ့ `chat` မှာ flag အသစ် ၂ ခု (top-k က အရင်ကတည်းက ရှိ):

```sh
mm-ai-train generate --model qa.gguf --prompt "The engine" \
  --temperature 0.7 --top-k 40 --top-p 0.9 --repetition-penalty 1.2
mm-ai-train chat --model qa.gguf --top-p 0.9 --repetition-penalty 1.2
```

- `--top-p <f>` (nucleus sampling, default `1.0` = ပိတ်): cumulative
  probability `f` ရောက်တဲ့ အဖြစ်နိုင်ဆုံး token အစုအသေးဆုံးကို
  ထားပြီး အထဲက sample လုပ်ပါတယ်။ နည်းရင် safe/ထပ်တလဲလဲ, များရင်
  ပိုစုံပါတယ်။ `(0, 1]` အတွင်း ဖြစ်ရပါမယ်။
- `--repetition-penalty <f>` (default `1.0` = ပိတ်): prompt ထဲမှာ
  ပါပြီးသား/ထုတ်ပြီးသား token တွေကို နှိမ့်ချပါတယ် (CTRL style:
  positive logit ÷ penalty, negative logit × penalty)။ `1.1–1.3`
  ဆို loop ပြတ်တတ်ပါတယ်။ များလွန်းရင် လိုအပ်တဲ့ စကားလုံးပါ ရှောင်သွား
  တတ်ပါတယ်။ Finite နဲ့ `> 0` ဖြစ်ရပါမယ်။ `--temperature 0`
  (greedy) မှာလည်း အလုပ်လုပ်ပါတယ် — loop အဖြစ်ဆုံးက အဲဒီမှာပါ။

အစဉ်: repetition penalty → temperature → top-k → top-p → sample။
Control အသစ် ၂ ခု ပိတ်ထားရင် seed အတူတူနဲ့ v2.1 output အတိအကျ
ရပါတယ်။ တန်ဖိုး မှားရင် silent clamp မလုပ်ဘဲ error ရှင်းရှင်း
ပြပါတယ် (CLI, FFI, `serve` အကုန်; `serve` chat JSON မှာ optional
`top_p` / `repetition_penalty` လက်ခံပါတယ်)။

App Bot page (text Q&A mode) မှာ **Reply controls** နဲ့ temperature,
top-k, top-p, repetition penalty slider တွေ + reset ခလုတ် ပါပါတယ်။
Default က အရင် fixed behaviour အတိုင်း (0.7 / 40 / ပိတ် / ပိတ်)။
FFI symbol အသစ် မပါတဲ့ engine အဟောင်းဆိုရင် app က အဲဒါကို ပြောပြီး
engine default နဲ့ ဖြေပါတယ် — control သုံးထားသလို ဟန်မဆောင်ပါဘူး။

Library: `SamplingConfig`, `Gpt::generate_with_sampling`,
`Llama::generate_with_sampling` (cached + uncached ကိုက်ပါတယ်);
FFI `mmte_chat_with_sampling_json`။

## App UI/UX polish

Train နဲ့ Bot page: icon section header တွေ တစ်သမတ်တည်း ဖြစ်လို့
feature ရှာရလွယ်ပါတယ်, card တွေ ရှင်းထားတယ်, touch target 48dp,
desktop မှာ content အကျယ် ကန့်သတ်ထားတယ်, phone အကျယ်မှာ
responsive wrap ဖြစ်တယ်, Bot composer အမြဲ မြင်ရတယ်, light/dark
theme က colour-scheme role တွေနဲ့ ဆောက်ထားပါတယ် (hard-coded
surface မပါ)။ Feature ဘာမှ မဖြုတ်ထားပါဘူး။ Evaluate က သူ့ section
နဲ့ အမြဲ မြင်ရတဲ့နေရာ ရောက်သွားပါတယ်။

## v2.2 မှာ မပါတာ

MP3/OGG audio decoding မထည့်ထားပါဘူး — audio က WAV/FLAC ပဲ
(chapter 11/14)။ တဝက်တပျက် decoder ထက် "မရပါ" လို့ ရိုးရိုးသားသား
ပြောတာ ပိုကောင်းပါတယ်။
