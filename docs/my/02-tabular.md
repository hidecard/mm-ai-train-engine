# ဇယားဒေတာ model များ — CSV / JSONL / SQLite

[Docs index](../README.md) · [English](../en/02-tabular.md)

`train` command က နံပါတ်အတန်းတွေကနေ MLP (multi-layer perceptron) model
ဆောက်ပေးပါတယ်။ Classification (softmax + cross-entropy) သို့မဟုတ်
regression (linear output + MSE) ဖြစ်ပြီး AdamW နဲ့ train ပါတယ်။
Feature standardization (mean/std) ကို ဒေတာကနေ တွက်ပြီး model file ထဲမှာ
သိမ်းထားကာ predict လုပ်ချိန်မှာ အလိုအလျောက် အသုံးချပေးလို့ ကိုယ်က
raw တန်ဖိုးတွေပဲ ထည့်ရပါတယ်။

## CSV

Header row ပါရပါမယ်။ Label/target column ကို နာမည်နဲ့ ရွေးပါ။ ကျန်
column အားလုံးက feature ဖြစ်သွားပါတယ် (`--features` နဲ့ သတ်မှတ်မထားရင်)။
Quoted field နဲ့ CRLF (Windows) line ending ရပါတယ်၊ string class label
ရပါတယ်၊ row မှားရင် line + column ပါတဲ့ error ပြပေးပါတယ်။

```sh
# ကိုယ်ပိုင် class နာမည်တွေနဲ့ classification
mm-ai-train train --data data.csv --label label \
  --classes "cat,dog,bird" --epochs 100 --hidden 16,8 --out model.bin

# Output နာမည်ပေးထားတဲ့ regression
mm-ai-train train --data houses.csv --target price --output-name price \
  --epochs 80 --hidden 16 --out price-model.json

# Column အချို့ပဲ feature အဖြစ်သုံး; multi-output regression
mm-ai-train train --data data.csv --features "size,rooms,age" \
  --target "price,rent" --output-name "price,rent" --out model.bin
```

`--task classification|regression` က optional ပါ။ `--target` ပေးရင်
regression၊ မပေးရင် classification လို့ ယူဆပါတယ်။ `--classes` က output
dimension ကိုလည်း သတ်မှတ်ပေးပြီး ဒေတာထဲက label တွေနဲ့ တိုက်စစ်ပေးပါတယ် —
မကိုက်ရင် model အမှား တိတ်တိတ်လေး မဆောက်ဘဲ error ရှင်းရှင်း ပြပေးပါတယ်။

## JSONL (numeric record များ)

တစ်ကြောင်းမှာ JSON object တစ်ခု ရေးပါ။

```json
{"features": [1.2, 3.4], "label": 2}
{"features": [100, 3], "target": [293.5]}
```

```sh
mm-ai-train train --data examples/sample.jsonl --epochs 60 --out model.bin
```

Text record တွေ (`{"text": ...}` / `{"question": ..., "answer": ...}`) က
ဒီမှာ မသုံးရပါဘူး — `train` က လက်မခံဘဲ [`train-text`](03-text-gpt.md)
ကို ညွှန်ပြပေးပါတယ်။

## SQLite (တိုက်ရိုက် reader)

`.db` file ကနေ တန်းပြီး train လို့ရပါတယ်။ Reader က ကိုယ်တိုင်ရေးထားတဲ့
std-only parser (b-tree page, record, overflow page) ဖြစ်ပြီး SQLite
library မသုံးပါဘူး။ Feature column တွေက numeric ဖြစ်ရပါမယ်
(integer/real သို့မဟုတ် numeric text)။ Label column က text သို့မဟုတ်
numeric ရပါတယ်။ NULL/blob feature တန်ဖိုးဆို error ရှင်းရှင်း ပြပါတယ်။

```sh
mm-ai-train tables --data data.db
# data.db: 2 table(s)
#   samples (120 rows): x1, x2, label
#   prices (60 rows): size, rooms, price

mm-ai-train train --data data.db --table samples --label label --out model.bin
mm-ai-train train --data data.db --table prices --target price --out price.bin
```

Database မှာ table တစ်ခုပဲ ရှိရင် `--table` မပေးလည်း ရပါတယ်။
ကန့်သတ်ချက်များ — main database file ပဲ ဖတ်ပါတယ် (WAL sidecar file တွေ
မဖတ်လို့ database ကို အရင် ပိတ်/checkpoint လုပ်ပါ)၊ UTF-8 ပဲ ရပါတယ်၊
WITHOUT ROWID table မရပါဘူး။ MySQL/Postgres စတာတွေအတွက်တော့ လိုတဲ့
column တွေကို `SELECT` လုပ်ပြီး CSV/JSONL export ထုတ်ကာ အထက်က loader
တွေနဲ့ train ပါ။

## Training option များ

| Flag | Default | အဓိပ္ပာယ် |
|---|---|---|
| `--epochs` | 100 | training epoch အရေအတွက် |
| `--hidden` | `32` | hidden layer အရွယ်များ၊ ဥပမာ `16,8` |
| `--activation` | `relu` | `relu` \| `tanh` \| `sigmoid` |
| `--lr` | 0.01 | learning rate |
| `--batch` | 32 | batch size |
| `--seed` | 42 | random seed (seed တူရင် ရလဒ် တူပါတယ်) |
| `--schedule` | `constant` | `constant` \| `cosine` \| `warmup-cosine` \| `step` |
| `--warmup` | 0 | LR warmup step (`> 0` ဆို warmup-cosine ဖြစ်ပါတယ်) |
| `--min-lr-ratio` | 0.1 | LR အနိမ့်ဆုံးကို `--lr` ရဲ့ အချိုးနဲ့ |
| `--step-size` / `--gamma` | total/3, 0.5 | step-decay ကြားကာလနဲ့ factor |
| `--clip` | 0 (ပိတ်) | gradient clipping max norm |
| `--patience` | 0 (ပိတ်) | early stopping patience (epoch) |
| `--min-delta` | 0 | early stopping အနည်းဆုံး တိုးတက်မှု |
| `--val-split` | 0, `--patience` ပါရင် 0.2 | validation အတွက် ခွဲထားမယ့် အချိုး |
| `--resume` | — | checkpoint ကနေ ဆက် train ရန် (အောက်ကြည့်ပါ) |

Early stopping က validation loss ကို စောင့်ကြည့်ပြီး အကောင်းဆုံး epoch ရဲ့
weight တွေကို ပြန်ယူပေးလို့ သိမ်းလိုက်တဲ့ model က နောက်ဆုံး model မဟုတ်ဘဲ
အကောင်းဆုံး model ဖြစ်ပါတယ်။

```sh
mm-ai-train train --data examples/sample.csv --label label --epochs 100 \
  --schedule warmup-cosine --warmup 20 --clip 1.0 --patience 8 --out model.bin
```

### Resume (ဆက် train ခြင်း)

`train` က ရေးတဲ့ `.bin`/`.json` checkpoint တိုင်းမှာ resume state
(weights + AdamW state + schedule အနေအထား + RNG) ပါပါတယ်။

```sh
mm-ai-train train --data examples/sample.csv --label label --epochs 50 \
  --resume model.bin --out model.bin
```

`--epochs` က *ထပ်တိုး* epoch အရေအတွက်ပါ။ Resume က MLP အတွက်ပဲ ဖြစ်ပြီး
ဒေတာ၊ batch size၊ standardization အတူတူမှ အတိအကျ မှန်ပါတယ်။ GGUF
file မှာ resume state မပါဝင်နိုင်လို့ CLI က မှန်းမလုပ်ဘဲ ရှင်းရှင်း
ပြောပေးပါတယ်။

## Predict, inspect, bot

```sh
mm-ai-train inspect --model model.bin
mm-ai-train predict --model model.bin --input "-2,-2"
mm-ai-train predict --model model.bin --data new-rows.csv
mm-ai-train predict --model model.bin --input "-2,-2" \
  --format json --predict-out preds.json
mm-ai-train bot --model model.bin
```

- `--input` က feature တန်ဖိုးတစ်တန်း၊ comma ခြားပြီး model ရဲ့ feature
  အစဉ်အတိုင်း ထည့်ရပါတယ် (`inspect` မှာ ကြည့်ပါ)။
- `--data` က model ရဲ့ feature column တွေ ပါတဲ့ CSV တစ်ခုလုံးကို predict
  လုပ်ပေးပါတယ်။ Label column ပါရင်လည်း လျစ်လျူရှုထားပါတယ်။
- `--format text|json|csv` နဲ့ `--predict-out <file>` က prediction တွေကို
  ကိုယ်ရွေးတဲ့ file ထဲ သိမ်းပေးပါတယ် (`--format` မပေးရင် extension က
  format ကို ရွေးပေးပါတယ်)။
- `bot` က feature တစ်ခုချင်းကို နာမည်နဲ့ မေးပါတယ် — ဒါမှမဟုတ် ပထမ
  prompt မှာပဲ တန်ဖိုးအားလုံး comma ခြား ရိုက်ထည့်လို့လည်း ရပါတယ်။
  `quit`/`exit` ရိုက်ရင် ထွက်ပါတယ်။

Model ကို `.bin`, `.json`, `.gguf` ဘယ် format နဲ့မဆို
`predict` / `inspect` / `bot` မှာ ဖွင့်လို့ရပါတယ်။ Format ပြောင်းချင်ရင်
သို့မဟုတ် ONNX export လုပ်ချင်ရင် [Model format များ](05-model-formats.md)
ကို ကြည့်ပါ။
