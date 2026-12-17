# Text model များ — tiny GPT

[Docs index](../README.md) · [English](../en/03-text-gpt.md)

`train-text` က ကိုယ့် text ပေါ်မှာ decoder-only Transformer အသေးလေး
(causal multi-head attention, pre-LN block, GELU MLP) train ပေးပါတယ်။
Byte-level BPE tokenizer ကို ကိုယ့်ဒေတာနဲ့ train ပြီး model file ထဲမှာပဲ
သိမ်းထားလို့ UTF-8 အားလုံး — English, မြန်မာ, emoji — unknown token
မရှိဘဲ ရပါတယ်။

ကန့်သတ်ချက်ကို အရင် ရှင်းရှင်း ပြောပါရစေ — ဒါက **tiny** CPU model ပါ
(default ~170k parameter)။ သင်ယူဖို့နဲ့ ကိုယ်ပိုင် dataset အသေးလေးတွေအတွက်
ဖြစ်ပါတယ်။ ဒေတာကို မှတ်မိ/pattern လိုက်တာမျိုးပဲ လုပ်နိုင်ပြီး LLM
မဟုတ်ပါဘူး။ Laptop မှာ epoch များများ train လည်း LLM ဖြစ်မလာပါဘူး။
`--d-model`/`--layers` ကြီးကြီးနဲ့ ဒေတာများများ ဆိုရင်တော့ ပိုကောင်းလာပြီး
CPU အချိန် ပိုကုန်ပါတယ်။

## Q&A chat model

`.jsonl` file မှာ တစ်ကြောင်းမှာ record တစ်ခု ရေးပါ။

```json
{"question": "What is the capital of Myanmar?", "answer": "The capital of Myanmar is Naypyidaw."}
```

```sh
mm-ai-train train-text --data examples/qa.jsonl --epochs 60 --out qa-model.bin
mm-ai-train chat --model qa-model.bin
```

```text
you: What is the capital of Myanmar?
bot: The capital of Myanmar is Naypyidaw.
you: မြန်မာနိုင်ငံ၏ အကြီးဆုံးမြို့က ဘာလဲ?
bot: မြန်မာနိုင်ငံ၏ အကြီးဆုံးမြို့သည် ရန်ကုန်မြို့ ဖြစ်သည်။
```

Q&A အတွဲတွေကို `Question: ...\nAnswer: ...` ပုံစံနဲ့ end-of-sequence
token ပါပြီး ရေးပါတယ်။ Default `--mask-prompt true` က training loss ကို
အဖြေ token တွေပေါ်မှာပဲ တွက်လို့ model က မေးခွန်းကူးတာမဟုတ်ဘဲ အဖြေ
သင်ယူဖို့ အားစိုက်နိုင်ပါတယ်။ Sequence တစ်ခုလုံး train ချင်ရင်
`--mask-prompt false` ထားပါ။

## Raw text model

```sh
mm-ai-train train-text --data examples/sample.txt --epochs 40 --out text-model.bin
mm-ai-train generate --model text-model.bin --prompt "The engine" --temperature 0
```

`.txt` က raw text ပါ။ `.jsonl` မှာ `{"text": "..."}` document တွေလည်း
ထည့်လို့ရပါတယ်။ `generate` က prompt ကို ဆက်ရေးပေးပြီး `chat` က Q&A
train ထားတဲ့ model အတွက် မေး/ဖြေ loop ပါ။ နှစ်ခုစလုံးမှာ `--tokens`
(default 80), `--temperature` (0 = greedy; generate default 0.8, chat
default 0.7), `--top-k` (default 40, 0 = ပိတ်), `--seed` (default 42)
ရပါတယ်။ Generation က KV cache သုံးပါတယ်။ Context length ကျော်သွားရင်
ပြန် prefill လုပ်ပါတယ်။

## PDF ထည့်ခြင်း

Simple PDF တွေကို တန်း train လို့ရသလို အရင် extract လည်း လုပ်လို့ရပါတယ်။

```sh
mm-ai-train extract-pdf --input notes.pdf --out notes.txt
mm-ai-train train-text --data notes.pdf --out text-model.bin
```

Extraction က ကိုယ်တိုင်ရေးထားတဲ့ parser + DEFLATE decoder ပါ (FlateDecode
stream, Tj/TJ text operator)။ ကန့်သတ်ချက်များ — OCR မပါပါဘူး
(scanned/image PDF ဆို error ရှင်းရှင်း ပြပါတယ်)၊ ToUnicode CMap သို့မဟုတ်
custom font encoding မရပါဘူး (subsetted-font glyph တွေ ပျက်နိုင်ပါတယ်)၊
decryption မရပါဘူး၊ layout က အကြမ်းဖျင်းပဲ မှန်ပါတယ်။ Raw PDF က model ကို
text ရဲ့ style ပဲ သင်ပေးတာပါ၊ မေး/ဖြေ မသင်ပေးပါဘူး — chat အတွက်ဆို
extract လုပ်ထားတဲ့ text ကို Q&A JSONL အတွဲတွေ ပြောင်းပါ။

## Training option များ

| Flag | Default | အဓိပ္ပာယ် |
|---|---|---|
| `--epochs` | 30 | training epoch အရေအတွက် |
| `--layers` | 2 | Transformer block အရေအတွက် |
| `--heads` | 4 | attention head အရေအတွက် |
| `--d-model` | 64 | model width (heads နဲ့ စားပြတ်ရပါမယ်) |
| `--context` | 64 | context length (token) |
| `--vocab` | 512 | byte-BPE vocabulary အရွယ် |
| `--lr` | 0.003 | learning rate |
| `--seed` | 42 | random seed |
| `--mask-prompt` | `true` | Q&A loss ကို အဖြေ token တွေပေါ်မှာပဲ တွက် |
| `--schedule` | `constant` | `constant` \| `cosine` \| `warmup-cosine` \| `step` |
| `--warmup` | 0 | LR warmup step (`> 0` ဆို warmup-cosine) |
| `--min-lr-ratio` | 0.1 | LR အနိမ့်ဆုံးကို `--lr` ရဲ့ အချိုးနဲ့ |
| `--clip` | 1.0 | gradient clipping max norm, 0 = ပိတ် |

`--out` က extension နဲ့ format ရွေးပေးပါတယ် — `.json` ဆို လူဖတ်လို့ရတဲ့
JSON၊ `.gguf` ဆို GGUF v3 container၊ ကျန်တာဆို binary ပါ။ `inspect` နဲ့
`export` က text model တွေအတွက်လည်း ရပြီး train ပြီးသား model ကို web
သို့မဟုတ် Telegram မှာ တင်လို့ရပါတယ် — [Bot များ](06-bots.md) ကို
ကြည့်ပါ။ Flutter app မှာလည်း text Q&A model ကို device ပေါ်မှာပဲ train
လို့ရပါတယ် — [app လမ်းညွှန်](07-flutter-app.md) ကို ကြည့်ပါ။
