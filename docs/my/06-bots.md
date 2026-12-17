# Bot များ — terminal, web, Telegram

[Docs index](../README.md) · [English](../en/06-bots.md)

Train ပြီးသား model ကို လူတွေရှေ့ သုံးနည်းနဲ့ တင်လို့ရပါတယ်။ Text (GPT)
model တွေက မေးခွန်းဖြေပြီး tabular (MLP) model တွေက feature တန်ဖိုးတွေကနေ
predict လုပ်ပေးပါတယ်။ သုံးခုစလုံး `.bin`, `.json`, `.gguf` model တွေ
ဖွင့်လို့ရပါတယ်။

## Terminal bot

```sh
mm-ai-train bot --model my-model.json     # MLP: feature တစ်ခုချင်း နာမည်နဲ့ မေးပါတယ်
mm-ai-train chat --model qa-model.bin     # GPT: မေး/ဖြေ loop
```

Network မလို၊ API မလိုပါဘူး။ `quit`/`exit` (သို့မဟုတ် EOF) ဆို ထွက်ပါတယ်။
`chat` မှာ `--tokens`, `--temperature`, `--top-k`, `--seed` ရပါတယ် —
[Text model များ](03-text-gpt.md) ကို ကြည့်ပါ။

## Web chat server

```sh
mm-ai-train serve --model qa-model.gguf --port 8080
# http://127.0.0.1:8080 ကို ဖွင့်ပါ
```

`serve` က ကိုယ်တိုင်ရေးထားတဲ့ HTTP/1.1 server ပါ (std `TcpListener`, web
framework မသုံးပါ)။ သူ့ဘာသာ ပြည့်စုံတဲ့ chat page (မြန်မာ + English,
ဖုန်းမှာ အဆင်ပြေ, light/dark) နဲ့ JSON API အသေးလေး ပေးပါတယ်။

| Route | Body | ဘာအတွက် |
|---|---|---|
| `GET /api/info` | — | model အမျိုးအစား/နာမည်, class/feature/output များ |
| `POST /api/chat` | `{"message": "..."}` | text model များ |
| `POST /api/predict` | `{"features": [..]}` | MLP model များ |

Image (CNN) model တွေက page နဲ့ `/api/info` ပဲ ပေးပါတယ်။ Chat/predict
ဆို error ရှင်းရှင်း ပြန်ပေးပါတယ်။ Option များ — `--host` (default
`127.0.0.1`) နဲ့ `--port` (default 8080)။

**လုံခြုံရေး** — default bind က localhost ပဲ ဖြစ်ပါတယ်။ `--host 0.0.0.0`
ဆို **auth မရှိ, TLS မရှိ** ဘဲ network ပေါ် ပွင့်သွားပါတယ် — public
သုံးမယ်ဆို ရှေ့မှာ reverse proxy ခံပါ။

## Telegram bot

```sh
TELEGRAM_BOT_TOKEN=123:abc mm-ai-train telegram --model qa-model.gguf
```

@BotFather ဆီမှာ bot ဆောက်ပြီး token ယူပါ။ ပြီးရင် `TELEGRAM_BOT_TOKEN`
environment variable နဲ့ ပေးပါ (shell history ထဲ မဝင်လို့ ဒါကို ပို
အကြံပြုပါတယ်) သို့မဟုတ် `--token` နဲ့ ပေးပါ။ Token ကို ဘယ်တော့မှ log
မထုတ်ပါဘူး။ Bot က Telegram Bot API ကို long-poll လုပ်ပါတယ်။ Std Rust
မှာ TLS client မပါလို့ HTTPS ကို system `curl` ကနေ သွားပါတယ် — `curl`
install လုပ်ထားဖို့ လိုပါတယ်။ `/start` နဲ့ `/help` ရပါတယ်။ Text model
တွေက မေးခွန်းဖြေပြီး MLP model တွေက comma ခြားထားတဲ့ feature တန်ဖိုးတွေကနေ
predict လုပ်ပေးပါတယ်။ `--api-base <URL>` က အခြား Bot API endpoint ကို
ညွှန်ဖို့ပါ (အဓိကအားဖြင့် test လုပ်ဖို့)။

ဒီ project မှာ network သုံးတဲ့ တစ်ခုတည်းသော နေရာကို သတိပြုပါ — training
နဲ့ prediction က လုံးဝ offline ဖြစ်ပေမယ့် Telegram bot ကတော့ သဘောသဘာဝအရ
Telegram server တွေနဲ့ စကားပြောရပြီး user တွေရဲ့ message တွေက အဲ့ဒီကနေ
ဖြတ်သွားပါတယ်။
