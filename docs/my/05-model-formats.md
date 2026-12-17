# Model format များ — GGUF, quantization, ONNX

[Docs index](../README.md) · [English](../en/05-model-formats.md)

Model file တိုင်းက သူ့ဘာသာ ပြည့်စုံပါတယ် — weights + architecture +
feature နာမည်များ + normalization stat များ + output spec (class /
output နာမည်များ)၊ text model ဆိုရင် tokenizer ပါ ပါပါတယ်။ Format ကို
train လုပ်ချိန်မှာ `--out` extension နဲ့ ရွေးပြီး `export` က format
အချင်းချင်း ပြောင်းပေးပါတယ်။

```sh
mm-ai-train export --model my-model.bin --out my-model.json
mm-ai-train export --model qa-model.bin --out qa-model.gguf
mm-ai-train export --model model.bin    --out model.onnx
```

| Extension | Format | မှတ်ချက် |
|---|---|---|
| `.bin` (သို့မဟုတ် အခြား) | ကိုယ်ပိုင် binary | ကျစ်လစ်ပြီး platform မရွေး little-endian; MLP checkpoint မှာ resume state ပါပါတယ် |
| `.json` | လူဖတ်လို့ရတဲ့ JSON | weights + metadata; Flutter app export လုပ်တဲ့ format အတူတူပဲမို့ model တွေ app ↔ CLI ကူးလို့ရပါတယ် |
| `.gguf` | GGUF v3 container | အောက်ကြည့်ပါ; Q8_0/Q4_0 quantization ရွေးလို့ရပါတယ် |
| `.onnx` | ONNX graph | MLP ပဲ ရပါတယ်၊ export ပဲ ရပါတယ် (ဒီ engine က ONNX ပြန်မဖတ်ပါဘူး) |

`predict`, `inspect`, `bot`, `chat`, `serve`, `telegram` တို့က `.bin`,
`.json`, `.gguf` ကို အလဲအလှယ် ဖွင့်လို့ရပါတယ်။

## GGUF

Writer/reader က ကိုယ်တိုင်ရေးထားတဲ့ std-only GGUF v3 implementation ပါ —
header, typed metadata (`general.architecture`, `general.name`,
`mmte-gpt.context_length` / `embedding_length` / `block_count` /
`attention.head_count`, `tokenizer.ggml.merges`, class/feature နာမည်များ,
standardization stat များ), tensor info များ, 32-byte alignment, tensor
data တို့ ပါပါတယ်။ Round-trip လုပ်ရင် prediction/အဖြေ အတူတူ ပြန်ရပါတယ်
(test လုပ်ထားပါတယ်)။

**ကန့်သတ်ချက် ရှင်းရှင်း ပြောပါရစေ** — GGUF က container format ပါ။
ကျွန်တော်တို့ architecture က custom (`mmte-mlp` / `mmte-gpt` / `mmte-cnn`)
ဖြစ်လို့ llama.cpp နဲ့ အခြား GGUF runner တွေက ဒီ file တွေကို run လို့
**မရပါဘူး** — ဒီ engine ကပဲ ဖတ်/ရေးနိုင်ပါတယ်။ llama.cpp နဲ့
ကိုက်တယ်လို့ မပြောပါဘူး။

## Quantization — Q8_0 နှင့် Q4_0

```sh
mm-ai-train export --model qa-model.bin --out qa-model-q8.gguf --quantize q8_0
mm-ai-train export --model qa-model.bin --out qa-model-q4.gguf --quantize q4_0
```

- `q8_0` က တကယ့် GGUF Q8_0 block တွေ ရေးပါတယ် (တန်ဖိုး ၃၂ ခု, f16
  scale + i8 quant) — weight တွေ ~3.8× သေးသွားပြီး accuracy အနည်းငယ်
  ကျပါတယ်။ File သေးချင်ရင် ဒါက ပိုစိတ်ချရတဲ့ ရွေးချယ်မှုပါ။
- `q4_0` က Q4_0 block တွေ ရေးပါတယ် (f16 scale + packed 4-bit nibble) —
  ပိုသေးပြီး ပိုပျက်ပါတယ်။
- `f32` (default) က precision အပြည့် ထားပါတယ်။

Quantization က `.gguf` output လိုပါတယ်။ ဒီ engine က quantized file တွေကို
ပွင့်လင်းစွာ ပြန်ဖတ်နိုင်ပါတယ် — `chat --model qa-model-q8.gguf` တန်း
အလုပ်လုပ်ပါတယ်။ Quantized file ကို မဖြန့်ခင် ကိုယ့် model မှာ အရင်
စစ်ပါ — `predict`/`chat` အဖြေတွေကို f32 မူရင်းနဲ့ နှိုင်းယှဉ်ကြည့်ပါ။

## ONNX export (MLP)

```sh
mm-ai-train export --model model.bin --out model.onnx
mm-ai-train export --model model.bin --out model.onnx --softmax true
```

ကိုယ်တိုင်ရေးထားတဲ့ protobuf writer က စံ ONNX graph ထုတ်ပေးပါတယ်
(ir 7, opset 13, `Gemm` + activation node များ; `--softmax true` ဆို
classification probability အတွက် `Softmax` ထပ်ပါပြီး default output က
raw logits/regression တန်ဖိုးတွေပါ)။ `.onnx` extension အစား
`--format onnx` လည်း ရပါတယ်။

Graph ကို မကျွေးခင် သိထားရမယ့် အချက် နှစ်ခု —

- Input က **training အစဉ်အတိုင်း raw feature vector** ပါ — feature
  normalization နဲ့ နာမည်တွေ graph ထဲမှာ **မပါပါဘူး**။ Model ရဲ့ mean/std
  ကို ကိုယ်တိုင် အရင် အသုံးချပါ (`inspect` မှာ ကြည့်ပါ)။
- MLP ပဲ ရပါတယ် (GPT/CNN မရပါ)၊ f32 ပဲ ရပါတယ်၊ `--quantize` မသက်ဆိုင်ပါ။
  Export ကို ကိုယ်ပိုင် reader နဲ့ graph ပြန်ဖတ်ပြီး `predict` output တွေနဲ့
  တိုက်စစ် အတည်ပြုထားပါတယ်။ CI မှာ onnxruntime နဲ့တော့ မစစ်ရသေးပါဘူး။
