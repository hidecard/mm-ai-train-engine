# Rust API နှင့် FFI

[Docs index](../README.md) · [English](../en/08-rust-api-ffi.md)

Engine က အရင်ဆုံး Rust library ဖြစ်ပြီး CLI နဲ့ Flutter app က သူ့အပေါ်မှာ
ဆောက်ထားတာပါ။ External crate လုံးဝ မပါလို့ project ထဲ ထည့်လိုက်ရင်
အခြားဘာမှ ပါမလာပါဘူး။

## Rust library အနေနဲ့ သုံးရန်

```toml
[dependencies]
mm-ai-train-engine = { path = "../mm-ai-train-engine" }
```

MLP ကို တိုက်ရိုက် train ပါ (ဒါက crate ကိုယ်ပိုင် doc example, XOR ပါ)။

```rust
use mm_ai_train_engine::data::{DataLoader, Dataset};
use mm_ai_train_engine::nn::{Activation, Mlp};
use mm_ai_train_engine::optim::AdamW;
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::train::train_epoch_regression;

let dataset = Dataset::regression(
    vec![vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0], vec![1.0, 1.0]],
    vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]],
)
.unwrap();
let mut loader = DataLoader::new(dataset, 4, false, 42).unwrap();
let mut model = Mlp::new(&[2, 16, 1], Activation::Tanh, &mut Rng::new(42)).unwrap();
let mut optimizer = AdamW::new(0.05);

let mut loss = f64::MAX;
for _ in 0..300 {
    loss = train_epoch_regression(&mut model, &mut loader, &mut optimizer).unwrap();
}
assert!(loss < 0.05);
```

Error တွေက value တွေပါ — ကျရှုံးနိုင်တဲ့ operation တွေက input မှားရင် panic
မဖြစ်ဘဲ ရှင်းပြချက်ပါတဲ့ `error::Error` နဲ့ `error::Result` ပြန်ပေးပါတယ်။
RNG က deterministic ပါ — seed တူရင် run တူပါတယ်။

## Module မြေပုံ

| Module | ဘာလုပ်သလဲ |
|---|---|
| `tape` | Tensor core + reverse-mode autodiff (arena tape, backprop sweep): bias-row broadcasting ပါတဲ့ add/sub, mul, matmul, transpose, relu/tanh/sigmoid/gelu, sum/mean, scale, MSE, softmax cross-entropy, embedding, layer norm, row softmax, column slice/concat, conv2d, max-pool, reshape |
| `nn` | `Param`, `Linear` (`y = x@W + b`), `Mlp` builder, He/Xavier init |
| `tokenizer` | ကိုယ့် text နဲ့ train တဲ့ byte-level BPE (UTF-8 အားလုံး, `<eos>` special token) |
| `gpt` | Tiny GPT: causal multi-head attention, pre-LN, GELU MLP, AdamW training, temperature/top-k ပါတဲ့ KV-cache generation |
| `cnn` | Small CNN: conv3x3 → relu → maxpool ×2 + linear head |
| `image` / `png` / `jpeg` | Image loading နဲ့ ကိုယ်ပိုင် decoder များ (PNG filter/Adam7; JPEG baseline + progressive; EXIF orientation) |
| `optim` | Momentum ပါတဲ့ SGD, AdamW |
| `data` | `Dataset` + `DataLoader` (mini-batch, seeded shuffle) |
| `formats` | CSV + JSONL loader များ, ကိုယ်ပိုင် std-only parser များ |
| `sqlite` | SQLite database reader (b-tree, record, overflow page များ) |
| `inflate` / `pdf` | DEFLATE/zlib decoder; PDF text extraction |
| `checkpoint` | Metadata ပါတဲ့ binary + JSON model file များ, စစ်ဆေးပြီး load လုပ်ခြင်း |
| `gguf` | GGUF v3 container ဖတ်/ရေး, Q8_0/Q4_0 quantization (custom `mmte-*` architecture များ) |
| `onnx` | MLP အတွက် ONNX export (ကိုယ်ပိုင် protobuf writer/reader, ir 7, opset 13) |
| `schedule` | LR schedule များ (cosine/warmup/step), gradient clipping, early stopping |
| `serve` / `telegram` | Web chat server (ကိုယ်ပိုင် HTTP/1.1); system curl ကနေ Telegram bot |
| `diag` | `doctor` self-check များ + `bench` speed တိုင်းတာမှုများ |
| `ffi` | အခြား program တွေထဲ ထည့်ဖို့ C ABI (`mmte_*`) |
| `rng` | Deterministic xorshift64* RNG |

## C ABI (FFI)

Library က `rlib`, `cdylib`, `staticlib` အဖြစ် build ဖြစ်ပါတယ်
(`libmm_ai_train_engine.so` / `.dylib` / `.dll`)။ Flutter app က ဒီ ABI ကို
`dart:ffi` ကနေ သုံးပြီး C-ABI သုံးတဲ့ ဘယ် program မဆို အတူတူ လုပ်လို့ရပါတယ်။

| Function | အသုံးပြုပုံ |
|---|---|
| `mmte_version()` | engine version string, ဥပမာ `"1.0.0"` |
| `mmte_last_error()` | ဒီ thread ပေါ်က နောက်ဆုံး error message |
| `mmte_predict_json(model_json, input_json)` | MLP prediction, JSON ဝင်/ထွက် |
| `mmte_model_info_json(model_bytes, model_len)` | model metadata ကို JSON အဖြစ် |
| `mmte_chat_json(model_bytes, model_len, ...)` | text-model chat အဖြေ, JSON ထွက် |
| `mmte_train_text_json(input_json)` | Q&A/text ကနေ tiny GPT train, JSON ဝင်/ထွက် |
| `mmte_export_gguf(model_json, out_len)` | model JSON → GGUF bytes |
| `mmte_free_string(ptr)` / `mmte_free_bytes(ptr, len)` | caller ပိုင် result တွေ free လုပ်ရန် |

Ownership စည်းမျဉ်းများ (`src/ffi.rs` ထိပ်မှာလည်း မှတ်တမ်းတင်ထားပါတယ်) —

- `mmte_version` နဲ့ `mmte_last_error` က library ပိုင် pointer တွေ
  ပြန်ပေးပါတယ် — free **မလုပ်ပါနဲ့**။ `mmte_last_error` pointer က ဒီ
  thread ပေါ်မှာ နောက် `mmte_*` call မလုပ်ခင်အထိ အကျုံးဝင်ပါတယ်။
- JSON function တွေက caller ပိုင် heap-allocated C string တွေ ပြန်ပေးပါတယ်။
  တစ်ခုချင်းကို `mmte_free_string` နဲ့ တစ်ကြိမ်တိတိ free လုပ်ပါ။
- `mmte_export_gguf` က caller ပိုင် heap byte buffer ပြန်ပေးပါတယ်။
  `out_len` ကနေ သိရတဲ့ length ကို ပြန်ပေးပြီး `mmte_free_bytes` နဲ့
  တစ်ကြိမ်တိတိ free လုပ်ပါ။
- Input string နဲ့ model byte buffer တွေက call လုပ်နေစဉ်အတွင်းပဲ
  ငှားသုံးတာပါ။
- Function တိုင်းက null-safe နဲ့ panic-safe (`catch_unwind`) ပါ — input
  မှားရင် `{"error": "..."}` JSON string (သို့မဟုတ် `mmte_export_gguf` က
  null) ရပြီး `mmte_last_error` သတ်မှတ်ပေးပါတယ် — FFI boundary ကျော်ပြီး
  ဘယ်တော့မှ crash မဖြစ်ပါဘူး။
