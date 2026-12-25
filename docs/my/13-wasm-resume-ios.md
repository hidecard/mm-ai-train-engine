# WASM demo, text resume, tied embeddings, iOS (v1.4)

Engine 1.4.0 · App 1.11.0။

## llama.cpp စစ်ဆေးမှုက အခု required CI gate ဖြစ်ပါပြီ

`llama-cpp-verify` job က llama.cpp (master, CPU) ကို build လုပ်ပြီး
ဒီ engine နဲ့ train ထားတဲ့ tiny `--arch llama` GGUF ကို တကယ့်
`llama-cli` မှာ run ပါတယ်။ v1.3 tree မှာ ပထမဆုံး အောင်မြင်ခဲ့ပြီး
(CI run #102) v1.4 ကစပြီး `continue-on-error` မရှိပါ။ ကန့်သတ်ချက်များ
[09-llama-gguf.md](09-llama-gguf.md) မှာ ကျန်ပါတယ် — tiny model များ၊
tokenizer chunking၊ foreign llama GGUF import ငြင်းခြင်း။

## Browser WASM demo (`web/`)

`web/index.html` က static page ပါ (CDN မရှိ၊ upload မရှိ) — engine ကို
`wasm32-unknown-unknown` အဖြစ် compile လုပ်ပြီး ကိုယ်တိုင်ရေး JS glue
(`src/wasm.rs`, wasm-bindgen မရှိ) နဲ့ load လုပ်ပါတယ်:

- CSV paste လုပ်ပြီး (header row၊ နောက်ဆုံး column = label/target)
  tab ထဲမှာပဲ tiny MLP train၊ loss + prediction ကြည့်လို့ရပါတယ်။
- Text paste လုပ်ပြီး tiny GPT train (d_model 32, 2 layers,
  context 32)၊ prompt ကနေ generate လုပ်လို့ရပါတယ်။

Build + serve:

```sh
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128,+bulk-memory" \
  cargo build --target wasm32-unknown-unknown --release --lib
cp target/wasm32-unknown-unknown/release/mm_ai_train_engine.wasm web/
python3 -m http.server -d web 8000
```

ရိုးသားတဲ့ ကန့်သတ်ချက်များ: cap တွေကို error နဲ့ enforce လုပ်ပါတယ်
(CSV ≤256 KB / 5,000 rows / 32 features; text ≤64 KB)၊ training က
synchronous ဖြစ်လို့ tab ကို block လုပ်ပါတယ်၊ accuracy က training
row တွေပေါ်မှာပါ (held-out split မရှိ)၊ GPT က စာကြောင်းတွေကို
အလွတ်ကျက်တာပါ — chatbot မဟုတ်ပါ၊ reload လုပ်ရင် ပျောက်ပါတယ်၊
Node မှာ စစ်ဆေးထားပြီး တကယ့် browser မှာ မစမ်းရသေးပါ။ CI က wasm
build + size/export စစ်ပါတယ် (`wasm` job)။

## GPT / llama training resume

```sh
mm-ai-train train-text --data qa.jsonl --epochs 10 --out qa.bin \
    --checkpoint-out qa.ckpt
mm-ai-train train-text --data qa.jsonl --epochs 10 --out qa.bin \
    --resume qa.ckpt        # နောက်ထပ် 10 epoch
```

Checkpoint (ကိုယ်ပိုင် `MMTC` format; GGUF က resume state မသယ်နိုင်ပါ)
မှာ params၊ tokenizer merges၊ AdamW state၊ RNG state၊ epoch၊
schedule၊ shuffle order ပါပါတယ်။ Resume က **bit-exact** ပါ — test
တွေက GPT ရော llama ရော သက်သေပြထားပါတယ်။ Data တူတူလိုပါတယ်၊
arch/config က checkpoint ကနေ လာပြီး ဆန့်ကျင်တဲ့ flag တွေက error
ပေးပါတယ်။ Epoch boundary မှာပဲ ရပါတယ်။

## Tied embeddings

```sh
mm-ai-train train-text --data qa.jsonl --tied-embeddings --out qa.bin
mm-ai-train train-text --arch llama --data qa.jsonl \
    --tied-embeddings --out qa-llama.gguf
```

Token embedding နဲ့ output head ကို မျှသုံးပါတယ် — parameter
`d_model × vocab` အတိအကျ နည်းသွားပါတယ်။ Default ပိတ်ထားပါတယ်။
Llama GGUF export က `output.weight` ကို ချန်ထားပါတယ် (llama.cpp က
`token_embd.weight` ပြန်သုံးပါတယ်)။

## Bot forecast predict (app)

Bot page မှာ forecast model နဲ့ predict လုပ်လို့ရပါပြီ — `mmte-forecast`
GGUF ရွေးပါ (သို့ Train → Forecast → "Use in Bot"၊ library ကနေ)၊
recent value တွေကို comma ခြားပြီး paste လုပ်ပါ၊ horizon value
တွေကို နံပါတ်တပ် list အဖြစ် ရပါမယ်။ FFI
`mmte_predict_forecast_json` သုံးပါတယ်။ Dart အတု math မရှိပါ —
Rust engine မရှိရင် မြန်မာ+English နဲ့ ရိုးသားစွာ ပြောပါတယ်။
တကယ့် phone စစ်ဆေးမှု လိုနေသေးပါတယ်။

## iOS scaffold (ရိုးသားတဲ့ အခြေအနေ)

`app/ios/` ရှိလာပါပြီ (Flutter-generated, bundle id
`com.hidecard.mm_ai_train_engine_app`, iOS 13)၊ CI မှာ `ios` job
(`flutter build ios --no-codesign`, ပထမဆုံး အောင်တဲ့အထိ
`continue-on-error`) ပါပါတယ်။ **မစစ်ဆေးရသေးပါ** — iOS
device/simulator run မရှိသေး၊ default Flutter icon၊ signing/App
Store မရှိ၊ Rust FFI library ကို iOS အတွက် bundle မလုပ်ရသေးပါ။
iOS release ရပြီလို့ မပြောပါနဲ့။

## ONNX validation CI

CI မှာ `onnx-verify` job ပါပါတယ် (ပထမဆုံး အောင်တဲ့အထိ
`continue-on-error`) — MLP ကို ONNX export လုပ်ပြီး Python `onnx`
checker + `onnxruntime` inference နဲ့ output shape၊ finite value၊
softmax sum ≈ 1 စစ်ပါတယ်။ Shape/finite စစ်ဆေးမှုပဲ ဖြစ်ပါတယ် —
feature normalization က graph ထဲ မပါပါ။
