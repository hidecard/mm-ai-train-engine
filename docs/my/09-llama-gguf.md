# llama.cpp GGUF — llama architecture training mode နှင့် conversion ကန့်သတ်ချက်များ

[Docs index](../README.md) · [English](../en/09-llama-gguf.md) ·
[Model format များ](05-model-formats.md)

## အသစ် — llama architecture model ကို train ပါ (`--arch llama`)

`train-text` မှာ ဒုတိယ text architecture တစ်ခု train လို့ ရလာပါပြီ။
ပထမဆုံး training step ကတည်းက llama ပုံစံဖြစ်ပါတယ် — RMSNorm
(weight သာ၊ bias မရှိ)၊ Q/K ပေါ် RoPE position rotation၊ SwiGLU
feed-forward၊ ဘယ်နေရာမှာမှ bias မရှိ၊ ရွေးချယ်နိုင်တဲ့
grouped-query attention ပါဝင်ပြီး `general.architecture = "llama"`
GGUF အဖြစ် တိုက်ရိုက် သိမ်းပေးပါတယ်။ အဲဒါက llama.cpp run တဲ့
format ပါ။ ဒါဟာ အောက်က spike roadmap ရဲ့ "Option A" ကို သီးခြား
architecture အဖြစ် အကောင်အထည်ဖော်ထားတာ ဖြစ်ပြီး default
`--arch mmte` tiny GPT က မပြောင်းလဲပါ။

```sh
# Train (llama model က GGUF-native ဖြစ်လို့ --out က .gguf နဲ့ ဆုံးရပါမယ်)
mm-ai-train train-text --arch llama --data examples/qa.jsonl \
    --epochs 60 --out qa-llama.gguf

# ဒီ engine နဲ့ mmte text model လိုပဲ သုံးပါ
mm-ai-train generate --model qa-llama.gguf --prompt "Question: Hello? Answer:" --temperature 0
mm-ai-train chat --model qa-llama.gguf
mm-ai-train inspect --model qa-llama.gguf
mm-ai-train serve --model qa-llama.gguf --port 8080

# ရွေးချယ်နိုင်သည် — llama.cpp အတွက် ပိုသေးတဲ့ quantized file
mm-ai-train export --model qa-llama.gguf --out qa-llama-q8.gguf --quantize q8_0

# llama.cpp မှာ run ပါ (llama.cpp ကို အရင် build ပါ။ Binary နာမည်က
# build အပေါ် မူတည်ပြီး llama-cli သို့မဟုတ် ./build/bin/llama-cli ဖြစ်နိုင်ပါတယ်)
llama-cli -m qa-llama.gguf -p "Question: Hello? Answer:" --temp 0 -n 64 --no-warmup
```

Llama အတွက်သာ option များ (`--arch llama` မပါဘဲ သုံးရင် error
ဖြစ်ပါတယ် — ဘာမှ တိတ်တဆိတ် လျစ်လျူရှုမထားပါ) — `--ffn-dim`
(SwiGLU hidden အကျယ်၊ default က `8 × d-model / 3` ကို 8 ရဲ့
ဆတိုးကိန်းအထိ အပေါ်ဘက် round လုပ်ထားတာ)၊ `--kv-heads`
(grouped-query attention အတွက် key/value head များ၊ default က
`--heads` နဲ့ တူညီ)၊ `--rope-theta` (default `10000`)၊
`--rms-eps` (default `0.00001`)။ Shared option အားလုံး (`--data`၊
`--epochs`၊ `--layers`၊ `--heads`၊ `--d-model`၊ `--context`၊
`--vocab`၊ `--lr`၊ `--seed`၊ `--mask-prompt`၊ schedule များ၊
`--config`) က architecture နှစ်ခုလုံးအတွက် အတူတူ အလုပ်လုပ်ပြီး
`arch = llama` ကို `[train-text]` config-file section ထဲမှာလည်း
သတ်မှတ်နိုင်ပါတယ်။ Flutter app ရဲ့ Train → Text Q&A page မှာလည်း
MMTE GPT / Llama GGUF toggle အဖြစ် ရွေးချယ်မှုတူတူ ပါပြီး MMTE က
default ဖြစ်ပါတယ်။

Llama architecture အတွက် model-file စည်းမျဉ်းများ —

- Checkpoint က `.gguf` file ကိုယ်တိုင်ပါ။ `.bin`/`.json` အမွှာ
  မရှိပါ — `train-text --arch llama --out model.bin` နဲ့
  `export --model qa-llama.gguf --out model.bin` က ရှင်းလင်းတဲ့
  error တွေ ဖြစ်ပါတယ်။ `.gguf` file အချင်းချင်း `export`
  (`--quantize q8_0|q4_0` အပါအဝင်) ရပြီး llama model အတွက်
  `--format gguf-llama` က အောင်မြင်ပါတယ်။
- ဒီ engine က ကိုယ်ပိုင် tiny llama GGUF တွေကို
  `generate`/`chat`/`serve`/`inspect`/`export`၊ Telegram bot နဲ့
  app ထဲမှာ load လုပ်ပါတယ်။ တခြားသူရဲ့ llama GGUF တွေကို
  (ဥပမာ တကယ့် Llama download) load **မလုပ်ပါ** — အဲဒါတွေက
  tokenizer မတူဘဲ dimension အများကြီး ပိုကြီးပါတယ်။ ဒီမှာ load
  လုပ်ဖို့ ကြိုးစားရင် llama.cpp ကို သုံးဖို့ ညွှန်ပြတဲ့ ရှင်းလင်းတဲ့
  error ရပါမယ်။
- Llama model က အသစ် train ရမှာ ဖြစ်ပါတယ်။ ရှိပြီးသား
  `mmte-gpt` model ကို llama အဖြစ် ပြောင်းလို့ မရသေးပါ (အောက်က
  ရလဒ်ကို ကြည့်ပါ)။ Data တူတူကို `--arch llama` နဲ့ ပြန် train
  တာက နည်းလမ်းပါ။

### Tokenizer mapping

Training က mmte architecture နဲ့ byte-level BPE တူတူပဲ သုံးပါတယ်
(id 0–255 က raw byte များ၊ 256 က `<eos>`၊ 257+ က သင်ယူထားတဲ့
merge များ။ BOS token မရှိဘဲ generation က `<eos>` မှာ ရပ်ပါတယ်)။
GGUF ထဲမှာတော့ llama.cpp က `llama` architecture ဘေးမှာ
မျှော်လင့်တဲ့ GPT-2 ပုံစံ BPE tokenizer အဖြစ် ရေးထားပါတယ် —

| GGUF key | တန်ဖိုး |
|---|---|
| `tokenizer.ggml.model` | `"gpt2"` |
| `tokenizer.ggml.pre` | `"gpt-2"` |
| `tokenizer.ggml.tokens` | id တစ်ခုချင်းအတွက် string တစ်ခု၊ GPT-2 byte-to-unicode alphabet နဲ့ (မြန်မာအက္ခရာတစ်ဝက်လို valid UTF-8 မဟုတ်တဲ့ merge အပိုင်းအစတွေ မပျောက်အောင်) |
| `tokenizer.ggml.merges` | rank အစဉ်လိုက် `"A B"` merge pair များ၊ alphabet တူတူ |
| `tokenizer.ggml.token_type` | i32 array — `1` normal၊ `<eos>` အတွက် `3` control |
| `tokenizer.ggml.eos_token_id` / `unknown_token_id` | `256` (byte BPE မှာ unknown token မရှိပါ) |
| `tokenizer.ggml.bos_token_id` | `256` (BOS မရှိပါ။ key က `<eos>` ကို ညွှန်ထားပါတယ်) |
| `tokenizer.ggml.add_bos_token` / `add_eos_token` | `false` / `false` — ဒီ engine က prompt encode လုပ်ပုံနဲ့ ကိုက်ညီအောင် |

ရိုးသားတဲ့ မကိုက်ညီမှုတစ်ခု ကျန်နေပါတယ် — training က စာသားကို
ရှေ့ whitespace + whitespace မဟုတ်တဲ့ chunk တွေ (32-byte cap) အဖြစ်
pre-tokenize လုပ်ပြီး llama.cpp ရဲ့ `"gpt-2"` pre-tokenizer ကတော့
သူ့ regex နဲ့ punctuation နဲ့ contraction တွေကို ခွဲပါတယ် (ဥပမာ
`hello,world` က training မှာ chunk တစ်ခုဖြစ်ပေမဲ့ GPT-2 regex
အောက်မှာတော့ အပိုင်း သုံးခု ဖြစ်ပါတယ်)။ စကားလုံးအလွတ်နဲ့ space
တွေအတွက်တော့ နှစ်ခု သဘောတူပေမဲ့ input တချို့အတွက် llama.cpp က
training တုန်းက သုံးခဲ့တာနဲ့ မတူတဲ့ token id တွေ model ကို
ပေးနိုင်ပါတယ်။ တကယ့် llama.cpp build နဲ့ တိုင်းတာပြီးတဲ့အထိ
llama.cpp ထဲက punctuation များတဲ့ prompt တွေကို အနီးစပ်ဆုံးလို့
သတ်မှတ်ပါ။

### ရိုးသားတဲ့ အခြေအနေ — llama.cpp မှာ စစ်ဆေးမထားသေးပါ

Llama mode က အသစ်ဖြစ်ပြီး စမ်းသပ်ဆဲ (experimental) ဖြစ်ပါတယ်။
GGUF layout က အောက်က ဇယားတွေထဲက မှတ်တမ်းတင်ထားတဲ့ `llama`
architecture convention တွေကို လိုက်နာပြီး ဒီ engine က ကိုယ်ပိုင်
llama file တွေကို round-trip လုပ်နိုင်ပါတယ် (train →
generate/chat/serve/inspect/export၊ quantized export အပါအဝင်)။
ဒါပေမဲ့ **ဒီ mode က file တစ်ခုမှ တကယ့် llama.cpp binary ထဲ
ဖြတ်သန်း မrun ရသေးပါ** — အဲဒီ စစ်ဆေးမှု (greedy continuation က
ဒီ engine နဲ့ token တစ်ခုချင်း ကိုက်ညီမှု၊ အောက်က "စစ်ဆေးနည်း"
ကို ကြည့်ပါ) က ကျန်နေသေးလို့ "llama.cpp က run နိုင်ပါတယ်" ဆိုတာက
layout ကိုက်ညီတဲ့ ဒီဇိုင်းရည်မှန်းချက်ဖြစ်ပြီး စမ်းသပ်ပြီးသား
ကြေညာချက် မဟုတ်ပါ။ llama.cpp က file တစ်ခုကို ငြင်းပယ်ရင်
ဒါမှမဟုတ် မတူညီစွာ ဖြေရင် llama.cpp version နဲ့ command အတိအကျ
ပါတဲ့ bug report ကို လိုချင်ပါတယ်။

ဒီ section အောက်က အရာအားလုံးက မူရင်း spike မှတ်တမ်းပါ —
default `mmte-gpt` architecture ကို ဘာကြောင့် ပြောင်းလို့ မရလဲ၊
llama mode ကို တည်ဆောက်ခဲ့တဲ့ metadata/tensor လိုအပ်ချက် အတိအကျနဲ့
စစ်ဆေးမှု လုပ်ထုံးလုပ်နည်း ဖြစ်ပါတယ်။

## `mmte-gpt` model များအတွက် ရလဒ် (အရင်ဆုံး ဒါကို ဖတ်ပါ)

**Default `--arch mmte` နဲ့ train ထားတဲ့ model ကို llama.cpp ရဲ့
`llama` architecture GGUF အဖြစ် ဆုံးရှုံးမှုမရှိ (lossless) ပြောင်းလို့
မရပါ။ ရသယောင် ဟန်ဆောင်ထားတဲ့ export ကိုလည်း မထုတ်ပေးထားပါ။**
အစား `--arch llama` နဲ့ train ပါ (အပေါ်မှာ ကြည့်ပါ)။

ကျွန်တော်တို့ရဲ့ `.gguf` file တွေဟာ GGUF v3 container အစစ်တွေ
ဖြစ်ပါတယ် (header၊ type ပါတဲ့ metadata၊ tensor info များ၊ 32-byte
alignment၊ F32/Q8_0/Q4_0 tensor data — llama.cpp ဖတ်တဲ့ container
အတိုင်းပါပဲ)။ ဒါပေမဲ့ အထဲမှာ ပါတဲ့ architecture ကတော့ ကျွန်တော်တို့
ကိုယ်ပိုင် `mmte-gpt` ဖြစ်ပါတယ်။ llama.cpp က unknown-architecture
error နဲ့ ငြင်းပယ်မှာဖြစ်ပြီး အဲဒါက ရိုးသားတဲ့ ရလဒ်ပါ။ လွယ်ကူတဲ့
ဖြတ်လမ်းဖြစ်တဲ့ — tensor နာမည်တွေကို llama နာမည်ပြောင်းပြီး
`general.architecture = "llama"` လို့ သတ်မှတ်လိုက်တာက — llama.cpp မှာ
*load လို့ရပြီး* train ထားတဲ့ function နဲ့ **မတူတဲ့ function** ကို
တွက်ချက်မယ့် file ကို ထုတ်ပေးလိုက်မှာ ဖြစ်ပါတယ်။ Architecture
နှစ်ခုကြားမှာ tensor shape တချို့ တိုက်ဆိုင်နေတာက အဲဒီဖြတ်လမ်းကို
အန္တရာယ်ရှိစေတာပါ — ဘာမှ crash ဖြစ်မှာ မဟုတ်ဘဲ output က အဓိပ္ပာယ်
မရှိတာတွေ ထွက်လာမှာပါ။ အဲဒီလို file ကို မထုတ်ပေးပါ။

ဒီ spike က ထုတ်ပေးလိုက်တာတွေကတော့ —

- `gguf::llama_compat_report(&model)` — model တစ်ခုချင်းအတွက်
  ဘာတွေ အတိအကျ ကူးလို့ရပြီး ဘာတွေက ပြောင်းလဲမှုကို တားဆီးနေလဲ
  ဆိုတာကို တိုင်းတာထားတဲ့ report (position table shape၊ train ပြီး
  bias အကြီးဆုံးတန်ဖိုးများ၊ merge အရေအတွက် စတဲ့ သင့် model ရဲ့
  တကယ့်တန်ဖိုးများနဲ့)။
- `gguf::check_llama_exportable(&model)` — နောင်လာမယ့်
  `export --llama` CLI flag က ခေါ်သုံးနိုင်တဲ့ guard ဖြစ်ပြီး
  လှည့်စားတဲ့ file ရေးမယ့်အစား အကြောင်းပြချက်များနဲ့ fail ဖြစ်စေပါတယ်။
- `MetaValue::ArrayI32` — llama.cpp က `tokenizer.ggml.token_type`
  အတွက် မျှော်လင့်တဲ့ GGUF signed-32-bit array type ဖြစ်ပါတယ်
  (အဲဒီ key ကို `uint32` array အဖြစ် ရေးတာက အတူတူ မဟုတ်ပါ)။
  Byte layout ကို `tests/gguf_llama.rs` မှာ GGUF spec နဲ့ တိုက်ဆိုင်
  စစ်ဆေးထားပါတယ်။
- ဒီစာရွက်စာတမ်း — mapping အတိအကျ၊ အပိုင်းတစ်ခုချင်း ဘာကြောင့်
  ပြောင်းလို့ရ/မရလဲ ဆိုတာနှင့် တကယ့် ကိုက်ညီမှုဆီ သွားမယ့် roadmap။

ဒီ spike အတွက် development environment မှာ llama.cpp **install
လုပ်မထားပါ**။ ဒါကြောင့် ဒီမှာပါတဲ့ ဘာကိုမှ တကယ့် llama.cpp binary
နဲ့ စစ်ဆေးပြီးသားလို့ မပြောထားပါ။ အောက်မှာ ဖော်ပြထားတဲ့
လိုအပ်ချက်တွေဟာ မှတ်တမ်းတင်ထားတဲ့ GGUF/llama.cpp convention တွေ
ဖြစ်ပါတယ်။ Roadmap ကို အကောင်အထည်ဖော်တဲ့အခါ pin လုပ်ထားတဲ့
llama.cpp version တစ်ခုနဲ့ ပြန်လည် စစ်ဆေးပါ (architecture
လိုအပ်ချက်တွေက ပြောင်းလဲတတ်ပါတယ်)။

## `llama` architecture GGUF တစ်ခုအတွက် လိုအပ်ချက်များ

### Metadata

| Key | Type | အဓိပ္ပာယ် |
|---|---|---|
| `general.architecture` | string | `"llama"` — llama.cpp ရဲ့ llama graph ကို ရွေးချယ်ပါတယ် |
| `general.name` | string | ပြသမယ့် နာမည် |
| `general.file_type` | u32 | tensor သိမ်းဆည်းမှု type အကျဉ်း (0 = F32 အားလုံး၊ 2 = Q4_0၊ 7 = Q8_0၊ …) |
| `llama.context_length` | u32 | အများဆုံး sequence အလျား |
| `llama.embedding_length` | u32 | model အကျယ် `d` |
| `llama.block_count` | u32 | layer အရေအတွက် |
| `llama.feed_forward_length` | u32 | SwiGLU hidden အကျယ် |
| `llama.attention.head_count` | u32 | query head များ |
| `llama.attention.head_count_kv` | u32 | key/value head များ (≤ query head; GQA) |
| `llama.attention.layer_norm_rms_epsilon` | f32 | RMSNorm epsilon |
| `llama.rope.freq_base` | f32 | RoPE theta (Llama 1/2 အတွက် 10000၊ Llama 3 အတွက် 500000) |
| `llama.rope.dimension_count` | u32 | head တစ်ခုမှာ rotate လုပ်တဲ့ dim များ (များသောအားဖြင့် head_dim) |
| `tokenizer.ggml.model` | string | `"llama"` (SentencePiece) သို့မဟုတ် `"gpt2"` (BPE) |
| `tokenizer.ggml.pre` | string | BPE အတွက် — built-in pre-tokenizer regex ဘယ်ဟာလဲ (`"gpt-2"`၊ `"llama-bpe"`၊ …) |
| `tokenizer.ggml.tokens` | string array | id တစ်ခုချင်းအတွက် token string |
| `tokenizer.ggml.token_type` | **i32 array** | id တစ်ခုချင်းအတွက် — 1 normal၊ 2 unknown၊ 3 control၊ 4 user-defined၊ 5 unused၊ 6 byte |
| `tokenizer.ggml.merges` | string array | rank အစဉ်လိုက် BPE merge `"A B"` များ (BPE အတွက်သာ) |
| `tokenizer.ggml.scores` | f32 array | unigram score များ (SentencePiece အတွက်သာ) |
| `tokenizer.ggml.bos_token_id` / `eos_token_id` | u32 | special token id များ |
| `tokenizer.ggml.add_bos_token` / `add_eos_token` | bool | runner က ထည့်ပေးမလား ဆိုတာ |

ရွေးချယ်နိုင်တာများ — `llama.vocab_size`၊
`llama.attention.key_length` / `value_length` (head_dim override
များ)၊ `llama.rope.scaling.*`၊ `tokenizer.chat_template`
(မပါရင် base model ဖြစ်ပြီး chat format မရှိပါ)။

### Tensor များ (layer `N` တစ်ခုချင်း၊ အကျယ် `d`၊ FFN အကျယ် `f`)

| Tensor | ggml dims `ne` | မှတ်ချက် |
|---|---|---|
| `token_embd.weight` | `[d, vocab]` | token embedding |
| `blk.N.attn_norm.weight` | `[d]` | RMSNorm weight၊ **bias မရှိ** |
| `blk.N.attn_q.weight` | `[d, heads·head_dim]` | bias မရှိ |
| `blk.N.attn_k.weight` | `[d, kv_heads·head_dim]` | bias မရှိ |
| `blk.N.attn_v.weight` | `[d, kv_heads·head_dim]` | bias မရှိ |
| `blk.N.attn_output.weight` | `[heads·head_dim, d]` | bias မရှိ |
| `blk.N.ffn_norm.weight` | `[d]` | RMSNorm weight၊ bias မရှိ |
| `blk.N.ffn_gate.weight` | `[d, f]` | SwiGLU gate |
| `blk.N.ffn_up.weight` | `[d, f]` | SwiGLU up |
| `blk.N.ffn_down.weight` | `[f, d]` | SwiGLU down |
| `output_norm.weight` | `[d]` | နောက်ဆုံး RMSNorm၊ bias မရှိ |
| `output.weight` | `[d, vocab]` | LM head; **ရွေးချယ်နိုင်သည်** — မပါရင် llama.cpp က `token_embd.weight` ကို ပြန်သုံးပါတယ် (tied embedding) |

ဒီ architecture မှာ position-embedding tensor မရှိသလို bias tensor
လည်း ဘယ်နေရာမှာမှ မရှိပါ။

### llama.cpp တွက်ချက်တဲ့ function

```text
x = token_embd[tokens]                            (position မပေါင်းပါ)
block တစ်ခုချင်း:
    h = rms_norm(x)                               (mean မနှုတ်ပါ)
    q,k,v = h@Wq, h@Wk, h@Wv                     (bias မရှိ)
    q,k = rope(q), rope(k)                        (head တစ်ခုချင်း pair များ rotate)
    x = x + attention(q,k,v) @ Wo                 (GQA: kv head များ ထပ်သုံးသည်)
    h = rms_norm(x)
    x = x + (silu(h@Wgate) * (h@Wup)) @ Wdown    (SwiGLU)
logits = rms_norm(x) @ output.weight              (head bias မရှိ)
```

Converter တွေကို ဒုက္ခပေးတဲ့ RoPE အသေးစိတ် — llama.cpp ရဲ့ `llama`
graph က ggml "NORM" rope convention (ကပ်လျက် dimension pair တွေ
rotate ဖြစ်တာ) ကို သုံးပြီး Hugging Face Llama ကတော့ rotate-half
pairing ကို သုံးပါတယ်။ ဒါကြောင့် HF converter တွေက Q/K weight row
တွေကို *permute* လုပ်ရပါတယ်။ Adjacent-pair RoPE နဲ့ native train
ထားတဲ့ model က permutation မလိုပါ။ Rotate-half နဲ့ train ထားရင်တော့
လိုပါတယ်။ ဒါကို export အချိန်မှ မဟုတ်ဘဲ train မလုပ်ခင် ဆုံးဖြတ်ပါ။

## ကျွန်တော်တို့ GPT တွက်ချက်တဲ့ function

```text
x = tok_emb[tokens] + pos_emb[0..T]               (learned position များ)
block တစ်ခုချင်း:
    x = x + attention(layer_norm(x))              (mean + weight + bias)
    x = x + gelu(layer_norm(x) @ fc + b) @ proj + b   (matrix ၂ ခုပါ GELU MLP)
logits = layer_norm(x) @ head.weight + head.bias  (untied head + bias)
```

Pre-LN ထားရှိပုံက llama နဲ့ ကိုက်ညီပါတယ် (norm က residual branch
အတွင်းမှာ ရှိတာ) — အဲဒီအပိုင်းက တကယ် အတူတူပါ။ ကျန်တာအားလုံးနီးပါး
ကွာခြားပါတယ် — learned absolute position များ၊ mean နှုတ်ပြီး bias
ပါတဲ့ LayerNorm (eps 1e-5)၊ q/k/v/proj မှာ **bias ပါတဲ့**
multi-head attention (query head `n_head` ခု = kv head `n_head` ခု၊
ဆိုလိုတာက plain MHA)၊ hidden အကျယ် `4d` နဲ့ bias တွေပါတဲ့
matrix နှစ်ခုပါ GELU (tanh approximation) MLP၊ bias ပါတဲ့ untied
output head။ Tokenizer က သင့်စာသားပေါ် train ထားတဲ့ byte-level BPE
ဖြစ်ပါတယ် — id 0–255 က raw byte များ၊ 256 က `<eos>`၊ 257+ က merge
များ ဖြစ်ပါတယ်။ စာသားကို ရှေ့ whitespace + whitespace မဟုတ်တဲ့
အပိုင်း (chunk) တွေအဖြစ် 32-byte cap နဲ့ pre-tokenize လုပ်ပြီး
merge တွေက chunk boundary ကို ဘယ်တော့မှ မကျော်ပါ။ BOS token
မရှိပါ။ Generation က `<eos>` မှာ ရပ်ပါတယ်။

Layout အချက်တစ်ခုကို မှန်အောင်လုပ်ရပါမယ် — ggml က linear weight ကို
`ne = [in, out]` အဖြစ် `in` index contiguous နဲ့ သိမ်းပြီး ကျွန်တော်တို့
engine သိမ်းဆည်းပုံက `[in, out]` row-major (`out` contiguous) ဖြစ်ပါတယ်။
ဒါကြောင့် linear weight တွေကို export လုပ်ရာမှာ **transpose လုပ်ရပြီး**
import ပြန်လုပ်ရာမှာလည်း transpose ပြန်လုပ်ရပါတယ်။ Embedding table နဲ့
1-D norm weight တွေကတော့ အတိအကျ ကူးထည့်လို့ ရပါတယ်။ `gguf_llama`
exporter က ဒါကို အတိအကျ လုပ်ပေးပါတယ်။ Q8_0/Q4_0 block format တွေက
ggml ရဲ့ format တွေ ဖြစ်ပြီးသားပါ။ Container က ဘယ်တုန်းကမှ ပြဿနာ
မဟုတ်ခဲ့ပါ။ Architecture ကသာ ပြဿနာပါ။

## Mapping — ဘာတွေ ပြောင်းလို့ရပြီး ဘာတွေ မရလဲ

| အစိတ်အပိုင်း | ကျွန်တော်တို့ | llama | ရလဒ် |
|---|---|---|---|
| Token embedding | `tok_emb [vocab, d]` | `token_embd.weight` | **အတိအကျ ကူးလို့ရ** |
| Attention weight များ | `blockN.attn.q/k/v/proj.weight` | `blk.N.attn_q/k/v/output.weight` | **အတိအကျ ကူးလို့ရ** (MHA = kv = query head ဖြစ်တဲ့ GQA) |
| Output head weight | `head.weight [d, vocab]` | `output.weight` | **အတိအကျ ကူးလို့ရ** (untied ကို support လုပ်ပါတယ်) |
| Config dim များ | context / d_model / n_layer / n_head | `llama.context_length` / `embedding_length` / `block_count` / `attention.head_count` + `head_count_kv` | **အတိအကျ** |
| Quantization | Q8_0 / Q4_0 block များ | ggml type အတူတူပဲ | **အတိအကျ** |
| Position များ | learned `pos_emb [context, d]` | Q/K ပေါ် RoPE၊ tensor မရှိ | **အစားထိုးစရာ မရှိ** — `pos_emb` ကို ဖယ်လိုက်ရင် hidden state တိုင်း ပြောင်းသွားပါတယ်။ RoPE theta ဘယ်ဟာမှ ကြိုက်ရာ learned table ကို ပြန်မထုတ်ပေးနိုင်ပါ |
| Normalization | LayerNorm (mean၊ weight+bias) | RMSNorm (mean မရှိ၊ weight သာ) | **Function မတူ** — weight shape က ကိုက်ပေမဲ့ `attn_norm` စတာတွေထဲ ကူးထည့်လိုက်ရင် သင်္ချာက တိတ်တဆိတ် ပြောင်းသွားပါတယ်။ Bias အတွက် နေရာ မရှိပါ |
| FFN | matrix ၂ ခု၊ GELU၊ အကျယ် `4d` | matrix ၃ ခု၊ SwiGLU `silu(gate)·up` | **အတိအကျ mapping မရှိ** — gate/up/down weight ဘယ်ဟာမှ `GELU(fc(x))` ကို အတိအကျ မတွက်နိုင်ပါ။ တတိယ matrix အတွက် source လည်း မရှိပါ။ (GELU ≈ `x·σ(1.702x)` က SwiGLU နဲ့ ဆင်သယောင် ရှိပေမဲ့ SwiGLU က constant မဟုတ်ဘဲ *input ပေါ် မူတည်တဲ့* ဒုတိယ factor လိုအပ်ပါတယ်။) |
| Bias များ | q/k/v/proj၊ fc/proj၊ head၊ norm များမှာ ပါတယ် | ဘာမှ မရှိပါ | **နေရာ မရှိ** — train ထားတဲ့ bias တွေကို ဖယ်လိုက်ရင် function ပြောင်းသွားပါတယ်။ Bias အားလုံး zero ဖြစ်နေတဲ့ model တောင်မှ position/norm/FFN ကြောင့် ပိတ်ဆို့နေဦးမှာပါ |
| Tokenizer | byte id တွေပေါ် byte-BPE merge များ၊ ကိုယ်ပိုင် chunking၊ `<eos>`=256၊ BOS မရှိ | SPM unigram score များ၊ သို့မဟုတ် built-in pre-tokenizer regex ပါတဲ့ BPE | **မညီမျှ** — အောက်မှာ ကြည့်ပါ |
| `llama.rope.*`၊ `llama.attention.layer_norm_rms_epsilon`၊ `llama.feed_forward_length` | source တန်ဖိုး မရှိပါ | လိုအပ်ပါတယ် | တီထွင်ထားတဲ့ တန်ဖိုးတွေ ရေးတာက မတူတဲ့ architecture တစ်ခုကို ကြေညာတာ ဖြစ်သွားပါမယ် |

### Tokenizer အသေးစိတ်

GGUF မှာ architecture နဲ့ tokenizer က သီးခြားစီ ဖြစ်ပါတယ်
(Llama 3 က `"gpt2"` BPE tokenizer ပါတဲ့ `llama` architecture ပါ)။
ဒါကြောင့် byte-BPE ကိုယ်တိုင်က အရည်အချင်း ပျက်တာ မဟုတ်ပါ။
တိကျတဲ့ ပြဿနာ သုံးခု ကျန်နေပါတယ် —

1. **Pre-tokenizer။** llama.cpp BPE encoding က စာသားကို သူ့ရဲ့
   built-in regex တွေထဲက တစ်ခုနဲ့ အရင် ခွဲပါတယ် (`gpt-2`၊
   `llama-bpe`၊ `qwen2`၊ … — ပုံသေ စာရင်းဖြစ်ပြီး custom pattern
   မရပါ)။ ကျွန်တော်တို့ chunking (ရှေ့ whitespace + whitespace
   မဟုတ်တဲ့ အစဉ်၊ 32-byte cap) က ဘယ်ဟာနဲ့မှ မကိုက်ပါ — ဥပမာ
   `hello,world` က ကျွန်တော်တို့အတွက် chunk တစ်ခုဖြစ်ပေမဲ့ GPT-2
   regex အောက်မှာတော့ အပိုင်း သုံးခု ဖြစ်ပါတယ်။ `don't` ကလည်း
   မတူညီစွာ ခွဲပါတယ်။ Chunking ကွာခြားတဲ့နေရာမှာ စာသားတူတူက
   training တုန်းက သုံးခဲ့တာနဲ့ မတူတဲ့ token id တွေ ဖြစ်သွားပါတယ်
   — weight တွေ မှန်နေပေမဲ့ input တွေ မှားနေမှာ ဖြစ်ပါတယ်။
2. **Token string များ။** Merge လုပ်ထားတဲ့ token တွေဟာ raw byte
   string တွေဖြစ်ပြီး invalid UTF-8 အပိုင်းအစတွေ ဖြစ်နိုင်ပါတယ်
   (မြန်မာအက္ခရာတစ်ခုရဲ့ တစ်ဝက် စသဖြင့်)။ GGUF string တွေက byte
   string တွေ ဖြစ်ပေမဲ့ ကျွန်တော်တို့ writer က Rust `String` တွေ
   သိမ်းပါတယ်။ GPT-2 byte-to-unicode alphabet က ဒါကို ဖြေရှင်းဖို့
   အတိအကျ ရှိတာဖြစ်ပြီး token နဲ့ merge string တိုင်းမှာ
   အသုံးချရမှာ ဖြစ်ပါတယ်။
3. **Special များ။** ကျွန်တော်တို့မှာ `<eos>` ရှိပြီး BOS မရှိပါ။
   Export ဆိုရင် `bos_token_id`/`eos_token_id`၊ `<eos>` ကို control
   (3) အဖြစ် မှတ်သားတဲ့ `token_type`၊ ဒီ engine က prompt encode
   လုပ်ပုံနဲ့ generation ရပ်ပုံနဲ့ ကိုက်ညီအောင်
   `add_bos_token = false` / `add_eos_token = false` တို့
   လိုအပ်ပါမယ်။

SentencePiece (`"llama"` tokenizer) က ပိုဆိုးတဲ့ ကိုက်ညီမှုပါ —
unigram score နဲ့ encode လုပ်တာဖြစ်ပြီး BPE merge rank တွေက
unigram score တွေ မဟုတ်ပါ။

### llama.cpp ရဲ့ `gpt2` architecture ဆိုရင်ရော?

အများကြီး ပိုနီးစပ်ပါတယ် — learned `position_embd.weight`၊ bias
ပါတဲ့ LayerNorm၊ GELU FFN၊ bias များ ပါဝင်ပြီး ကျွန်တော်တို့ weight
တွေ mapping လုပ်လို့ ရနိုင်ခြေရှိတဲ့ တစ်ခုတည်းသော ရှိပြီးသား
llama.cpp architecture ဖြစ်ပါတယ် (fused `attn_qkv.weight`၊
`ffn_up`/`ffn_down`၊ …)။ ဒါပေမဲ့ အဲဒါကိုလည်း မထုတ်ပေးသေးပါ —
tensor/metadata အသေးစိတ်တွေက မှတ်ဉာဏ်ထဲကသာ ဖြစ်ပြီး ဒီမှာ
စစ်ဆေးဖို့ llama.cpp binary မရှိပါ။ အဲဒီ graph မှာ bias ပါတဲ့
untied head support က မသေချာပါ။ အပေါ်က tokenizer pre-tokenizer
မကိုက်ညီမှုက အပြည့်အဝ ကျန်နေဆဲပါ။ llama.cpp မှာ `gpt2` support
က legacy ဖြစ်ပါတယ်။ ဒါက roadmap option တစ်ခုအဖြစ်သာ ကျန်နေပြီး
ကြေညာချက် မဟုတ်ပါ (အောက်မှာ ကြည့်ပါ)။

## တကယ့် ကိုက်ညီမှုဆီ roadmap

### Option A — llama ပုံစံ model ကို native train လုပ်ပါ (အကောင်အထည်ဖော်ပြီး — `--arch llama`)

ဒါဟာ ဒီစာမျက်နှာ အပေါ်ဆုံးမှာ မှတ်တမ်းတင်ထားတဲ့ mode ပါ။ မူရင်း
roadmap စာသားကို ဒီဇိုင်းမှတ်တမ်းအဖြစ် အောက်မှာ ထားထားပါတယ်။
အချက် 6 (တကယ့် llama.cpp binary နဲ့ စစ်ဆေးမှု) က ကျန်နေတဲ့
အပိုင်းပါ။ ပထမဆုံး training step ကတည်းက llama ပုံစံဖြစ်တဲ့ ဒုတိယ text
architecture တစ်ခု ထပ်ထည့်ပါ။ အဲဒါဆိုရင် export က နာမည်ပြောင်း/
ကူးထည့်ရုံသက်သက် ဖြစ်သွားပါမယ်။ Engine အလုပ်များ —

1. **Model** — RMSNorm (weight သာ)၊ RoPE (adjacent-pair convention၊
   head တစ်ခုချင်း Q/K မှာ အသုံးချ၊ theta ပြင်ဆင်နိုင်)၊ hidden
   အကျယ် ပြင်ဆင်နိုင်တဲ့ SwiGLU FFN၊ ဘယ်နေရာမှာမှ bias မရှိ၊
   ရွေးချယ်နိုင်တဲ့ GQA (`n_kv_head ≤ n_head`)၊ tied သို့မဟုတ်
   untied output head။ `gpt.rs` ဘေးမှာ `llama.rs` model အသစ်
   ဒါမှမဟုတ် variant flag — parameter set တွေ တကယ် ကွာခြားတာမို့
   သီးခြား struct က ပိုရှင်းပါတယ်။
2. **Tape op များ** — `rms_norm` နဲ့ `silu` ကို dedicated op အဖြစ်
   (silu ကို ရှိပြီးသား `sigmoid`+`mul` နဲ့ ပေါင်းစပ်လို့ ရပါတယ်။
   RMSNorm နဲ့ RoPE rotation ကို slice/concat/mul နဲ့ constant
   cos/sin သုံးပြီး ပေါင်းစပ်လို့ ရပေမဲ့ dedicated op က ပိုမြန်ပြီး
   gradcheck လုပ်ရ ပိုလွယ်ပါတယ်)။ Op အသစ်တိုင်းမှာ ရှိပြီးသားတွေလို
   gradient check လိုအပ်ပါတယ်။
3. **Config** — ရှိပြီးသား field တွေဘေးမှာ `ffn_dim`၊
   `n_kv_head`၊ `rope_theta`၊ `rms_eps`။ ကိုက်ညီတဲ့
   checkpoint/GGUF metadata။
4. **Tokenizer ဆုံးဖြတ်ချက်** (train မလုပ်ခင် ရွေးပါ) — export
   လုပ်ထားတဲ့ BPE က အတိအကျ တူညီစွာ encode လုပ်နိုင်အောင်
   llama.cpp မှာ ရှိပြီးသား pre-tokenizer တစ်ခုကို လက်ခံပါ
   (byte-BPE အတွက် GPT-2 regex က သဘာဝကျပါတယ်)။ ဒါမှမဟုတ်
   llama.cpp က input တချို့ကို training နဲ့ မတူညီစွာ tokenize
   လုပ်တာကို လက်ခံပါ။ Export က GPT-2 byte-unicode token/merge
   string များ၊ i32 အဖြစ် `token_type` (အခြေခံ ပြီးစီးပြီး)၊
   bos/eos id များနဲ့ `add_bos_token=false` တို့ကို ရေးပါမယ်။
5. **Exporter** — အပေါ်က ဇယားအတိုင်း tensor တွေကို နာမည်ပြောင်း/
   ကူးထည့်ပြီး `llama.*` + `tokenizer.ggml.*` metadata ကို ရေးပါ။
   Q8_0/Q4_0 ကို ပြန်သုံးပါ။
6. **စစ်ဆေးမှု** (ကြေညာချက် ဖြစ်လာစေတဲ့ အဆင့်၊ အောက်မှာ ကြည့်ပါ)
   — llama.cpp မှာ greedy continuation က prompt တူတူအတွက် ဒီ
   engine နဲ့ token တစ်ခုချင်း ကိုက်ညီရပါမယ်။

ရှိပြီးသား `mmte-gpt` model တွေက ဒီအတိုင်း ကျန်နေပါမယ်။ Llama
ပုံစံ model က အသစ် train လုပ်ရမှာ ဖြစ်ပါတယ် (ဒါမှမဟုတ် GPT
model တစ်ခုကနေ distill လုပ်ရမှာ — အဲဒါက conversion မဟုတ်ဘဲ
training ဖြစ်ပြီး အဲဒီလိုပဲ အမည်တပ်သင့်ပါတယ်)။

### Option B — ရှိပြီးသား GPT model တွေအတွက် converter

ဒါ့မှာ lossless ပုံစံ မရှိပါ။ Mapping ဇယားက သက်သေပါ။
"Converter" ဘယ်ဟာမဆို position/bias တွေကို တိတ်တဆိတ် ဖယ်ပြီး
norm/FFN တွေကို ပြန်အဓိပ္ပာယ်ကောက်မှာ ဖြစ်ပါတယ်။ B ရဲ့ ရိုးသားတဲ့
ပုံစံတွေက Option A ပုံစံထဲ distillation/retraining လုပ်တာပါ။
Relabeller ကို မဆောက်ပါနဲ့။

### Option C — စမ်းသပ်ဆဲ `gpt2` architecture export

တကယ့် llama.cpp binary ပါဝင်မှသာ — အကောင်အထည်ဖော်ပါ၊ run ပါ၊
greedy output ကို token တစ်ခုချင်း နှိုင်းယှဉ်ပါ၊ အဲဒါ အောင်မြင်တဲ့
အထိ experimental လို့ အမည်တပ်ထားပါ — tokenizer chunking
ကွာခြားမှုကို ဘာလုပ်မလဲ ဆုံးဖြတ်တာပါ ပါဝင်ပါတယ် (မှတ်တမ်းတင်ပါ၊
ဒါမှမဟုတ် ကျွန်တော်တို့ pre-tokenizer ကို GPT-2 regex အဖြစ်
ပြောင်းပြီး retrain လုပ်ပါ)။ A ထက် တန်ဖိုး နည်းပါတယ် — legacy
architecture ဖြစ်ပြီး `llama` လည်း မဟုတ်သေးပါ။

## llama.cpp မှာ စစ်ဆေးနည်း (ကျန်နေသေးသည်)

```sh
# 1. ဒီ engine၊ greedy၊ llama GGUF ကိုယ်တိုင်ပေါ်မှာ:
mm-ai-train generate --model qa-llama.gguf --prompt "The cat" --temperature 0

# 2. llama.cpp၊ greedy၊ prompt တူတူ (llama.cpp ကို build လုပ်ပြီးနောက်):
llama-cli -m qa-llama.gguf -p "The cat" --temp 0 -n 64 --no-warmup

# ထုတ်ပေးတဲ့ continuation တွေက token တစ်ခုချင်း ကိုက်ညီရပါမယ်
# (float ကွာခြားမှု အနည်းငယ် ရပါတယ်။ token မတူတာတော့ မရပါ)။
# File structure ကိုလည်း စစ်ဆေးပါ:
llama-gguf qa-llama.gguf r        # သို့မဟုတ် gguf-py: gguf_dump.py
```

နှိုင်းယှဉ်စရာအနေနဲ့ — `mmte-gpt` export တစ်ခုပေါ်
`llama-cli -m qa-model.gguf` က unknown `mmte-gpt` architecture
error နဲ့ fail ဖြစ်ပါတယ်။ မျှော်လင့်ထားတဲ့အတိုင်းဖြစ်ပြီး load
ဖြစ်ပြီး အဓိပ္ပာယ်မရှိတာတွေ ဖြေတဲ့ file ထက် ပိုကောင်းပါတယ်။

## ရိုးသားတဲ့ ကန့်သတ်ချက်များ

- Development environment မှာ llama.cpp install လုပ်မထားပါ။
  Spike file ရော llama-mode file ရော တစ်ခုမှ သူ့ထဲ ဖြတ်သန်း
  မrun ရသေးပါ။ အပေါ်က metadata key များ၊ tensor နာမည်များနဲ့
  token-type တန်ဖိုးတွေဟာ မှတ်တမ်းတင်ထားတဲ့ convention တွေ
  ဖြစ်ပြီး pin လုပ်ထားတဲ့ llama.cpp release တစ်ခုနဲ့
  ပြန်စစ်ဆေးရမှာ ဖြစ်ပါတယ်။ အပေါ်က greedy နှိုင်းယှဉ်မှု
  မအောင်မြင်သေးသရွေ့ llama mode က စမ်းသပ်ဆဲ ဖြစ်ပါတယ်။
- Compat report က `mmte-gpt` model တွေအတွက် blocker တွေကို တိုင်းတာတာပါ။ ဘာကိုမှ
  approximate လုပ်တာ၊ distill လုပ်တာ၊ တစ်စိတ်တစ်ပိုင်း
  ပြောင်းတာမျိုး မလုပ်ပါ။
- ရှိပြီးသား `.gguf` file တွေ မပြောင်းလဲပါ — `mmte-gpt` export
  တွေက အရင်အတိုင်း byte အတိအကျ ဖြစ်ပါတယ်။ `--arch llama` က
  ရွေးချယ်မှသာ ဖြစ်ပြီး default architecture၊ file format များနဲ့
  default တွေ မရွေ့ပါ။
