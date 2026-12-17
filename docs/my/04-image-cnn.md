# Image model များ — small CNN

[Docs index](../README.md) · [English](../en/04-image-cnn.md)

`train-image` က grayscale image classification အတွက် convolutional
network အသေးလေး (conv3x3 → relu → maxpool နှစ်ခါ + linear head) ကို
train ပေးပါတယ်။ ကျန်တာအားလုံးလိုပဲ autodiff tape ပေါ်မှာ အစကနေ
ရေးထားပြီး conv2d/maxpool gradient တွေကို gradient-check လုပ်ထားပါတယ်။

## Dataset မလိုဘဲ စမ်းရန်

```sh
mm-ai-train demo-image
```

Synthetic shapes (circle / square / triangle, 16×16 grayscale) ထုတ်ပြီး
CNN train ကာ ချန်ထားတဲ့ generated shape တွေပေါ်မှာ accuracy ပြပေးပါတယ်။
`--epochs`, `--seed`, `--out <model.bin>` (train ပြီးသား model ကိုပါ
သိမ်းရန်) ရပါတယ်။

## ကိုယ့် image တွေနဲ့ train ရန်

ဒေတာက **folder-per-class** ပုံစံပါ — class တစ်ခုကို sub-folder တစ်ခု၊
အထဲမှာ image တွေ ထည့်ပါ။

```text
data/
  circle/    img001.png  img002.jpg  ...
  square/    ...
  triangle/  ...
```

```sh
mm-ai-train train-image --data data --epochs 30 --out shapes.bin
mm-ai-train predict-image --model shapes.bin --input test.png
# input test.png -> prediction: circle (probabilities: circle=0.9320, ...)
```

Class နာမည်တွေက folder နာမည်တွေကနေ ရပါတယ်။ `--classes` နဲ့ ကိုယ်ပိုင်
နာမည်လည်း ပေးလို့ရပါတယ် (comma ခြား၊ folder အက္ခရာစဉ်အတိုင်း၊ အရေအတွက်က
class folder အရေအတွက်နဲ့ ကိုက်ရပါမယ်)။ Stratified held-out split က
validation accuracy ပြပေးပါတယ် (`--val-split`, default 0.2; 0 ဆို ပိတ်;
class အရမ်းသေးရင် အားလုံး train ထဲမှာပဲ နေပါတယ်)။

## ရတဲ့ image format များ

`.png` / `.jpg` / `.jpeg` / `.pgm` (P2/P5) / `.ppm` (P3/P6) — dataset
တစ်ခုထဲမှာ format ရောထည့်လို့ ရပါတယ်။ Decoder နှစ်ခုစလုံး ကိုယ်တိုင်
ရေးထားတဲ့ std-only ပါ။

- **PNG** — grayscale/RGB/RGBA/palette/gray+alpha, 1–16 bit, scanline
  filter အားလုံး, Adam7 interlace, CRC စစ်ထားပါတယ်။
- **JPEG** — baseline နဲ့ progressive (SOF2 spectral selection +
  successive approximation), grayscale + YCbCr color,
  4:4:4/4:2:2/4:2:0/4:1:1 sampling, restart marker များ။
  Arithmetic-coded, 12-bit, CMYK JPEG တွေဆို error ရှင်းရှင်း ပြပါတယ်။
- **EXIF orientation** (JPEG APP1 / PNG eXIf, တန်ဖိုး ၈ မျိုးလုံး) ကို load
  လုပ်ချိန်မှာ အသုံးချပေးလို့ ဖုန်းဓာတ်ပုံတွေ တည့်တည့် train ဖြစ်ပါတယ်။

Color ကို grayscale ပြောင်းပါတယ် (BT.601 luma)၊ alpha ကို အဖြူပေါ်
composite လုပ်ပါတယ်၊ pixel တွေကို 0..1 normalize လုပ်ပြီး image တိုင်းကို
model ရဲ့ စတုရန်း input အရွယ် (`--size`, default 16) သို့ bilinear-resize
လုပ်ပါတယ်။ `predict-image` ကလည်း pipeline အတူတူပဲ သုံးပါတယ်။

## Training option များ

| Flag | Default | အဓိပ္ပာယ် |
|---|---|---|
| `--epochs` | 30 | training epoch အရေအတွက် |
| `--size` | 16 | စတုရန်း input အရွယ် (image တွေကို n×n resize) |
| `--channels` | `8,16` | conv layer နှစ်ခုရဲ့ channel အရေအတွက် |
| `--classes` | folder နာမည်များ | ကိုယ်ပိုင် class နာမည်များ |
| `--val-split` | 0.2 | class တစ်ခုချင်းစီက validation အတွက် ခွဲမယ့်အချိုး |
| `--lr` | 0.005 | learning rate |
| `--batch` | 32 | batch size |
| `--seed` | 42 | random seed |

`--out` က extension နဲ့ format ရွေးပေးပါတယ် (`.json`, `.gguf`, သို့မဟုတ်
binary)။ `inspect` နဲ့ `export` က image model တွေအတွက်လည်း ရပါတယ်။

## ကန့်သတ်ချက်များ

Model input က grayscale အသေးလေးပါ — color channel မပါပါဘူး၊ data
augmentation မပါပါဘူး၊ conv နှစ်လွှာ architecture အသေ ဖြစ်ပါတယ်၊ CPU
single-threaded ပါ၊ PNG gamma/color profile တွေကို လျစ်လျူရှုထားပါတယ်။
Shape ရိုးရိုး၊ သင်္ကေတ၊ ဂဏန်း စတဲ့ image အသေး task တွေအတွက် သင့်တော်ပြီး
ဓာတ်ပုံ မှတ်မိတဲ့ အလုပ်အတွက်တော့ မဟုတ်ပါဘူး။
