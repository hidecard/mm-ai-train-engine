# Welcome to Mm AI Train Engine discussions (post-ready — post and pin)

> Maintainer note: this file is the *post-ready source* for the
> pinned welcome post (refreshed for v3.2.0, docs 33 chapters).
> GitHub does not post it automatically — **nothing in this repo
> change posts anything**; the owner pastes the text below into
> **Announcements** and pins it (Discussions + categories first if
> not already enabled: Settings → General → Features). Full owner
> checklist + seed posts + good-first-issue drafts:
> [good-first-issues.md](good-first-issues.md). Post only after
> v3.2.0 is pushed/released so every version/count below is true.
> Update the iOS / crates.io status lines only when evidence
> changes.

---

**Title:** `Welcome to Mm AI Train Engine discussions — ကြိုဆိုပါတယ်!`

## Welcome! ကြိုဆိုပါတယ်!

**Mm AI Train Engine** is a free, offline AI **training** engine
written from scratch in pure Rust (std only, zero crates), plus a
Flutter app and a browser WASM demo. Train small models on your own
data, on your own machine — no framework, no API key, no account,
nothing uploaded. Current release: **v3.2.0** (app 1.29.0),
docs in English and မြန်မာ (33 chapters): https://github.com/hidecard/mm-ai-train-engine/blob/main/docs/README.md.

Honest scale, up front: these are **tiny** models (tabular MLP, tiny
GPT/llama, small CNN, audio classifier, forecast model) that learn
from your data on a phone or laptop CPU. They are not large language
models and will not chat like one. Two status notes so nobody is
misled: the iOS app is **simulator-verified in CI** (first green
run #316; physical device still unverified), and
the crate is **not on crates.io yet** — build from source or use the
GitHub Release downloads. The docs state every limit plainly, in both
languages.

### Where to post
- **Q&A** — how do I…? (checked the docs first? 33 chapters, EN + မြန်မာ,
  and `mm-ai-train <command> --help` is the exact flag reference)
- **Ideas** — features you wish existed. Project rules apply:
  std-only core, offline, no API key, honest limits.
- **Show and tell** — a model you trained: data shape, command, result.
  Held-out numbers beat training numbers; say which yours are.
  Never share private training data.
- **General** — anything else about the project, either language.
- **Announcements** — releases and project news (maintainer posts).
- **Bugs** belong in Issues (bug-report template), not here.
- **Security problems** are never public: see SECURITY.md.

### Ground rules
Be kind, especially to beginners and second-language writers — the
full Code of Conduct applies. Want to contribute? Start with
CONTRIBUTING.md and the `good first issue` label; contributions in
English or Myanmar are both welcome. This is a volunteer project:
replies are best-effort, no promised response time. Clear questions
with your version, OS, and exact command get answered fastest.

---

## မြန်မာ အကျဉ်းချုပ်

**Mm AI Train Engine** ဆိုတာ Rust နဲ့ အစကနေ ကိုယ်တိုင်ရေးထားတဲ့
offline AI training engine + CLI + Flutter app + browser WASM demo
ပါ။ Framework မသုံး၊ API key မလို၊ account မလို၊ data ဘယ်ကိုမှ
upload မလုပ်ပါဘူး။ ကိုယ့်ဒေတာနဲ့ ကိုယ့်စက်ပေါ်မှာပဲ model အသေး
(tabular MLP, tiny GPT, CNN, audio, forecast) တွေ train လို့ရပါတယ် —
LLM အကြီးစားတော့ မဟုတ်ပါ။ Docs က English + မြန်မာ ၃၃ ခန်းရှိပြီး
ကန့်သတ်ချက်တွေကို ရိုးရိုးသားသား ရေးထားပါတယ်။ iOS app က CI မှာ simulator-verified ဖြစ်ပြီး (ပထမဆုံး green
run #316) တကယ့် device ပေါ်မှာတော့ အတည်မပြုရသေးပါ၊ crates.io
ပေါ်မှာလည်း မတင်ရသေးပါ။

မေးခွန်းရှိရင် **Q&A**၊ idea ရှိရင် **Ideas**၊ train ထားတဲ့ model
ပြချင်ရင် **Show and tell** မှာ တင်ပါ — English ဖြစ်ဖြစ် မြန်မာ
ဖြစ်ဖြစ် ရပါတယ်။ Bug ဆိုရင် Issues က bug-report template ကို
သုံးပါ၊ security ပြဿနာဆိုရင် public မတင်ဘဲ SECURITY.md အတိုင်း
private report လုပ်ပါ။ Private training data, token, keystore
တွေကို public thread မှာ ဘယ်တော့မှ မတင်ပါနဲ့။
