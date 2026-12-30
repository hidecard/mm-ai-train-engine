//! `mm-ai-train` — CLI tool for the from-scratch Rust training engine.
//!
//! Subcommands: `train`, `predict`, `inspect`, `export`, `bot`, `demo`
//! for tabular MLP models, `train-text`, `generate`, `chat` for the
//! tiny GPT / tiny llama text models, and `train-image`,
//! `predict-image`, `demo-image` for the small CNN image model.

#[path = "cli/completions.rs"]
mod completions;
#[path = "cli/config.rs"]
mod config;

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;
use std::process::ExitCode;

use mm_ai_train_engine::active::{active_model_path, uncertainty, ActiveConfig, Strategy};
use mm_ai_train_engine::audio_augment::{augment_samples, AudioAugmentConfig};
use mm_ai_train_engine::augment::{augment_dataset, AugmentConfig};
use mm_ai_train_engine::checkpoint::{
    load_any_model, load_model_any_with_resume, load_text_train_checkpoint,
    save_gpt_train_checkpoint, save_image_model_any, save_llama_train_checkpoint, save_model_any,
    save_model_any_with_resume, save_text_model_any, AnyModelFile, ImageModelFile, LlamaModelFile,
    ModelFile, ResumeState, TextModelFile, TextTrainCheckpoint,
};
use mm_ai_train_engine::cnn::{Cnn, CnnConfig};
use mm_ai_train_engine::cv::{cross_validate, CvConfig};
use mm_ai_train_engine::data::{DataLoader, Dataset};
use mm_ai_train_engine::diag::{bench, doctor};
use mm_ai_train_engine::distill::{distill_file, DistillConfig};
use mm_ai_train_engine::ensemble::{
    is_ensemble_gguf, load_ensemble_gguf, requantize_ensemble_gguf_bytes, save_ensemble_gguf,
    train_ensemble, EnsembleConfig, EnsembleTemplate,
};
use mm_ai_train_engine::error::Result;
use mm_ai_train_engine::evaluate::{evaluate_model_path, EvaluateConfig};
use mm_ai_train_engine::explain::{
    permutation_importance_ensemble, permutation_importance_model_file, ExplainConfig,
};
use mm_ai_train_engine::formats;
use mm_ai_train_engine::gguf::Quantization;
use mm_ai_train_engine::gpt::{Gpt, GptConfig, MaskedSequence, SamplingConfig};
use mm_ai_train_engine::gpt::{GptTrainOptions, TextTrainState};
use mm_ai_train_engine::image::{self, ImageDataset};
use mm_ai_train_engine::llama::{Llama, LlamaConfig};
use mm_ai_train_engine::nn::{Activation, Mlp};
use mm_ai_train_engine::optim::AdamW;
use mm_ai_train_engine::pdf;
use mm_ai_train_engine::prune::{prune_file, PruneConfig, PruneScope};
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::schedule::{EarlyStopping, LrSchedule};
use mm_ai_train_engine::serve::{serve, serve_ensemble, ServeConfig};
use mm_ai_train_engine::sqlite::{Database, Value};
use mm_ai_train_engine::telegram::{run_bot, run_bot_ensemble};
use mm_ai_train_engine::text_augment::{augment_documents, TextAugmentConfig};
use mm_ai_train_engine::tokenizer::{Tokenizer, EOS_ID};
use mm_ai_train_engine::train::{accuracy, train_epoch_regression};
use mm_ai_train_engine::train::{
    train_epoch_classification_with_stats, train_epoch_regression_with_stats, TrainOptions,
};
use mm_ai_train_engine::tune::{train_with_params, tune_mlp, SearchKind, TuneConfig};

const MAIN_HELP: &str = "\
Mm AI Train Engine — free offline AI training tool (pure Rust, from scratch)
AI model ကို CSV/JSONL data နဲ့ ကိုယ်တိုင် train လို့ရတဲ့ tool ပါ။

USAGE:
    mm-ai-train <command> [options]

COMMANDS:
    train         Train a model from CSV/JSONL/SQLite  (model train လုပ်ရန်)
    tune          Hyperparameter search (grid/random)  (အကောင်းဆုံး setting ရှာရန်)
    cv            K-fold cross-validation metrics      (CV score တိုင်းရန်)
    explain       Permutation feature importance       (feature အရေးပါမှု ကြည့်ရန်)
    evaluate      Held-out metrics + drift (PSI)       (score တိုင်း၊ drift စစ်ရန်)
    prune         Magnitude pruning + sparsity report  (weight ဖြတ်၊ sparsity ကြည့်ရန်)
    distill       Distill ensemble into a single MLP   (ensemble ကို model တစ်ခုတည်းဖြစ်အောင်)
    active        Pick most uncertain rows to label    (label တပ်ဖို့ မသေချာဆုံးတွေ ရွေးရန်)
    tables        List tables/columns in a SQLite file (SQLite table တွေ ကြည့်ရန်)
    extract-pdf   Extract text from a PDF file         (PDF ကနေ text ထုတ်ရန်)
    train-text    Train a tiny GPT/llama text model    (text model train လုပ်ရန်)
    generate      Generate text from a text model      (text ဆက်ရေးရန်)
    chat          Chat with a Q&A text model           (chat bot အနေနဲ့ စမ်းရန်)
    train-image   Train a CNN on image folders         (image model train လုပ်ရန်)
    predict-image Predict an image's class             (image ခန့်မှန်းရန်)
    demo-image    Synthetic shapes CNN demo            (shapes demo စမ်းရန်)
    train-audio   Train log-mel audio classifier       (audio model train လုပ်ရန်)
    predict-audio Predict a WAV/FLAC file's class           (audio ခန့်မှန်းရန်)
    demo-audio    Synthetic tones audio demo           (tones demo စမ်းရန်)
    train-forecast Train time-series forecast model    (forecast model train လုပ်ရန်)
    predict-forecast Forecast next values              (နောက်တန်ဖိုးတွေ ခန့်မှန်းရန်)
    predict       Predict with a trained model         (ခန့်မှန်းရန်)
    inspect       Show a trained model's metadata      (model အချက်အလက် ကြည့်ရန်)
    export        Convert model file bin/json/gguf/onnx (model file export လုပ်ရန်)
    bot           Interactive prediction bot           (bot အနေနဲ့ စမ်းရန်)
    serve         Web chat server for a model          (web chat ဖွင့်ရန်)
    telegram      Telegram bot for a model             (Telegram bot သုံးရန်)
    demo          XOR end-to-end demo                  (စမ်းသပ် demo)
    doctor        Check engine health + self-checks    (engine အခြေအနေ စစ်ရန်)
    bench         Measure engine speed on this machine (speed တိုင်းရန်)
    completions   Shell completion script bash/zsh/fish (shell completion ထုတ်ရန်)

Run `mm-ai-train <command> --help` for command options and examples.

CONFIG FILE (train, train-text, train-image, demo-image):
    --config <file>   Default option values from a key=value file
                      (or set MM_AI_TRAIN_CONFIG). Command-line flags
                      override config values. See `mm-ai-train train --help`.
    Config file ထဲမှာ default option တွေ သိမ်းထားနိုင်ပြီး command line flag က အမြဲ အနိုင်ရပါတယ်။

EXAMPLE:
    mm-ai-train train --data examples/sample.csv --label label --out model.bin
    mm-ai-train predict --model model.bin --input \"1.2,3.4\"
    mm-ai-train completions bash > ~/.local/share/bash-completion/completions/mm-ai-train
";

const TRAIN_HELP: &str = "\
mm-ai-train train — train a model from CSV/JSONL/SQLite data
CSV/JSONL/SQLite file ကနေ model train ပြီး model file သိမ်းပေးပါတယ်။

USAGE:
    mm-ai-train train --data <file.csv|file.jsonl|file.db> --label <column> [options]

OPTIONS:
    --data <path>        Training file (.csv, .jsonl or SQLite .db) [required]
    --table <name>       Table name for SQLite data (see `mm-ai-train tables`;
                         optional if the database has exactly one table)
    --label <column>     Label column for CSV classification (string or numeric)
    --target <columns>   Target column(s) for CSV regression, comma-separated
    --features <cols>    Feature columns, comma-separated
                         (default: all CSV columns except label/target)
    --task <kind>        classification | regression
                         (default: regression if --target given, else classification)
    --epochs <n>         Training epochs [default: 100]
    --hidden <sizes>     Hidden layers, e.g. 16,8 [default: 32]
    --activation <name>  relu | tanh | sigmoid [default: relu]
    --lr <rate>          Learning rate [default: 0.01]
    --batch <n>          Batch size [default: 32]
    --seed <n>           Random seed [default: 42]
    --schedule <name>    constant | cosine | warmup-cosine | step
                         [default: constant; --warmup > 0 implies warmup-cosine]
    --warmup <steps>     LR warmup optimizer steps [default: 0]
    --min-lr-ratio <f>   LR floor as fraction of --lr [default: 0.1]
    --step-size <steps>  Step-decay interval [default: total steps / 3]
    --gamma <f>          Step-decay factor [default: 0.5]
    --clip <f>           Gradient clipping max norm, 0 = off [default: 0]
    --patience <epochs>  Early stopping patience, 0 = off [default: 0]
    --min-delta <f>      Early stopping min improvement [default: 0]
    --ensemble <n>       Train n member MLPs (bagging + different seeds),
                         average their predictions; saves ONE GGUF bundle
                         (mmte-ensemble), so --out must end .gguf and
                         --hidden must be a single width [default: off]
    --no-bootstrap       Ensemble members train on all rows (seed/init
                         diversity only, no bootstrap resampling)
    --val-split <f>      Held-out validation fraction [default: 0, or 0.2
                         when --patience is set]
    --resume <path>      Continue training from a checkpoint saved by train
                         (weights + AdamW + schedule + RNG restored;
                         --epochs counts additional epochs; same data/batch)
    --classes <names>    Custom class names for classification, comma-separated,
                         e.g. \"cat,dog,bird\" (output dim = number of classes;
                         validated against the data labels)
    --output-name <names> Regression output name(s), comma-separated, e.g. \"price\"
                         (stored in the model, shown by predict/inspect/bot)
    --config <path>      Config file with default option values (key=value,
                         see CONFIG below; or set MM_AI_TRAIN_CONFIG)
    --out <path>         Model file to write, any name/path [default: model.bin]
                         .json writes human-readable JSON, .gguf writes a GGUF v3
                         container (custom mmte-* architecture: this engine reads
                         it back; llama.cpp will not run it yet);
                         anything else writes the binary format. Parent folders
                         are created if needed.

CONFIG:
    --config names a key=value file of default options, so a run is
    reproducible without a long command line. Keys are flag names
    without --; # starts a comment; [train] / [train-text] /
    [train-image] / [demo-image] sections apply to one command only
    (keys before any section apply to all four; a global key that
    does not apply to the running command is ignored with a warning,
    while an unknown key in the command's own section is an error).
    Command-line flags override config
    values, which override built-in defaults. --resume cannot be set
    in a config file. Example mm-ai-train.conf:

        # my defaults
        epochs = 50
        lr = 0.005
        hidden = 16,8

        [train-text]
        epochs = 10

    Config file ထဲမှာ epochs/lr စတဲ့ default တွေ ထားနိုင်ပါတယ်။
    Command line မှာ ပေးတဲ့ flag က config ထက် အမြဲ ဦးစားပေးပါတယ်။

EXAMPLE:
    mm-ai-train train --data examples/sample.csv --label label --epochs 100 --hidden 16,8 --out model.bin
    mm-ai-train train --config mm-ai-train.conf --data examples/sample.csv --label label
    mm-ai-train tables --data data.db
    mm-ai-train train --data data.db --table samples --label label --out model.bin
";

const TUNE_HELP: &str = "\
mm-ai-train tune — hyperparameter search for a tabular MLP (grid or random)
CSV data အတွက် lr/hidden/epochs အကောင်းဆုံး setting ကို ရှာပေးပါတယ်။

USAGE:
    mm-ai-train tune --data <file.csv> --label <column> [options]

Each trial trains a single-hidden-layer MLP on part of the data and is
scored on held-out validation rows (accuracy for classification, RMSE
for regression). The winning parameters are then retrained on ALL rows
and saved like `train` does (standardization stats stored in the file).
Limit: single hidden layer only — tune searches width, not depth.

OPTIONS:
    --data <path>        CSV training file [required]
    --label <column>     Label column (classification) or target
                         column(s), comma-separated (regression) [required]
    --task <kind>        classification | regression [default: classification]
    --search <kind>      grid | random [default: grid]
    --trials <n>         Random-search draws [default: 20; grid ignores it]
    --lrs <rates>        Candidate learning rates [default: 0.001,0.01,0.05]
    --hidden <sizes>     Candidate hidden widths [default: 16,32]
    --epochs <counts>    Candidate epoch counts [default: 50]
    --val-fraction <f>   Held-out validation fraction [default: 0.2]
    --seed <n>           Random seed [default: 42]
    --batch-size <n>     Mini-batch size [default: 32]
    --log-uniform-lr     Random search: sample lr log-uniformly
                         (from --lr-range, else min/max of --lrs)
    --lr-range <lo,hi>   Log-uniform lr range, e.g. 0.0001,0.1
    --activation <name>  relu | tanh | sigmoid [default: relu]
    --out <path>         Model file to write [default: model.bin]
                         .json / .gguf by extension, like `train`

EXAMPLE:
    mm-ai-train tune --data examples/sample.csv --label label --out tuned.bin
    mm-ai-train tune --data examples/sample.csv --label label --search random --trials 12 --log-uniform-lr --lr-range 0.0001,0.1
";

const CV_HELP: &str = "\
mm-ai-train cv — k-fold cross-validation for a tabular MLP
Data ကို k ပိုင်းခွဲပြီး fold တိုင်းကို held-out စမ်းကာ mean ± std score ထုတ်ပေးပါတယ်။

USAGE:
    mm-ai-train cv --data <file.csv> --label <column> [options]

Each fold trains a fresh single-hidden-layer MLP on the other folds and
is scored on its held-out fold (accuracy for classification, RMSE/MAE
for regression); every row is validated exactly once. Classification
folds are stratified (each class spread evenly). This measures how
stable the score is — it does not save a model (use `train` for that).
Note: feature standardization uses all rows (like `train`), so scores
are very slightly optimistic; treat them as comparisons, not guarantees.

OPTIONS:
    --data <path>        CSV training file [required]
    --label <column>     Label column (classification) or target
                         column(s), comma-separated (regression) [required]
    --task <kind>        classification | regression [default: classification]
    --folds <n>          Number of folds, 2..=20 [default: 5]
    --hidden <n>         Hidden width (single layer) [default: 32]
    --epochs <n>         Training epochs per fold [default: 50]
    --lr <rate>          Learning rate [default: 0.01]
    --batch-size <n>     Mini-batch size [default: 32]
    --seed <n>           Random seed [default: 42]
    --no-shuffle         Do not shuffle before splitting (regression:
                         contiguous blocks; classification stays stratified)

EXAMPLE:
    mm-ai-train cv --data examples/sample.csv --label label --folds 5
";

const EXPLAIN_HELP: &str = "\
mm-ai-train explain — permutation feature importance
Feature တစ်ခုချင်း shuffle လုပ်ပြီး model score ဘယ်လောက် ကျသွားလဲ တိုင်းပေးပါတယ်။

USAGE:
    mm-ai-train explain --model <model.gguf|model.bin|model.json> --data <file.csv> [options]

OPTIONS:
    --model <path>   Trained tabular MLP or ensemble GGUF bundle [required]
    --data <path>    CSV with feature + label/target columns [required]
                     (prefer held-out data the model did not train on)
    --label <col>    Label/target column [default: the model's label]
    --repeats <n>    Shuffles per feature, 1..=100 [default: 10]
    --seed <n>       Random seed [default: 42]
    --json           Print machine-readable JSON instead of a table

Importance = baseline score minus shuffled score (accuracy lost, or
RMSE gained for regression); share = fraction of total positive
importance. Correlated features mask each other, and importance is
model reliance, not causality.

EXAMPLE:
    mm-ai-train explain --model model.gguf --data heldout.csv
    mm-ai-train explain --model ensemble.gguf --data heldout.csv --json
";

const EVALUATE_HELP: &str = "\
mm-ai-train evaluate — held-out metrics and data drift
Model ကို held-out CSV နဲ့ တိုင်းပေးပါတယ် (accuracy / confusion / ROC AUC)။
--reference ပေးရင် feature drift (PSI) ပါ စစ်ပေးပါတယ်။

USAGE:
    mm-ai-train evaluate --model <model.gguf|model.bin|model.json> --data <file.csv> [options]

OPTIONS:
    --model <path>     Trained tabular MLP or ensemble GGUF bundle [required]
    --data <path>      CSV with feature + label/target columns [required]
                       (prefer held-out data the model did not train on)
    --label <col>      Label/target column(s), comma-separated for
                       multi-output regression [default: the model's]
    --reference <path> Reference CSV (e.g. training data) for drift
    --psi-bins <n>     PSI quantile bins, 2..=50 [default: 10]
    --calibration-bins <n>  Calibration bins, 2..=50 [default: 10]
    --json             Print machine-readable JSON instead of a table

Classification: accuracy, per-class precision/recall/F1, confusion
matrix, log loss, ROC AUC + PR AUC (average precision; chance =
class prevalence), Brier score, calibration bins + ECE.
Regression:
MAE/RMSE/R2. PSI bands are a heuristic rule of thumb, not a
statistical test; undefined metrics print n/a, never NaN.

EXAMPLE:
    mm-ai-train evaluate --model model.gguf --data heldout.csv
    mm-ai-train evaluate --model ensemble.gguf --data new.csv --reference train.csv --json
";

const PRUNE_HELP: &str = "\
mm-ai-train prune — magnitude pruning with a sparsity report
Weight အသေးဆုံးတွေကို zero လုပ်ပြီး sparsity report ထုတ်ပေးပါတယ်။

USAGE:
    mm-ai-train prune --model <model.gguf|model.bin|model.json> --out <path> --sparsity 0.5 [options]

OPTIONS:
    --model <path>   Trained tabular MLP or ensemble GGUF bundle [required]
    --out <path>     Pruned model to write, same format family [required]
    --sparsity <f>   Fraction of eligible weights to zero, 0..=0.95 [required]
    --scope <s>      global | per-layer [default: global]
    --data <path>    CSV for before/after metric (and fine-tune)
    --label <col>    Label/target column [default: the model's label]
    --epochs <n>     Masked fine-tune recovery epochs (needs --data)
    --lr <f>         Fine-tune learning rate [default: 0.01]
    --batch <n>      Fine-tune batch size [default: 32]
    --seed <n>       Random seed [default: 42]
    --quantize <q>   f32 | q8_0 | q4_0 (GGUF in+out only) [default: f32]
    --json           Print machine-readable JSON instead of a table

Only 2-D weight matrices are pruned; biases are never pruned.
Storage stays dense: sparsity alone does not shrink the file or
speed up prediction — GGUF quantization is what shrinks it.

EXAMPLE:
    mm-ai-train prune --model model.gguf --out pruned.gguf --sparsity 0.5 --data heldout.csv
    mm-ai-train prune --model ensemble.gguf --out pruned.gguf --sparsity 0.7 --data train.csv --epochs 20 --quantize q8_0
";

const DISTILL_HELP: &str = "\
mm-ai-train distill — distill a teacher into a single student MLP
Ensemble (သို့) model တစ်ခုရဲ့ အဖြေတွေကို student MLP တစ်ခုတည်းက
သင်ယူအောင် train ပေးပါတယ်။ File သေးပြီး predict မြန်လာပါတယ်။

USAGE:
    mm-ai-train distill --teacher <ensemble.gguf|model> --data <file.csv> --out <student.gguf> [options]

OPTIONS:
    --teacher <path>   Ensemble GGUF bundle or single tabular model [required]
    --data <path>      CSV transfer rows (labels optional) [required]
    --out <path>       Student model to write (.gguf/.json/.bin) [required]
    --temperature <f>  Soft-target temperature [default: 2]
    --alpha <f>        Weight on soft term, 0..=1 [default: 0.7]
    --hidden <n>       Student hidden size [default: 32]
    --epochs <n>       Training epochs [default: 100]
    --lr <f>           Learning rate [default: 0.01]
    --batch <n>        Batch size [default: 32]
    --seed <n>         Random seed [default: 42]
    --json             Print machine-readable JSON report

Classification only. Without labels the hard term is dropped and
the report says so (alpha_effective = 1). Student accuracy is
usually close to, not above, the teacher.

EXAMPLE:
    mm-ai-train distill --teacher ensemble.gguf --data rows.csv --out student.gguf
";

const ACTIVE_HELP: &str = "\
mm-ai-train active — active learning: pick rows to label next
Label မတပ်ရသေးတဲ့ row တွေထဲက model အမသေချာဆုံးတွေကို
အရင် label တပ်ဖို့ ရွေးပေးပါတယ်။

USAGE:
    mm-ai-train active --model <model|ensemble.gguf> --data <pool.csv> [options]

OPTIONS:
    --model <path>     Tabular MLP or ensemble GGUF bundle [required]
    --data <path>      CSV pool of (mostly) unlabeled rows [required]
    --top-k <n>        Rows to select [default: 20, or pool size if smaller]
    --strategy <s>     entropy | margin | least-confidence | disagreement
                       [default: entropy; disagreement needs ensemble]
    --out <path>       Write selected rows CSV (original columns kept)
    --json             Print machine-readable JSON instead of a table

Uncertainty scores are heuristics, not calibrated error
probabilities. Label the selected rows, add them to training
data, and retrain.

EXAMPLE:
    mm-ai-train active --model ensemble.gguf --data pool.csv --top-k 50 --out to-label.csv
";

const PREDICT_HELP: &str = "\
mm-ai-train predict — predict with a trained model
Train ပြီးသား model နဲ့ အဖြေခန့်မှန်းပေးပါတယ်။

USAGE:
    mm-ai-train predict --model <model.bin> (--input \"1.2,3.4\" | --data <file.csv>)

OPTIONS:
    --model <path>   Model file from `mm-ai-train train` [required]
    --input <values> One row of feature values, comma-separated,
                     in the model's feature order
    --data <path>    CSV file with the model's feature columns
                     (label column may be present; it is ignored)
    --format <kind>  text | json | csv [default: text, or by --predict-out extension]
    --predict-out <path>  Also save predictions to this file (any path;
                     .json/.csv extension picks the format unless --format given)
    --uncertainty    Also print entropy/margin/least-confidence per row
                     (classification only; heuristic, not calibrated)

EXAMPLE:
    mm-ai-train predict --model model.bin --input \"1.2,3.4\"
    mm-ai-train predict --model model.bin --data rows.csv --predict-out preds.json
";

const INSPECT_HELP: &str = "\
mm-ai-train inspect — show a trained model's metadata
Model ရဲ့ architecture, feature, class, training result တွေ ပြပေးပါတယ်။

USAGE:
    mm-ai-train inspect --model <model.bin|model.json|model.gguf>

OPTIONS:
    --model <path>   Model file from train / train-text / train-image [required]
                     (.bin, .json and .gguf are all accepted)
    --llama-compat <bool>  Text models only: for an mmte-gpt model,
                     print why it cannot be converted to a llama.cpp
                     `llama` GGUF (measured blockers); for a llama
                     model, confirm it already is that architecture
                     (see docs/en/09-llama-gguf.md)

EXAMPLE:
    mm-ai-train inspect --model model.bin
    mm-ai-train inspect --model qa-model.gguf
    mm-ai-train inspect --model qa-model.gguf --llama-compat true
";

const DEMO_HELP: &str = "\
mm-ai-train demo — XOR end-to-end demo (no files needed)
File မလိုဘဲ XOR problem ကို train ပြတဲ့ demo ပါ။

USAGE:
    mm-ai-train demo

Trains a tiny MLP on the XOR problem and checks the four expected
outputs. Takes no options. For the CNN version see demo-image;
for engine health checks see doctor.

EXAMPLE:
    mm-ai-train demo
";

const EXPORT_HELP: &str = "mm-ai-train export — convert a model file between binary, JSON and GGUF
Model file ကို bin ကနေ json (သို့) json ကနေ bin ပြောင်းပေးပါတယ်။

USAGE:
    mm-ai-train export --model <in.bin|in.json|in.gguf> --out <out.json|out.bin|out.gguf|out.onnx> [options]

OPTIONS:
    --model <path>      Model file to convert [required]
    --out <path>        Output file; the extension picks the format [required]
    --quantize <kind>   GGUF quantization: f32 | q8_0 | q4_0 [default: f32]
                        (needs a .gguf --out)
    --softmax <bool>    ONNX only: true appends Softmax so the graph outputs
                        classification probabilities [default: false]
    --format <kind>     Force the output format: onnx (instead of picking
                        it from the --out extension), or gguf-llama for a
                        llama-architecture GGUF (succeeds for llama models
                        trained with --arch llama, needs a .gguf --out;
                        refused with the measured blockers for mmte-gpt
                        models — see docs/en/09-llama-gguf.md)

The exported file is self-contained: weights + architecture + feature
names + normalization + output spec (classes / output names). predict,
inspect and bot can load either format.

EXAMPLE:
    mm-ai-train export --model my-model.bin --out my-model.json
    mm-ai-train export --model qa-model.bin --out qa-model.gguf
    mm-ai-train export --model qa-model.bin --out qa-model-q8.gguf --quantize q8_0
    mm-ai-train export --model model.bin --out model.onnx --softmax true

ONNX note: .onnx exports an MLP model as a standard ONNX graph
(ir 7, opset 13, Gemm + activation; --softmax appends Softmax for
classification probabilities, default is raw logits/regression).
Input is the raw feature vector in training order — feature
normalization/names are NOT in the graph, so apply the same
normalization as training (see inspect) before feeding it.
GPT/CNN models cannot export to ONNX yet. An ensemble GGUF bundle
exports to .gguf (honouring --quantize for the whole bundle) or to
ONNX as FIRST MEMBER ONLY, with a printed + embedded warning naming
the omitted members — that ONNX file is not the ensemble.

GGUF note: .gguf is the real GGUF v3 container. mmte-mlp/mmte-gpt/
mmte-cnn architectures are custom, so llama.cpp/other GGUF runners
will not run those files — this engine reads/writes them. A model
trained with `train-text --arch llama` is instead saved in the
llama.cpp `llama` architecture (verified in CI against a real
llama.cpp build; tiny models, tokenizer caveat in docs), and export
--quantize q8_0/q4_0 makes a smaller llama file. Llama models are
GGUF-native: exporting one to .bin/.json/.onnx is an error. Why an
mmte-gpt model cannot be converted: docs/en/09-llama-gguf.md
(inspect --llama-compat true).
";

const BOT_HELP: &str = "mm-ai-train bot — interactive prediction bot from a trained model
Train ပြီးသား model ကို bot အနေနဲ့ terminal မှာ စမ်းလို့ရပါတယ်။

USAGE:
    mm-ai-train bot --model <model.bin|model.json|model.gguf>

OPTIONS:
    --model <path>   Model file from `mm-ai-train train` [required]

The bot asks for each feature by name, one by one, and replies with the
prediction. You can also type all values comma-separated in feature order
at the first prompt. Type quit / exit (or EOF) to leave. No network, no API.

EXAMPLE:
    mm-ai-train bot --model my-model.json
    mm-ai-train bot --model ensemble.gguf   (averaged ensemble prediction)
";

const TRAIN_TEXT_HELP: &str = "\
mm-ai-train train-text — train a tiny GPT/llama language model on text
Text / Q&A data နဲ့ tiny GPT (သို့) tiny llama model train ပေးပါတယ်။

USAGE:
    mm-ai-train train-text --data <file.txt|file.jsonl|file.pdf> --out <model.bin> [options]

DATA:
    .txt    raw text (English, Myanmar, any UTF-8)
    .jsonl  one record per line: {\"text\": \"...\"} or
            {\"question\": \"...\", \"answer\": \"...\"} (Q&A template, for chat)
    .pdf    text is extracted first (simple PDFs; no OCR for scanned pages)

OPTIONS:
    --data <path>     Training file (.txt, .jsonl or .pdf) [required]
    --out <path>      Model file to write [default: text-model.bin]
                      .json writes human-readable JSON, .gguf writes GGUF v3
                      (custom mmte-gpt architecture; see export --help).
                      With --arch llama the --out must end in .gguf
                      (llama models are GGUF-native, no .bin/.json twin)
    --arch <name>     Text architecture: mmte (tiny GPT) | llama
                      (tiny llama-architecture model: RMSNorm, RoPE,
                      SwiGLU, no biases, saved as a llama.cpp-format
                      GGUF; verified in CI in real llama.cpp)
                      [default: mmte]
    --ffn-dim <n>     Llama only: SwiGLU hidden width
                      [default: 8*d-model/3 rounded up to a multiple of 8]
    --kv-heads <n>    Llama only: key/value heads for grouped-query
                      attention (must divide --heads) [default: --heads]
    --rope-theta <f>  Llama only: RoPE base frequency [default: 10000]
    --rms-eps <f>     Llama only: RMSNorm epsilon [default: 0.00001]
    --epochs <n>      Training epochs [default: 30]
    --layers <n>      Transformer blocks [default: 2]
    --heads <n>       Attention heads [default: 4]
    --d-model <n>     Model width (must divide by heads) [default: 64]
    --context <n>     Context length in tokens [default: 64]
    --vocab <n>       Byte-BPE vocabulary size [default: 512]
    --lr <rate>       Learning rate [default: 0.003]
    --seed <n>        Random seed [default: 42]
    --mask-prompt <true|false>
                      Q&A only: train loss on answer tokens only,
                      prompt masked out [default: true]
    --schedule <name> constant | cosine | warmup-cosine | step
                      [default: constant; --warmup > 0 implies warmup-cosine]
    --warmup <steps>  LR warmup optimizer steps [default: 0]
    --min-lr-ratio <f> LR floor as fraction of --lr [default: 0.1]
    --step-size <steps> Step-decay interval [default: total steps / 3]
    --gamma <f>       Step-decay factor [default: 0.5]
    --clip <f>        Gradient clipping max norm, 0 = off [default: 1.0]
    --augment         Add augmented copies of each training document
                      (word dropout/swap; Q&A: question only, answer
                      verbatim; numeric tokens protected)
    --aug-copies <n>  Extra copies per document [default: 1, max 16;
                      implies --augment]
    --aug-dropout <f> Word dropout rate 0..=1 [default: 0.05]
    --aug-swap <f>    Adjacent word swap rate 0..=1 [default: 0.02]
    --tied-embeddings [true|false]
                      Share token embedding and output head (fewer
                      parameters; llama GGUF omits output.weight)
                      [default: false]
    --checkpoint-out <path>
                      Save resumable training checkpoint (optimizer +
                      RNG + epoch state; separate .ckpt file, GGUF
                      cannot carry resume state)
    --resume <path>   Continue from a --checkpoint-out checkpoint;
                      --epochs counts additional epochs, arch/config
                      come from the checkpoint (exact resume needs
                      the same data)
    --config <path>   Config file with default option values (key=value;
                      see `mm-ai-train train --help`, or MM_AI_TRAIN_CONFIG)

EXAMPLE:
    mm-ai-train train-text --data examples/qa.jsonl --epochs 60 --out qa-model.bin
    mm-ai-train chat --model qa-model.bin
    mm-ai-train train-text --arch llama --data examples/qa.jsonl --epochs 60 --out qa-llama.gguf
    mm-ai-train chat --model qa-llama.gguf
";

const GENERATE_HELP: &str = "\
mm-ai-train generate — generate text from a trained text model
Train ပြီးသား text model ကနေ text ဆက်ရေးပေးပါတယ်။

USAGE:
    mm-ai-train generate --model <model.bin> --prompt \"...\" [options]

OPTIONS:
    --model <path>       Text model from train-text (.bin/.json/.gguf;
                         mmte-gpt and llama .gguf models both load) [required]
    --prompt <text>      Starting text [required]
    --tokens <n>         Max new tokens [default: 80]
    --temperature <t>    0 = greedy, higher = more random [default: 0.8]
    --top-k <n>          Sample from top-k tokens, 0 = off [default: 40]
    --top-p <f>          Nucleus sampling mass in (0, 1], 1 = off
                         [default: 1.0]
    --repetition-penalty <f>
                         Penalize repeating seen tokens, 1 = off,
                         > 1 discourages repeats [default: 1.0]
    --seed <n>           Random seed [default: 42]

EXAMPLE:
    mm-ai-train generate --model text-model.bin --prompt \"The engine\"
";

const CHAT_HELP: &str = "\
mm-ai-train chat — chat with a Q&A text model
Q&A data နဲ့ train ထားတဲ့ model ကို chat bot အနေနဲ့ စမ်းလို့ရပါတယ်။

USAGE:
    mm-ai-train chat --model <model.bin> [options]

Type a question, the model answers. Type quit / exit (or EOF) to leave.
Works best with a model trained on {\"question\": .., \"answer\": ..} JSONL.

OPTIONS:
    --model <path>       Text model from train-text (.bin/.json/.gguf;
                         mmte-gpt and llama .gguf models both load) [required]
    --tokens <n>         Max answer tokens [default: 80]
    --temperature <t>    0 = greedy, higher = more random [default: 0.7]
    --top-k <n>          Sample from top-k tokens, 0 = off [default: 40]
    --top-p <f>          Nucleus sampling mass in (0, 1], 1 = off
                         [default: 1.0]
    --repetition-penalty <f>
                         Penalize repeating seen tokens, 1 = off,
                         > 1 discourages repeats [default: 1.0]
    --seed <n>           Random seed [default: 42]

EXAMPLE:
    mm-ai-train chat --model qa-model.bin
    mm-ai-train chat --model qa-model.bin --temperature 0
";

const TRAIN_IMAGE_HELP: &str = "\
mm-ai-train train-image — train a small CNN on grayscale images
Image folder တွေကနေ CNN model train ပေးပါတယ်။

USAGE:
    mm-ai-train train-image --data <folder> --out <model.bin> [options]

DATA (folder-per-class, .png/.jpg/.jpeg/.pgm/.ppm images — formats may
be mixed, converted to grayscale and resized to --size; baseline JPEG):
    data/
      circle/   img001.png ...
      square/   ...
      triangle/ ...

OPTIONS:
    --data <folder>   Dataset folder, one sub-folder per class [required]
    --out <path>      Model file to write [default: image-model.bin]
                      .json extension writes human-readable JSON
    --epochs <n>      Training epochs [default: 30]
    --size <n>        Square input size, images resized to n x n [default: 16]
    --channels <a,b>  Conv channels, e.g. 8,16 [default: 8,16]
    --classes <names> Custom class names, comma-separated, in alphabetical
                      folder order (count must match the class folders)
    --val-split <f>   Held-out fraction per class for validation accuracy
                      [default: 0.2; 0 disables, small classes stay in train]
    --lr <rate>       Learning rate [default: 0.005]
    --batch <n>       Batch size [default: 32]
    --seed <n>        Random seed [default: 42]
    --augment         Augment the training split only (flip/shift/
                      brightness/contrast/rotate/crop; validation
                      images are never augmented). Caution: flipping
                      changes meaning for chiral classes (digits,
                      letters, left vs right) — do not use there.
    --aug-copies <n>  Augmented copies per training image, 1..=16
                      [default: 3; implies --augment]
    --config <path>   Config file with default option values (key=value;
                      see `mm-ai-train train --help`, or MM_AI_TRAIN_CONFIG)

EXAMPLE:
    mm-ai-train train-image --data data/shapes --epochs 30 --out shapes.bin
    mm-ai-train train-image --data data/shapes --augment --aug-copies 3 --out shapes.bin
    mm-ai-train predict-image --model shapes.bin --input test.pgm
";

const PREDICT_IMAGE_HELP: &str = "\
mm-ai-train predict-image — predict an image's class with a CNN model
Train ပြီးသား CNN model နဲ့ image class ခန့်မှန်းပေးပါတယ်။

USAGE:
    mm-ai-train predict-image --model <model.bin> --input <img.png|img.jpg|img.pgm|img.ppm>

The image (PNG/baseline JPEG/PGM/PPM) is converted to grayscale
(alpha composited onto white) and resized to the model's input size.

OPTIONS:
    --model <path>   CNN model from `mm-ai-train train-image` [required]
    --input <path>   Image file (.png/.jpg/.jpeg/.pgm/.ppm) [required]

EXAMPLE:
    mm-ai-train predict-image --model shapes.bin --input test.pgm
";

const DEMO_IMAGE_HELP: &str = "\
mm-ai-train demo-image — synthetic shapes CNN demo (no dataset needed)
Dataset မလိုဘဲ circle/square/triangle shapes ကို CNN train ပြတဲ့ demo ပါ။

USAGE:
    mm-ai-train demo-image [--epochs <n>] [--seed <n>] [--out <model.bin>]

Generates synthetic shape images, trains a CNN, and reports accuracy on
held-out generated shapes. --out also saves the trained model.

OPTIONS:
    --epochs <n>  Training epochs [default: 25]
    --seed <n>    Random seed [default: 42]
    --out <path>  Also save the trained model to this file
    --config <path> Config file with default option values (key=value;
                  see `mm-ai-train train --help`, or MM_AI_TRAIN_CONFIG)

EXAMPLE:
    mm-ai-train demo-image --epochs 25 --out shapes.bin
    mm-ai-train predict-image --model shapes.bin --input test.pgm
";

const TRAIN_AUDIO_HELP: &str = "\
mm-ai-train train-audio — train a log-mel audio classifier on WAV/FLAC folders
WAV/FLAC folder တွေကနေ audio classification model train ပေးပါတယ်။

USAGE:
    mm-ai-train train-audio --data <folder> --out <model.gguf> [options]

DATA (folder-per-class, .wav/.flac files — WAV PCM/float or native FLAC
(own decoder, CRC checked), mono/stereo downmix; MP3/OGG/M4A convert first):
    data/
      cat/  clip001.wav ...
      dog/  ...

Features: own FFT -> 40-bin log-mel -> mean+std (80 dims) -> MLP.
Whole-clip features: sound order inside a clip is mostly lost;
this is classification, not transcription/streaming.

OPTIONS:
    --data <folder>   Dataset folder, one sub-folder per class [required]
    --out <path>      GGUF model file [default: audio-model.gguf]
    --epochs <n>      Training epochs [default: 60]
    --hidden <sizes>  Hidden layers, e.g. 64,32 [default: 32]
    --val-split <f>   Held-out fraction per class [default: 0.2]
    --lr <rate>       Learning rate [default: 0.01]
    --seed <n>        Random seed [default: 42]
    --augment         Add augmented copies of TRAIN clips only (noise,
                      gain, time-stretch, pitch-shift, time-shift;
                      validation clips are never augmented)
    --aug-copies <n>  Augmented copies per train clip [default: 2, max 10]

EXAMPLE:
    mm-ai-train train-audio --data sounds --out sounds.gguf --augment
    mm-ai-train predict-audio --model sounds.gguf --input test.wav
";

const PREDICT_AUDIO_HELP: &str = "\
mm-ai-train predict-audio — predict a WAV/FLAC file's class
Train ပြီးသား audio model နဲ့ WAV/FLAC file class ခန့်မှန်းပေးပါတယ်။

USAGE:
    mm-ai-train predict-audio --model <model.gguf> --input <file.wav|.flac>

OPTIONS:
    --model <path>   Audio GGUF from `mm-ai-train train-audio` [required]
    --input <path>   WAV or FLAC file [required]

EXAMPLE:
    mm-ai-train predict-audio --model sounds.gguf --input test.wav
";

const DEMO_AUDIO_HELP: &str = "\
mm-ai-train demo-audio — synthetic tones audio demo (no dataset needed)
Dataset မလိုဘဲ low/mid/high tones ကို train ပြတဲ့ demo ပါ။

USAGE:
    mm-ai-train demo-audio [--epochs <n>] [--seed <n>] [--out <model.gguf>]

OPTIONS:
    --epochs <n>  Training epochs [default: 150]
    --seed <n>    Random seed [default: 42]
    --out <path>  Also save the trained model (GGUF)

EXAMPLE:
    mm-ai-train demo-audio --out tones.gguf
";

const TRAIN_FORECAST_HELP: &str = "\
mm-ai-train train-forecast — train a time-series forecast model
CSV time-series ကနေ နောက်တန်ဖိုးတွေ ခန့်မှန်းတဲ့ model train ပေးပါတယ်။

USAGE:
    mm-ai-train train-forecast --data <file.csv> --out <model.gguf> [options]

DATA: one numeric column (header optional), or pick a column with
--column <name>. --model mlp (default) is a window MLP; --model gru
is a single-layer GRU read one value per step (BPTT, slower).
Both: last --window values predict next --horizon. Validation is
the most recent segment; MAE/RMSE are compared with a naive
last-value baseline. Training also calibrates 80/90/95 prediction
intervals from the held-out validation residuals (split-conformal
style; coverage is approximate, not guaranteed — overlapping windows
break exact exchangeability). Use predict-forecast --interval 90.

Multivariate: --columns a,b,c --target a reads several columns; the
model sees the last --window steps of every column and predicts the
next --horizon values of the target column ONLY (the other columns
are inputs, not forecast). Column names are stored in the GGUF.

--future-exog (multivariate; --model mlp or gru): the model also
reads the KNOWN future values of the non-target columns over the
horizon (e.g. planned price, weather forecast). The MLP takes them
as extra inputs; the GRU sequence continues over the horizon with
those values (target slot = training mean, unknown). Predicting
then requires those values: predict-forecast --future-data
<future.csv>.

OPTIONS:
    --data <path>     CSV file [required]
    --column <name>   Numeric column name (multi-column CSV)
    --columns <names> Multivariate input columns, comma-separated
    --target <name>   Multivariate target column (one of --columns)
    --future-exog     Also use known future non-target values
    --out <path>      GGUF model file [default: forecast-model.gguf]
    --window <n>      Past values per input [default: 24]
    --horizon <n>     Future values to predict [default: 6]
    --epochs <n>      Training epochs [default: 100]
    --model <kind>    mlp or gru [default: mlp]
    --hidden <sizes>  MLP layers [64,32] / GRU width [32]
    --lr <rate>       Learning rate [default: 0.01]
    --seed <n>        Random seed [default: 42]

EXAMPLE:
    mm-ai-train train-forecast --data sales.csv --column sales --out sales.gguf
    mm-ai-train train-forecast --data sales.csv --model gru --out sales-gru.gguf
    mm-ai-train train-forecast --data sales.csv --columns sales,temp,rain --target sales --out sales-multi.gguf
    mm-ai-train train-forecast --data sales.csv --columns sales,temp --target sales --future-exog --out sales-future.gguf
    mm-ai-train train-forecast --data sales.csv --columns sales,temp --target sales --future-exog --model gru --out sales-future-gru.gguf
    mm-ai-train predict-forecast --model sales.gguf --data sales.csv --column sales --interval 90
";

const PREDICT_FORECAST_HELP: &str = "\
mm-ai-train predict-forecast — forecast the next values
Train ပြီးသား forecast model နဲ့ နောက်တန်ဖိုးတွေ ခန့်မှန်းပေးပါတယ်။

USAGE:
    mm-ai-train predict-forecast --model <model.gguf> --input \"v1,v2,...\"
    mm-ai-train predict-forecast --model <model.gguf> --data <file.csv> [--column <name>]

--input takes the most recent values (at least the model's window),
comma-separated. --data reads the series from CSV and uses its tail.
A multivariate model (trained with --columns) needs --data: the CSV
must carry the model's stored columns (or name them with --columns);
--input alone cannot supply several columns.

--interval 80|90|95 also prints a calibrated prediction interval per
step: point [lower, upper]. Coverage is approximate (see
train-forecast). A model saved before intervals existed has no
calibration: --interval on it errors — retrain to get intervals.

A --future-exog model additionally needs --future-data <future.csv>:
header row with exactly the non-target column names and exactly
--horizon data rows of their known future values.

OPTIONS:
    --model <path>   Forecast GGUF from `train-forecast` [required]
    --input <vals>   Recent values, comma-separated (univariate only)
    --data <path>    CSV file to take recent values from
    --column <name>  Numeric column name for --data (univariate)
    --columns <names> Column names for --data (multivariate;
                      default: the model's stored columns)
    --interval <lvl>  Prediction interval level: 80, 90, or 95
    --future-data <path> Known future exogenous values CSV
                      (future-exog models; header + horizon rows)

EXAMPLE:
    mm-ai-train predict-forecast --model sales.gguf --input \"10,12,11,13\"
    mm-ai-train predict-forecast --model sales-multi.gguf --data sales.csv --interval 90
    mm-ai-train predict-forecast --model sales-future.gguf --data sales.csv --future-data future.csv --interval 90
";

const TABLES_HELP: &str = "\
mm-ai-train tables — list tables and columns in a SQLite database file
SQLite database file ထဲက table နဲ့ column တွေ ပြပေးပါတယ်။

USAGE:
    mm-ai-train tables --data <file.db>

OPTIONS:
    --data <path>   SQLite database file [required]

EXAMPLE:
    mm-ai-train tables --data data.db
    mm-ai-train train --data data.db --table samples --label label
";

const EXTRACT_PDF_HELP: &str = "\
mm-ai-train extract-pdf — extract text from a PDF file
PDF file ကနေ text ထုတ်ပေးပါတယ်။ Scanned/image PDF တွေတော့ OCR မပါလို့ မရပါဘူး။

USAGE:
    mm-ai-train extract-pdf --input <file.pdf> [--out <file.txt>]

OPTIONS:
    --input <path>  PDF file [required]
    --out <path>    Write text to this file (default: print to terminal)

EXAMPLE:
    mm-ai-train extract-pdf --input notes.pdf --out notes.txt
    mm-ai-train train-text --data notes.pdf --out text-model.bin
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

const SERVE_HELP: &str = "mm-ai-train serve — web chat server for a trained model
Model ကို web chat page အဖြစ် ဖွင့်ပေးပါတယ်။

USAGE:
    mm-ai-train serve --model <model.bin|json|gguf> [--host 127.0.0.1] [--port 8080]

OPTIONS:
    --model <path>   Model file to serve (.bin/.json/.gguf; llama
                     .gguf text models serve like mmte-gpt ones) [required]
    --host <addr>    Bind address [default: 127.0.0.1]
    --port <n>       Bind port [default: 8080]

Open http://127.0.0.1:8080 in a browser. Text models chat, MLP models
predict from feature inputs. API: GET /api/info, POST /api/chat,
POST /api/predict. Default bind is localhost only; --host 0.0.0.0 exposes
it on your network with NO auth/TLS — use a reverse proxy for public use.

EXAMPLE:
    mm-ai-train serve --model qa-model.gguf --port 8080
";

const TELEGRAM_HELP: &str = "mm-ai-train telegram — Telegram bot for a trained model
Model ကို Telegram bot အဖြစ် သုံးနိုင်ပါတယ်။

USAGE:
    mm-ai-train telegram --model <model.bin|json|gguf> [--token <TOKEN>] [--api-base <URL>]

OPTIONS:
    --model <path>    Model file for the bot (.bin/.json/.gguf; llama
                      .gguf text models work like mmte-gpt ones) [required]
    --token <token>   Bot token from @BotFather (or TELEGRAM_BOT_TOKEN)
    --api-base <url>  Telegram API base URL (for a local Bot API server)

Token from @BotFather; pass --token or set TELEGRAM_BOT_TOKEN (preferred,
keeps it out of shell history). Requires system curl for HTTPS.
Text models answer questions; MLP models predict from comma-separated
feature values. /start and /help are supported.

EXAMPLE:
    TELEGRAM_BOT_TOKEN=123:abc mm-ai-train telegram --model qa-model.gguf
";

const DOCTOR_HELP: &str = "\
mm-ai-train doctor — check engine version, features and self-checks
Engine version, ရနိုင်တဲ့ feature တွေနဲ့ self-check ရလဒ်တွေ ပြပေးပါတယ်။

USAGE:
    mm-ai-train doctor

Runs real checks (MLP training, GPT generate, GGUF round-trip, Myanmar
tokenizer, CNN forward) and prints PASS/FAIL with timings. Exit code is
non-zero if any self-check fails. No files or network needed.

EXAMPLE:
    mm-ai-train doctor
";

const BENCH_HELP: &str = "\
mm-ai-train bench — measure engine speed on this machine
ဒီ machine မှာ engine speed ကို တိုင်းပေးပါတယ်။

USAGE:
    mm-ai-train bench [--quick | --full]

OPTIONS:
    --quick   Fewer repeats, finishes in about a second (release build)
    --full    More repeats for stabler numbers [default]

Tiny randomly-initialized models on fixed synthetic data; setup and a
warmup run are excluded, rates come from the median repeat. Use a
release build for meaningful numbers (debug builds are much slower).

EXAMPLE:
    mm-ai-train bench --quick
    mm-ai-train bench --full
";

const COMPLETIONS_HELP: &str = "\
mm-ai-train completions — print a shell completion script
Bash/zsh/fish အတွက် tab-completion script ထုတ်ပေးပါတယ်။

USAGE:
    mm-ai-train completions <bash|zsh|fish>

Prints the completion script for that shell to stdout, covering every
subcommand and flag. Save it where your shell looks for completions:

EXAMPLE:
    # bash
    mm-ai-train completions bash > ~/.local/share/bash-completion/completions/mm-ai-train
    # zsh (then restart zsh, or run: compinit)
    mm-ai-train completions zsh > \"${fpath[1]}/_mm-ai-train\"
    # fish
    mm-ai-train completions fish > ~/.config/fish/completions/mm-ai-train.fish

Regenerate the script after upgrading mm-ai-train so new subcommands
and flags show up. Version အသစ်တင်ပြီးရင် script ကို ပြန်ထုတ်ပါ။
";

fn cmd_doctor() -> std::result::Result<(), String> {
    let report = doctor();
    println!("{report}");
    if report.all_passed() {
        Ok(())
    } else {
        Err("doctor self-checks failed (see FAIL lines above)".to_string())
    }
}

fn cmd_bench(rest: &[String]) -> std::result::Result<(), String> {
    let mut quick = false;
    for arg in rest {
        match arg.as_str() {
            "--quick" => quick = true,
            "--full" => quick = false,
            other => {
                return Err(format!(
                    "bench: unknown option {other} (try --quick or --full)"
                ))
            }
        }
    }
    let report = bench(quick);
    println!("{report}");
    if report.all_ok() {
        Ok(())
    } else {
        Err("bench failed (see FAIL lines above)".to_string())
    }
}

/// Build an LR schedule from CLI flags. `total_steps` is the planned
/// number of optimizer updates. Returns None when the user gave no
/// schedule flags at all (caller may fall back to a stored schedule).
fn schedule_from_options(
    options: &HashMap<String, String>,
    total_steps: u64,
) -> Result<Option<LrSchedule>> {
    let warmup: u64 = parse_or(options, "warmup", 0).map_err(to_engine_error)?;
    let name = options.get("schedule").map(|s| s.as_str());
    if name.is_none() && warmup == 0 {
        return Ok(None);
    }
    let min_ratio: f32 = parse_or(options, "min-lr-ratio", 0.1).map_err(to_engine_error)?;
    let schedule = match name {
        None | Some("warmup-cosine") if warmup > 0 => {
            LrSchedule::warmup_cosine(warmup, total_steps.max(warmup + 1), min_ratio)?
        }
        Some("constant") => LrSchedule::Constant,
        Some("cosine") => LrSchedule::cosine(total_steps.max(1), min_ratio)?,
        None | Some("warmup-cosine") => {
            return Err(to_engine_error(
                "--schedule warmup-cosine needs --warmup <steps>".into(),
            ))
        }
        Some("step") => {
            let step_size: u64 = parse_or(options, "step-size", (total_steps / 3).max(1))
                .map_err(to_engine_error)?;
            let gamma: f32 = parse_or(options, "gamma", 0.5).map_err(to_engine_error)?;
            LrSchedule::step_decay(step_size, gamma, min_ratio)?
        }
        Some(other) => {
            return Err(to_engine_error(format!(
                "unknown --schedule {other:?} (use constant, cosine, warmup-cosine or step)"
            )))
        }
    };
    Ok(Some(schedule))
}

fn run(args: &[String]) -> std::result::Result<(), String> {
    let Some(command) = args.first() else {
        print!("{MAIN_HELP}");
        return Ok(());
    };
    let rest = &args[1..];
    let wants_help = rest.iter().any(|a| a == "--help" || a == "-h");
    match command.as_str() {
        "--help" | "-h" | "help" => {
            print!("{MAIN_HELP}");
            Ok(())
        }
        "--version" | "-V" | "version" => {
            println!("mm-ai-train {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "tables" if wants_help => {
            print!("{TABLES_HELP}");
            Ok(())
        }
        "extract-pdf" if wants_help => {
            print!("{EXTRACT_PDF_HELP}");
            Ok(())
        }
        "train" if wants_help => {
            print!("{TRAIN_HELP}");
            Ok(())
        }
        "tune" if wants_help => {
            print!("{TUNE_HELP}");
            Ok(())
        }
        "cv" if wants_help => {
            print!("{CV_HELP}");
            Ok(())
        }
        "explain" if wants_help => {
            print!("{EXPLAIN_HELP}");
            Ok(())
        }
        "evaluate" if wants_help => {
            print!("{EVALUATE_HELP}");
            Ok(())
        }
        "prune" if wants_help => {
            print!("{PRUNE_HELP}");
            Ok(())
        }
        "distill" if wants_help => {
            print!("{DISTILL_HELP}");
            Ok(())
        }
        "active" if wants_help => {
            print!("{ACTIVE_HELP}");
            Ok(())
        }
        "train-text" if wants_help => {
            print!("{TRAIN_TEXT_HELP}");
            Ok(())
        }
        "generate" if wants_help => {
            print!("{GENERATE_HELP}");
            Ok(())
        }
        "chat" if wants_help => {
            print!("{CHAT_HELP}");
            Ok(())
        }
        "train-image" if wants_help => {
            print!("{TRAIN_IMAGE_HELP}");
            Ok(())
        }
        "predict-image" if wants_help => {
            print!("{PREDICT_IMAGE_HELP}");
            Ok(())
        }
        "demo-image" if wants_help => {
            print!("{DEMO_IMAGE_HELP}");
            Ok(())
        }
        "train-audio" if wants_help => {
            print!("{TRAIN_AUDIO_HELP}");
            Ok(())
        }
        "predict-audio" if wants_help => {
            print!("{PREDICT_AUDIO_HELP}");
            Ok(())
        }
        "demo-audio" if wants_help => {
            print!("{DEMO_AUDIO_HELP}");
            Ok(())
        }
        "train-forecast" if wants_help => {
            print!("{TRAIN_FORECAST_HELP}");
            Ok(())
        }
        "predict-forecast" if wants_help => {
            print!("{PREDICT_FORECAST_HELP}");
            Ok(())
        }
        "predict" if wants_help => {
            print!("{PREDICT_HELP}");
            Ok(())
        }
        "inspect" if wants_help => {
            print!("{INSPECT_HELP}");
            Ok(())
        }
        "export" if wants_help => {
            print!("{EXPORT_HELP}");
            Ok(())
        }
        "bot" if wants_help => {
            print!("{BOT_HELP}");
            Ok(())
        }
        "serve" if wants_help => {
            print!("{SERVE_HELP}");
            Ok(())
        }
        "telegram" if wants_help => {
            print!("{TELEGRAM_HELP}");
            Ok(())
        }
        "demo" if wants_help => {
            print!("{DEMO_HELP}");
            Ok(())
        }
        "doctor" if wants_help => {
            print!("{DOCTOR_HELP}");
            Ok(())
        }
        "bench" if wants_help => {
            print!("{BENCH_HELP}");
            Ok(())
        }
        "completions" if wants_help => {
            print!("{COMPLETIONS_HELP}");
            Ok(())
        }
        "train" => cmd_train(rest).map_err(|e| e.to_string()),
        "tune" => cmd_tune(rest).map_err(|e| e.to_string()),
        "cv" => cmd_cv(rest).map_err(|e| e.to_string()),
        "explain" => cmd_explain(rest).map_err(|e| e.to_string()),
        "evaluate" => cmd_evaluate(rest).map_err(|e| e.to_string()),
        "prune" => cmd_prune(rest).map_err(|e| e.to_string()),
        "distill" => cmd_distill(rest).map_err(|e| e.to_string()),
        "active" => cmd_active(rest).map_err(|e| e.to_string()),
        "tables" => cmd_tables(rest).map_err(|e| e.to_string()),
        "extract-pdf" => cmd_extract_pdf(rest).map_err(|e| e.to_string()),
        "train-text" => cmd_train_text(rest).map_err(|e| e.to_string()),
        "generate" => cmd_generate(rest).map_err(|e| e.to_string()),
        "chat" => cmd_chat(rest).map_err(|e| e.to_string()),
        "train-image" => cmd_train_image(rest).map_err(|e| e.to_string()),
        "predict-image" => cmd_predict_image(rest).map_err(|e| e.to_string()),
        "demo-image" => cmd_demo_image(rest).map_err(|e| e.to_string()),
        "train-audio" => cmd_train_audio(rest).map_err(|e| e.to_string()),
        "predict-audio" => cmd_predict_audio(rest).map_err(|e| e.to_string()),
        "demo-audio" => cmd_demo_audio(rest).map_err(|e| e.to_string()),
        "train-forecast" => cmd_train_forecast(rest).map_err(|e| e.to_string()),
        "predict-forecast" => cmd_predict_forecast(rest).map_err(|e| e.to_string()),
        "predict" => cmd_predict(rest).map_err(|e| e.to_string()),
        "inspect" => cmd_inspect(rest).map_err(|e| e.to_string()),
        "export" => cmd_export(rest).map_err(|e| e.to_string()),
        "bot" => cmd_bot(rest).map_err(|e| e.to_string()),
        "serve" => cmd_serve(rest).map_err(|e| e.to_string()),
        "telegram" => cmd_telegram(rest).map_err(|e| e.to_string()),
        "demo" => cmd_demo().map_err(|e| e.to_string()),
        "doctor" => cmd_doctor(),
        "bench" => cmd_bench(rest),
        "completions" => cmd_completions(rest),
        other => Err(format!("unknown command {other:?}\n\n{MAIN_HELP}")),
    }
}

/// `mm-ai-train completions <bash|zsh|fish>`: print the generated
/// completion script for that shell (see `cli/completions.rs`).
fn cmd_completions(rest: &[String]) -> std::result::Result<(), String> {
    match rest {
        [shell] => match completions::generate(shell) {
            Some(script) => {
                print!("{script}");
                Ok(())
            }
            None => Err(format!(
                "completions: unknown shell {shell:?} (use {})\n\n{COMPLETIONS_HELP}",
                completions::SHELLS.join(", ")
            )),
        },
        [] => Err(format!(
            "completions: missing shell (use {})\n\n{COMPLETIONS_HELP}",
            completions::SHELLS.join(", ")
        )),
        _ => Err(format!(
            "completions: expected exactly one shell argument\n\n{COMPLETIONS_HELP}"
        )),
    }
}

/// Commands that accept `--config` (see `cli/config.rs`). Also the
/// valid `[section]` names inside a config file.
const CONFIG_COMMANDS: &[&str] = &["train", "train-text", "train-image", "demo-image"];

/// Like [`parse_options`], plus `--config <path>` support: default
/// option values are read from the config file (or the file named by
/// `MM_AI_TRAIN_CONFIG`), and command-line flags override them.
/// `--resume` is the one flag that cannot come from a config file.
fn parse_options_with_config(
    args: &[String],
    command: &str,
    allowed: &[&str],
) -> std::result::Result<HashMap<String, String>, String> {
    let (config_path, rest) = config::extract_config_arg(args)?;
    let config_path = config_path.or_else(|| {
        std::env::var("MM_AI_TRAIN_CONFIG")
            .ok()
            .filter(|v| !v.trim().is_empty())
    });
    let mut options = match &config_path {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("cannot read config file {path:?}: {e}"))?;
            let parsed = config::parse_config(&text, path, CONFIG_COMMANDS)?;
            let (values, ignored) = parsed.values_for(command, allowed, &["resume"], path)?;
            if !ignored.is_empty() {
                eprintln!(
                    "warning: config {path}: ignoring key(s) {} \
                     (not {command} options; put command-specific keys \
                     in a [{command}] section)",
                    ignored.join(", ")
                );
            }
            println!(
                "config: {path} ({} setting(s) for {command}; command-line flags override)",
                values.len()
            );
            values
        }
        None => HashMap::new(),
    };
    // Command-line flags win over config values.
    options.extend(parse_options(&rest, allowed)?);
    Ok(options)
}

/// Parse `--key value` and `--key=value` options; reject unknown keys.
fn parse_options(
    args: &[String],
    allowed: &[&str],
) -> std::result::Result<HashMap<String, String>, String> {
    let mut options = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        let Some(stripped) = arg.strip_prefix("--") else {
            return Err(format!(
                "unexpected argument {arg:?} (options start with --)"
            ));
        };
        let (key, value) = match stripped.split_once('=') {
            Some((key, value)) => (key.to_string(), value.to_string()),
            None => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| format!("option --{stripped} needs a value"))?;
                i += 1;
                (stripped.to_string(), value.clone())
            }
        };
        if !allowed.contains(&key.as_str()) {
            return Err(format!("unknown option --{key}"));
        }
        options.insert(key, value);
        i += 1;
    }
    Ok(options)
}

fn required<'a>(
    options: &'a HashMap<String, String>,
    key: &str,
) -> std::result::Result<&'a str, String> {
    options
        .get(key)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("missing required option --{key}"))
}

fn parse_or<T: std::str::FromStr>(
    options: &HashMap<String, String>,
    key: &str,
    default: T,
) -> std::result::Result<T, String> {
    match options.get(key) {
        Some(raw) => raw
            .parse::<T>()
            .map_err(|_| format!("option --{key} value {raw:?} is not valid")),
        None => Ok(default),
    }
}

fn split_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Extract a boolean flag (`--name`, `--name=true/false`) from raw
/// args before [`parse_options`], which expects every flag to carry
/// a value. Returns (present-and-true, remaining args).
fn extract_bool_flag(
    args: &[String],
    name: &str,
) -> std::result::Result<(bool, Vec<String>), String> {
    let mut present = false;
    let mut rest = Vec::with_capacity(args.len());
    for arg in args {
        if arg == &format!("--{name}") {
            present = true;
        } else if let Some(value) = arg.strip_prefix(&format!("--{name}=")) {
            present = match value {
                "true" | "yes" | "1" => true,
                "false" | "no" | "0" => false,
                other => return Err(format!("--{name} takes true or false, got {other:?}")),
            };
        } else {
            rest.push(arg.clone());
        }
    }
    Ok((present, rest))
}

// -------------------------------------------------------------------- tune

fn cmd_tune(args: &[String]) -> Result<()> {
    let (log_uniform_lr, args) =
        extract_bool_flag(args, "log-uniform-lr").map_err(to_engine_error)?;
    let options = parse_options(
        &args,
        &[
            "data",
            "label",
            "task",
            "search",
            "trials",
            "lrs",
            "hidden",
            "epochs",
            "val-fraction",
            "seed",
            "batch-size",
            "lr-range",
            "activation",
            "out",
        ],
    )
    .map_err(to_engine_error)?;
    let data_path = required(&options, "data")
        .map_err(to_engine_error)?
        .to_string();
    let label = required(&options, "label")
        .map_err(to_engine_error)?
        .to_string();
    let regression = match options.get("task").map(|s| s.as_str()) {
        None | Some("classification") => false,
        Some("regression") => true,
        Some(other) => {
            return Err(to_engine_error(format!(
                "unknown --task {other:?} (use classification or regression)"
            )))
        }
    };
    let extension = Path::new(&data_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if extension != "csv" {
        return Err(to_engine_error(format!(
            "tune reads CSV data; {data_path:?} is not a .csv file \
             (use `train` for JSONL/SQLite)"
        )));
    }
    // Reuse the train CSV loader: for regression the --label value
    // names the target column(s).
    let mut load_options = options.clone();
    if regression {
        load_options.insert("target".to_string(), label.clone());
    }
    let (dataset, feature_names, label_name, class_names) =
        load_csv(&data_path, &load_options, regression)?;
    let output_names: Vec<String> = if regression {
        split_list(&label_name)
    } else {
        Vec::new()
    };

    // Same standardization as `train`: tune on standardized data and
    // carry the stats into the saved model file.
    let (mean, std) = standardization_stats(dataset.inputs());
    let (target_mean, target_std) = if regression {
        standardization_stats(dataset.targets())
    } else {
        (Vec::new(), Vec::new())
    };
    let standardized = standardize_dataset(&dataset, &mean, &std, &target_mean, &target_std)?;

    let parse_list = |key: &str, default: &str| -> Vec<String> {
        split_list(options.get(key).map(|s| s.as_str()).unwrap_or(default))
    };
    let lrs: Vec<f32> = parse_list("lrs", "0.001,0.01,0.05")
        .iter()
        .map(|s| {
            s.parse::<f32>()
                .map_err(|_| to_engine_error(format!("--lrs value {s:?} is not a number")))
        })
        .collect::<Result<Vec<_>>>()?;
    let hidden_sizes: Vec<usize> = parse_list("hidden", "16,32")
        .iter()
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| to_engine_error(format!("--hidden value {s:?} is not a size")))
        })
        .collect::<Result<Vec<_>>>()?;
    let epochs_list: Vec<usize> = parse_list("epochs", "50")
        .iter()
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| to_engine_error(format!("--epochs value {s:?} is not a count")))
        })
        .collect::<Result<Vec<_>>>()?;
    let lr_range = match options.get("lr-range") {
        Some(raw) => {
            let parts = split_list(raw);
            if parts.len() != 2 {
                return Err(to_engine_error(format!(
                    "--lr-range needs two values lo,hi, got {raw:?}"
                )));
            }
            let lo: f32 = parts[0].parse().map_err(|_| {
                to_engine_error(format!("--lr-range value {:?} is not a number", parts[0]))
            })?;
            let hi: f32 = parts[1].parse().map_err(|_| {
                to_engine_error(format!("--lr-range value {:?} is not a number", parts[1]))
            })?;
            Some((lo, hi))
        }
        None => None,
    };
    let search = match options.get("search").map(|s| s.as_str()) {
        None => SearchKind::Grid,
        Some(name) => SearchKind::from_name(name).ok_or_else(|| {
            to_engine_error(format!("unknown --search {name:?} (use grid or random)"))
        })?,
    };
    let activation = Activation::from_name(
        options
            .get("activation")
            .map(|s| s.as_str())
            .unwrap_or("relu"),
    )
    .ok_or_else(|| to_engine_error("unknown --activation (use relu, tanh or sigmoid)".into()))?;
    let config = TuneConfig {
        search,
        lrs,
        hidden_sizes,
        epochs_list,
        trials: parse_or(&options, "trials", 20).map_err(to_engine_error)?,
        seed: parse_or(&options, "seed", 42).map_err(to_engine_error)?,
        val_fraction: parse_or(&options, "val-fraction", 0.2).map_err(to_engine_error)?,
        batch_size: parse_or(&options, "batch-size", 32).map_err(to_engine_error)?,
        activation,
        log_uniform_lr,
        lr_range,
    };
    let out_path = options
        .get("out")
        .cloned()
        .unwrap_or_else(|| "model.bin".to_string());

    println!("data: {data_path} ({} samples)", dataset.len());
    println!("features: {}", feature_names.join(", "));
    if regression {
        println!("task: regression (target: {label_name})");
    } else {
        println!(
            "task: classification (label: {label_name}, classes: {})",
            class_names.join(", ")
        );
    }
    println!(
        "search: {} (seed {}, validation fraction {})",
        config.search.name(),
        config.seed,
        config.val_fraction
    );

    let result = tune_mlp(&standardized, &config)?;
    println!(
        "split: {} train / {} validation samples",
        result.train_size, result.val_size
    );
    println!(
        "{:>5}  {:>10}  {:>6}  {:>6}  {:>14}  {:>12}",
        "trial",
        "lr",
        "hidden",
        "epochs",
        result.metric.name(),
        "train_loss"
    );
    for trial in &result.trials {
        let marker = if trial.index == result.best.index {
            " *"
        } else {
            ""
        };
        println!(
            "{:>5}  {:>10.6}  {:>6}  {:>6}  {:>14.6}  {:>12.6}{marker}",
            trial.index,
            trial.params.lr,
            trial.params.hidden,
            trial.params.epochs,
            trial.val_metric,
            trial.train_loss
        );
    }
    let best = result.best_params();
    println!(
        "best: lr={} hidden={} epochs={} {}={:.6} (trial {})",
        best.lr,
        best.hidden,
        best.epochs,
        result.metric.name(),
        result.best_val_metric(),
        result.best.index
    );

    // Retrain the winner on ALL rows, exactly like `train` saves.
    let (model, final_loss) = train_with_params(
        &standardized,
        &best,
        config.batch_size,
        config.activation,
        config.seed,
    )?;
    let flat_inputs: Vec<f32> = standardized.inputs().iter().flatten().copied().collect();
    let (final_accuracy, metric_line) = if regression {
        let raw_preds = model.predict(&flat_inputs, standardized.len())?;
        let out_dim = standardized.target_dim();
        let preds: Vec<f32> = raw_preds
            .chunks(out_dim)
            .flat_map(|chunk| {
                chunk
                    .iter()
                    .zip(&target_mean)
                    .zip(&target_std)
                    .map(|((v, m), s)| v * s + m)
                    .collect::<Vec<_>>()
            })
            .collect();
        let targets: Vec<f32> = dataset.targets().iter().flatten().copied().collect();
        let mse = preds
            .iter()
            .zip(&targets)
            .map(|(p, t)| (p - t) * (p - t))
            .sum::<f32>()
            / targets.len() as f32;
        (None, format!("final train RMSE: {:.6}", mse.sqrt()))
    } else {
        let acc = accuracy(&model, &flat_inputs, standardized.labels())? as f64;
        (
            Some(acc),
            format!("final train accuracy: {:.1}%", acc * 100.0),
        )
    };
    println!("retrained best on all {} samples", standardized.len());
    println!(
        "model: MLP {:?} activation={}",
        model.sizes(),
        activation.name()
    );
    println!("{metric_line}");
    let model_file = ModelFile {
        sizes: model.sizes(),
        activation,
        classification: !regression,
        feature_names,
        label_name,
        class_names,
        output_names,
        mean,
        std,
        target_mean,
        target_std,
        final_loss,
        final_accuracy,
        params: model.params().to_vec(),
    };
    save_model_any(&out_path, &model_file)?;
    println!("saved model to {out_path}");
    Ok(())
}

// ---------------------------------------------------------------------- cv

fn cmd_cv(args: &[String]) -> Result<()> {
    let (no_shuffle, args) = extract_bool_flag(args, "no-shuffle").map_err(to_engine_error)?;
    let options = parse_options(
        &args,
        &[
            "data",
            "label",
            "task",
            "folds",
            "hidden",
            "epochs",
            "lr",
            "batch-size",
            "seed",
        ],
    )
    .map_err(to_engine_error)?;
    let data_path = required(&options, "data")
        .map_err(to_engine_error)?
        .to_string();
    let label = required(&options, "label")
        .map_err(to_engine_error)?
        .to_string();
    let regression = match options.get("task").map(|s| s.as_str()) {
        None | Some("classification") => false,
        Some("regression") => true,
        Some(other) => {
            return Err(to_engine_error(format!(
                "unknown --task {other:?} (use classification or regression)"
            )))
        }
    };
    let extension = Path::new(&data_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if extension != "csv" {
        return Err(to_engine_error(format!(
            "cv reads CSV data; {data_path:?} is not a .csv file (use `train` for JSONL/SQLite)"
        )));
    }
    let mut load_options = options.clone();
    if regression {
        load_options.insert("target".to_string(), label.clone());
    }
    let (dataset, feature_names, label_name, class_names) =
        load_csv(&data_path, &load_options, regression)?;
    // Same standardization as `train` (all rows; see `cv --help` note).
    let (mean, std) = standardization_stats(dataset.inputs());
    let (target_mean, target_std) = if regression {
        standardization_stats(dataset.targets())
    } else {
        (Vec::new(), Vec::new())
    };
    let standardized = standardize_dataset(&dataset, &mean, &std, &target_mean, &target_std)?;
    let hidden_list = parse_hidden(&options, &[32])?;
    if hidden_list.len() != 1 {
        return Err(to_engine_error(
            "cv trains a single hidden layer; --hidden takes one width".into(),
        ));
    }
    let config = CvConfig {
        folds: parse_or(&options, "folds", 5).map_err(to_engine_error)?,
        hidden: hidden_list[0],
        lr: parse_or(&options, "lr", 0.01).map_err(to_engine_error)?,
        epochs: parse_or(&options, "epochs", 50).map_err(to_engine_error)?,
        batch_size: parse_or(&options, "batch-size", 32).map_err(to_engine_error)?,
        seed: parse_or(&options, "seed", 42).map_err(to_engine_error)?,
        shuffle: !no_shuffle,
    };
    println!("data: {data_path} ({} samples)", dataset.len());
    println!("features: {}", feature_names.join(", "));
    if regression {
        println!("task: regression (target: {label_name})");
    } else {
        println!(
            "task: classification (label: {label_name}, classes: {})",
            class_names.join(", ")
        );
    }
    println!(
        "cross-validation: {} folds, hidden {}, epochs {}, lr {}, seed {}",
        config.folds, config.hidden, config.epochs, config.lr, config.seed
    );
    let result = cross_validate(&standardized, &config)?;
    // Regression metrics are in standardized target units; rescale the
    // headline numbers to raw units when there is a single target.
    let scale = if regression && target_std.len() == 1 {
        target_std[0] as f64
    } else {
        1.0
    };
    for fold in &result.folds {
        if regression {
            println!(
                "fold {}: train {} / val {}  rmse {:.6}  mae {:.6}",
                fold.fold + 1,
                fold.train_len,
                fold.val_len,
                fold.rmse.unwrap_or(f64::NAN) * scale,
                fold.mae.unwrap_or(f64::NAN) * scale
            );
        } else {
            println!(
                "fold {}: train {} / val {}  accuracy {:.4}  loss {:.6}",
                fold.fold + 1,
                fold.train_len,
                fold.val_len,
                fold.accuracy.unwrap_or(f32::NAN),
                fold.loss
            );
        }
    }
    if regression {
        println!(
            "mean rmse: {:.6} +- {:.6}{}",
            result.primary_mean * scale,
            result.primary_std * scale,
            if target_std.len() == 1 {
                " (raw target units)"
            } else {
                " (standardized units, multi-target)"
            }
        );
        if let (Some(m), Some(sd)) = (result.mean_mae, result.std_mae) {
            println!("mean mae: {:.6} +- {:.6}", m * scale, sd * scale);
        }
    } else {
        println!(
            "mean accuracy: {:.4} +- {:.4} ({:.1}% +- {:.1}%)",
            result.primary_mean,
            result.primary_std,
            result.primary_mean * 100.0,
            result.primary_std * 100.0
        );
    }
    Ok(())
}

// ----------------------------------------------------------------- explain

fn cmd_explain(args: &[String]) -> Result<()> {
    let (json, args) = extract_bool_flag(args, "json").map_err(to_engine_error)?;
    let options = parse_options(&args, &["model", "data", "label", "repeats", "seed"])
        .map_err(to_engine_error)?;
    let model_path = required(&options, "model")
        .map_err(to_engine_error)?
        .to_string();
    let data_path = required(&options, "data")
        .map_err(to_engine_error)?
        .to_string();
    if !data_path.to_lowercase().ends_with(".csv") {
        return Err(to_engine_error(format!(
            "explain reads CSV data; {data_path:?} is not a .csv file"
        )));
    }
    let config = ExplainConfig::default()
        .with_repeats(parse_or(&options, "repeats", 10).map_err(to_engine_error)?)
        .with_seed(parse_or(&options, "seed", 42).map_err(to_engine_error)?);
    let bytes = std::fs::read(&model_path)?;
    // Resolve (classification, feature_names, default label, class/output names)
    // then load the CSV in model feature order and remap class ids.
    let (classification, feature_names, default_label, class_names) = if is_ensemble_gguf(&bytes) {
        let e = load_ensemble_gguf(&model_path)?;
        let head = e
            .members
            .first()
            .ok_or_else(|| to_engine_error(format!("{model_path}: ensemble has no members")))?;
        (
            head.classification,
            head.feature_names.clone(),
            head.label_name.clone(),
            head.class_names.clone(),
        )
    } else {
        let m = load_mlp_model(&model_path)?;
        (
            m.classification,
            m.feature_names.clone(),
            if m.classification {
                m.label_name.clone()
            } else {
                m.output_names.first().cloned().unwrap_or_default()
            },
            m.class_names.clone(),
        )
    };
    let label = options
        .get("label")
        .cloned()
        .unwrap_or_else(|| default_label.clone());
    if label.is_empty() {
        return Err(to_engine_error(
            "explain needs --label (the model carries no label name)".into(),
        ));
    }
    let mut load_options = options.clone();
    load_options.insert("label".to_string(), label.clone());
    load_options.insert("features".to_string(), feature_names.join(","));
    if !classification {
        load_options.insert("target".to_string(), label.clone());
    }
    let (dataset, _features, _label_name, csv_classes) =
        load_csv(&data_path, &load_options, !classification)?;
    let dataset = if classification {
        // CSV class order may differ from the model's; remap by name.
        let mut labels = Vec::with_capacity(dataset.len());
        for &id in dataset.labels() {
            let name = &csv_classes[id];
            let mapped = class_names.iter().position(|c| c == name).ok_or_else(|| {
                to_engine_error(format!(
                    "class {name:?} in {data_path} is not a model class ({})",
                    class_names.join(", ")
                ))
            })?;
            labels.push(mapped);
        }
        Dataset::classification(dataset.inputs().to_vec(), labels)?
    } else {
        dataset
    };
    let result = if is_ensemble_gguf(&bytes) {
        let ensemble = load_ensemble_gguf(&model_path)?;
        permutation_importance_ensemble(&ensemble, &dataset, &config)?
    } else {
        let model = load_mlp_model(&model_path)?;
        permutation_importance_model_file(&model, &dataset, &config)?
    };
    if json {
        println!("{}", result.to_json());
        return Ok(());
    }
    let metric = if result.is_classification() {
        "accuracy"
    } else {
        "RMSE"
    };
    println!(
        "model: {model_path}  data: {data_path} ({} rows, label {label})",
        result.rows
    );
    println!(
        "baseline {metric}: {:.4}  ({} shuffles/feature, seed {})",
        result.baseline, result.repeats, result.seed
    );
    println!("feature importance (permutation; + = model relies on it):");
    for f in &result.features {
        let bar_len = (f.share * 30.0).round() as usize;
        println!(
            "  {:<24} importance {:+.4} +- {:.4}  share {:5.1}%  {}",
            f.name,
            f.importance,
            f.std,
            f.share * 100.0,
            "#".repeat(bar_len)
        );
    }
    println!(
        "note: correlated features mask each other; importance is model reliance, not causality. Prefer held-out data."
    );
    Ok(())
}

// ---------------------------------------------------------------- evaluate

fn cmd_evaluate(args: &[String]) -> Result<()> {
    let (json, args) = extract_bool_flag(args, "json").map_err(to_engine_error)?;
    let options = parse_options(
        &args,
        &[
            "model",
            "data",
            "label",
            "reference",
            "psi-bins",
            "calibration-bins",
        ],
    )
    .map_err(to_engine_error)?;
    let model_path = required(&options, "model").map_err(to_engine_error)?;
    let data_path = required(&options, "data").map_err(to_engine_error)?;
    if !data_path.to_lowercase().ends_with(".csv") {
        return Err(to_engine_error(format!(
            "evaluate reads CSV data; {data_path:?} is not a .csv file"
        )));
    }
    let csv = std::fs::read_to_string(data_path)?;
    let mut config = EvaluateConfig::default()
        .with_psi_bins(parse_or(&options, "psi-bins", 10).map_err(to_engine_error)?)
        .with_calibration_bins(
            parse_or(&options, "calibration-bins", 10).map_err(to_engine_error)?,
        );
    if let Some(label) = options.get("label") {
        config = config.with_label(label.clone());
    }
    if let Some(reference) = options.get("reference") {
        if !reference.to_lowercase().ends_with(".csv") {
            return Err(to_engine_error(format!(
                "evaluate --reference reads CSV data; {reference:?} is not a .csv file"
            )));
        }
        config = config.with_reference_csv(std::fs::read_to_string(reference)?);
    }
    let report = evaluate_model_path(model_path, &csv, &config)?;
    if json {
        println!("{}", report.to_json());
    } else {
        print!("{}", report.to_text());
    }
    Ok(())
}

// ------------------------------------------------------------------- prune

fn cmd_prune(args: &[String]) -> Result<()> {
    let (json, args) = extract_bool_flag(args, "json").map_err(to_engine_error)?;
    let options = parse_options(
        &args,
        &[
            "model", "out", "sparsity", "scope", "data", "label", "epochs", "lr", "batch", "seed",
            "quantize",
        ],
    )
    .map_err(to_engine_error)?;
    let model_path = required(&options, "model")
        .map_err(to_engine_error)?
        .to_string();
    let out_path = required(&options, "out")
        .map_err(to_engine_error)?
        .to_string();
    let sparsity: f64 = required(&options, "sparsity")
        .map_err(to_engine_error)?
        .parse()
        .map_err(|_| to_engine_error("--sparsity must be a fraction like 0.5".into()))?;
    let scope = match options.get("scope").map(|s| s.as_str()) {
        None => PruneScope::Global,
        Some(name) => PruneScope::from_name(name).ok_or_else(|| {
            to_engine_error(format!("--scope must be global or per-layer, got {name:?}"))
        })?,
    };
    let quantization = match options.get("quantize") {
        None => Quantization::F32,
        Some(name) => Quantization::from_name(name).ok_or_else(|| {
            to_engine_error(format!(
                "--quantize must be f32, q8_0 or q4_0, got {name:?}"
            ))
        })?,
    };
    let epochs: usize = parse_or(&options, "epochs", 0).map_err(to_engine_error)?;
    let config = PruneConfig::default()
        .with_sparsity(sparsity)
        .with_scope(scope)
        .with_fine_tune_epochs(epochs)
        .with_lr(parse_or(&options, "lr", 0.01f32).map_err(to_engine_error)?)
        .with_batch_size(parse_or(&options, "batch", 32).map_err(to_engine_error)?)
        .with_seed(parse_or(&options, "seed", 42).map_err(to_engine_error)?)
        .with_quantization(quantization);
    let dataset = match options.get("data") {
        None => {
            if epochs > 0 {
                return Err(to_engine_error(
                    "prune --epochs fine-tuning needs --data <file.csv>".into(),
                ));
            }
            None
        }
        Some(data_path) => {
            if !data_path.to_lowercase().ends_with(".csv") {
                return Err(to_engine_error(format!(
                    "prune reads CSV data; {data_path:?} is not a .csv file"
                )));
            }
            Some(load_tabular_dataset(
                &model_path,
                data_path,
                options.get("label").map(|s| s.as_str()),
                "prune",
            )?)
        }
    };
    let report = prune_file(&model_path, &out_path, dataset.as_ref(), &config)?;
    if json {
        println!("{}", report.to_json());
    } else {
        print!("{}", report.to_text());
        println!("wrote {out_path}");
    }
    Ok(())
}

/// Load a CSV in model feature order with class ids remapped by name
/// (shared by `explain` and `prune`).
fn load_tabular_dataset(
    model_path: &str,
    data_path: &str,
    label: Option<&str>,
    command: &str,
) -> Result<Dataset> {
    let bytes = std::fs::read(model_path)?;
    let (classification, feature_names, default_label, class_names) = if is_ensemble_gguf(&bytes) {
        let e = load_ensemble_gguf(model_path)?;
        let head = e
            .members
            .first()
            .ok_or_else(|| to_engine_error(format!("{model_path}: ensemble has no members")))?;
        (
            head.classification,
            head.feature_names.clone(),
            head.label_name.clone(),
            head.class_names.clone(),
        )
    } else {
        let m = load_mlp_model(model_path)?;
        (
            m.classification,
            m.feature_names.clone(),
            if m.classification {
                m.label_name.clone()
            } else {
                m.output_names.first().cloned().unwrap_or_default()
            },
            m.class_names.clone(),
        )
    };
    let label = label.map(|s| s.to_string()).unwrap_or(default_label);
    if label.is_empty() {
        return Err(to_engine_error(format!(
            "{command} needs --label (the model carries no label name)"
        )));
    }
    let mut load_options = HashMap::new();
    load_options.insert("label".to_string(), label.clone());
    load_options.insert("features".to_string(), feature_names.join(","));
    if !classification {
        load_options.insert("target".to_string(), label);
    }
    let (dataset, _features, _label_name, csv_classes) =
        load_csv(data_path, &load_options, !classification)?;
    if !classification {
        return Ok(dataset);
    }
    let mut labels = Vec::with_capacity(dataset.len());
    for &id in dataset.labels() {
        let name = &csv_classes[id];
        let mapped = class_names.iter().position(|c| c == name).ok_or_else(|| {
            to_engine_error(format!(
                "class {name:?} in {data_path} is not a model class ({})",
                class_names.join(", ")
            ))
        })?;
        labels.push(mapped);
    }
    Dataset::classification(dataset.inputs().to_vec(), labels)
}

// ------------------------------------------------------------------- train

fn cmd_train(args: &[String]) -> Result<()> {
    let (no_bootstrap, args) = extract_bool_flag(args, "no-bootstrap").map_err(to_engine_error)?;
    let options = parse_options_with_config(
        &args,
        "train",
        &[
            "data",
            "table",
            "label",
            "target",
            "features",
            "task",
            "epochs",
            "hidden",
            "activation",
            "lr",
            "batch",
            "seed",
            "out",
            "classes",
            "output-name",
            "schedule",
            "warmup",
            "min-lr-ratio",
            "step-size",
            "gamma",
            "clip",
            "patience",
            "min-delta",
            "val-split",
            "resume",
            "ensemble",
        ],
    )
    .map_err(to_engine_error)?;
    let data_path = required(&options, "data")
        .map_err(to_engine_error)?
        .to_string();
    let epochs: usize = parse_or(&options, "epochs", 100).map_err(to_engine_error)?;
    let lr: f32 = parse_or(&options, "lr", 0.01).map_err(to_engine_error)?;
    let batch: usize = parse_or(&options, "batch", 32).map_err(to_engine_error)?;
    let seed: u64 = parse_or(&options, "seed", 42).map_err(to_engine_error)?;
    let out_path = options
        .get("out")
        .cloned()
        .unwrap_or_else(|| "model.bin".to_string());
    let hidden: Vec<usize> = split_list(options.get("hidden").map(|s| s.as_str()).unwrap_or("32"))
        .iter()
        .map(|s| {
            s.parse::<usize>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("--hidden value {s:?} is not a positive size"))
        })
        .collect::<std::result::Result<_, _>>()
        .map_err(to_engine_error)?;
    let activation = Activation::from_name(
        options
            .get("activation")
            .map(|s| s.as_str())
            .unwrap_or("relu"),
    )
    .ok_or_else(|| to_engine_error("unknown --activation (use relu, tanh or sigmoid)".into()))?;

    let extension = Path::new(&data_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let regression = match options.get("task").map(|s| s.as_str()) {
        Some("regression") => true,
        Some("classification") => false,
        Some(other) => {
            return Err(to_engine_error(format!(
                "unknown --task {other:?} (use classification or regression)"
            )))
        }
        None => options.contains_key("target"),
    };

    let (mut dataset, feature_names, label_name, mut class_names) = match extension.as_str() {
        "csv" => load_csv(&data_path, &options, regression)?,
        "jsonl" | "ndjson" => load_jsonl(&data_path, regression)?,
        "db" | "sqlite" | "sqlite3" => load_sqlite(&data_path, &options, regression)?,
        _ => {
            return Err(to_engine_error(format!(
                "unsupported data file {data_path:?}: use .csv, .jsonl or a SQLite .db \
                 (see `mm-ai-train tables --data {data_path}`)"
            )))
        }
    };

    // User-defined output specification.
    let mut output_names: Vec<String> = Vec::new();
    if regression {
        if options.contains_key("classes") {
            return Err(to_engine_error(
                "--classes is for classification; use --output-name for regression".into(),
            ));
        }
        output_names = match options.get("output-name") {
            Some(raw) => split_list(raw),
            None => {
                if extension == "csv" || matches!(extension.as_str(), "db" | "sqlite" | "sqlite3") {
                    split_list(&label_name)
                } else {
                    (0..dataset.target_dim())
                        .map(|i| {
                            if i == 0 {
                                "output".to_string()
                            } else {
                                format!("output{}", i + 1)
                            }
                        })
                        .collect()
                }
            }
        };
        if output_names.len() != dataset.target_dim() {
            return Err(to_engine_error(format!(
                "--output-name has {} name(s) but the data has {} target value(s)",
                output_names.len(),
                dataset.target_dim()
            )));
        }
    } else if let Some(raw_classes) = options.get("classes") {
        let custom = split_list(raw_classes);
        if custom.len() < 2 {
            return Err(to_engine_error(
                "--classes needs at least 2 class names".into(),
            ));
        }
        let numeric_labels = class_names
            .iter()
            .enumerate()
            .all(|(i, name)| name.parse::<usize>() == Ok(i));
        if numeric_labels {
            let max_label = dataset.labels().iter().max().copied().unwrap_or(0);
            if max_label >= custom.len() {
                return Err(to_engine_error(format!(
                    "data has label {max_label} but --classes defines only {} classes {:?}",
                    custom.len(),
                    custom
                )));
            }
            class_names = custom;
        } else {
            // String labels in data: every data class must be named in
            // --classes; remap ids to the user's order.
            let mut remap = Vec::with_capacity(class_names.len());
            for name in &class_names {
                match custom.iter().position(|c| c == name) {
                    Some(id) => remap.push(id),
                    None => {
                        return Err(to_engine_error(format!(
                            "data class {name:?} is not in --classes {custom:?}"
                        )))
                    }
                }
            }
            let labels: Vec<usize> = dataset.labels().iter().map(|&l| remap[l]).collect();
            dataset = Dataset::classification(dataset.inputs().to_vec(), labels)?;
            class_names = custom;
        }
    }
    if !regression && options.contains_key("output-name") {
        return Err(to_engine_error(
            "--output-name is for regression; use --classes for classification".into(),
        ));
    }

    // Feature standardization; stats are stored in the model file so
    // predict applies exactly the same transform.
    let (mean, std) = standardization_stats(dataset.inputs());
    let (target_mean, target_std) = if regression {
        standardization_stats(dataset.targets())
    } else {
        (Vec::new(), Vec::new())
    };
    let standardized = standardize_dataset(&dataset, &mean, &std, &target_mean, &target_std)?;
    let input_dim = standardized.input_dim();
    let output_dim = if regression {
        standardized.target_dim()
    } else {
        class_names.len()
    };
    let mut sizes = vec![input_dim];
    sizes.extend(&hidden);
    sizes.push(output_dim);

    println!("data: {data_path} ({} samples)", dataset.len());
    println!("features: {}", feature_names.join(", "));
    if regression {
        println!(
            "task: regression (target: {label_name}, output: {})",
            output_names.join(", ")
        );
    } else {
        println!(
            "task: classification (label: {label_name}, classes: {})",
            class_names.join(", ")
        );
    }

    // Ensemble mode: N bagged members in one GGUF bundle. The single
    // -model options below (schedule/resume/early stopping/val split)
    // do not apply, so reject them instead of silently ignoring.
    if let Some(raw_members) = options.get("ensemble") {
        let members: usize = raw_members.parse().map_err(|_| {
            to_engine_error(format!("--ensemble value {raw_members:?} is not a count"))
        })?;
        for flag in [
            "resume",
            "patience",
            "val-split",
            "schedule",
            "clip",
            "warmup",
        ] {
            if options.contains_key(flag) {
                return Err(to_engine_error(format!(
                    "--{flag} does not apply to --ensemble training"
                )));
            }
        }
        if hidden.len() != 1 {
            return Err(to_engine_error(
                "--ensemble trains single-hidden-layer members; --hidden takes one width".into(),
            ));
        }
        if !out_path.to_lowercase().ends_with(".gguf") {
            return Err(to_engine_error(
                "ensemble models are saved as one GGUF bundle; use --out <model.gguf>".into(),
            ));
        }
        let config = EnsembleConfig {
            members,
            hidden: hidden[0],
            lr,
            epochs,
            batch_size: batch,
            seed,
            bootstrap: !no_bootstrap,
            activation,
        };
        let template = EnsembleTemplate {
            feature_names: feature_names.clone(),
            label_name: label_name.clone(),
            class_names: class_names.clone(),
            output_names: output_names.clone(),
            mean: mean.clone(),
            std: std.clone(),
            target_mean: target_mean.clone(),
            target_std: target_std.clone(),
        };
        println!(
            "ensemble: {members} members, hidden {}, bootstrap {}",
            hidden[0],
            if no_bootstrap { "off" } else { "on" }
        );
        let ensemble = train_ensemble(&standardized, &config, &template)?;
        // Headline metric on all rows (train-set; use `cv` for an
        // honest held-out estimate).
        if regression {
            let preds: Vec<f32> = ensemble
                .predict_batch(dataset.inputs())?
                .into_iter()
                .flatten()
                .collect();
            let targets: Vec<f32> = dataset.targets().iter().flatten().copied().collect();
            let mse = preds
                .iter()
                .zip(&targets)
                .map(|(p, t)| ((p - t) as f64) * ((p - t) as f64))
                .sum::<f64>()
                / targets.len() as f64;
            println!("ensemble train RMSE: {:.6}", mse.sqrt());
        } else {
            let mut correct = 0usize;
            for (row, &label_id) in dataset.inputs().iter().zip(dataset.labels()) {
                if ensemble.predict_class(row)? == label_id {
                    correct += 1;
                }
            }
            println!(
                "ensemble train accuracy: {:.1}%",
                correct as f64 / dataset.len() as f64 * 100.0
            );
        }
        save_ensemble_gguf(&out_path, &ensemble)?;
        println!("saved ensemble model to {out_path} (mmte-ensemble GGUF, {members} members)");
        return Ok(());
    }

    // Optional held-out validation split (for early stopping). Split is
    // a deterministic seeded shuffle of the standardized rows.
    let patience: usize = parse_or(&options, "patience", 0).map_err(to_engine_error)?;
    let min_delta: f64 = parse_or(&options, "min-delta", 0.0).map_err(to_engine_error)?;
    let val_split: f32 = match options.get("val-split") {
        Some(_) => parse_or(&options, "val-split", 0.0).map_err(to_engine_error)?,
        None if patience > 0 => 0.2,
        None => 0.0,
    };
    if !(0.0..0.9).contains(&val_split) {
        return Err(to_engine_error(format!(
            "--val-split must be in [0, 0.9), got {val_split}"
        )));
    }
    let (train_set, val_set) = if val_split > 0.0 && standardized.len() >= 10 {
        let mut order: Vec<usize> = (0..standardized.len()).collect();
        let mut shuffle_rng = Rng::new(seed ^ 0x5eed);
        for i in (1..order.len()).rev() {
            let j = (shuffle_rng.next_u64() % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        let val_n = ((standardized.len() as f32 * val_split) as usize).max(1);
        let (val_idx, train_idx) = order.split_at(val_n);
        let pick = |idx: &[usize]| -> Result<Dataset> {
            let inputs: Vec<Vec<f32>> = idx
                .iter()
                .map(|&i| standardized.inputs()[i].clone())
                .collect();
            if regression {
                let targets: Vec<Vec<f32>> = idx
                    .iter()
                    .map(|&i| standardized.targets()[i].clone())
                    .collect();
                Dataset::regression(inputs, targets)
            } else {
                let labels: Vec<usize> = idx.iter().map(|&i| standardized.labels()[i]).collect();
                Dataset::classification(inputs, labels)
            }
        };
        println!(
            "validation split: {} train / {} validation samples",
            train_idx.len(),
            val_idx.len()
        );
        (pick(train_idx)?, Some(pick(val_idx)?))
    } else {
        if patience > 0 {
            println!(
                "note: --patience needs >= 10 samples for a validation split;                  early stopping on train loss instead"
            );
        }
        (standardized.clone(), None)
    };

    let mut loader = DataLoader::new(train_set, batch, true, seed)?;
    let mut model = Mlp::new(&sizes, activation, &mut Rng::new(seed))?;
    let mut optimizer = AdamW::new(lr);
    let total_steps = (epochs as u64) * (loader.num_batches() as u64);
    let clip_flag: Option<f32> = match options.get("clip") {
        Some(_) => {
            let c: f32 = parse_or(&options, "clip", 0.0).map_err(to_engine_error)?;
            if c > 0.0 {
                Some(c)
            } else {
                None
            }
        }
        None => None,
    };
    let mut train_options = TrainOptions::new(
        schedule_from_options(&options, total_steps)?.unwrap_or(LrSchedule::Constant),
        lr,
    );
    if let Some(c) = clip_flag {
        train_options = train_options.with_grad_clip(c);
    }
    let mut early = if patience > 0 {
        Some(EarlyStopping::new(patience, min_delta)?)
    } else {
        None
    };
    let mut start_epoch: u64 = 0;

    // Resume: restore weights/optimizer/schedule/RNG from a checkpoint
    // saved by an earlier `train` run. Explicit flags override stored
    // schedule/clip/lr; --epochs counts additional epochs.
    if let Some(resume_path) = options.get("resume") {
        let (file, resume) = load_model_any_with_resume(resume_path)?;
        let resume = resume.ok_or_else(|| {
            to_engine_error(format!(
                "{resume_path} has no resume state (train with this version first;                  GGUF files cannot carry resume state)"
            ))
        })?;
        if file.feature_names != feature_names
            || file.classification == regression
            || file.sizes.first() != Some(&input_dim)
            || file.sizes.last() != Some(&output_dim)
        {
            return Err(to_engine_error(format!(
                "{resume_path} does not match this data/task (features, task or                  input/output size differ); resume needs the same data setup"
            )));
        }
        if file.mean.len() == mean.len()
            && file
                .mean
                .iter()
                .zip(&mean)
                .any(|(a, b)| (a - b).abs() > 1e-4)
        {
            println!(
                "warning: data standardization differs from checkpoint;                  exact resume needs the same data"
            );
        }
        sizes = file.sizes.clone();
        model = file.to_mlp()?;
        if let Some(state) = resume.adamw.clone() {
            optimizer.restore_state(state, model.params())?;
        }
        if let Some(rng_state) = resume.rng_state {
            loader.set_rng_state(rng_state);
        }
        if options.get("schedule").is_none() && options.get("warmup").is_none() {
            if let Some(schedule) = resume.schedule {
                train_options.schedule = schedule;
            }
        }
        if options.get("lr").is_none() {
            if let Some(base_lr) = resume.base_lr {
                train_options.base_lr = Some(base_lr);
            }
        }
        if options.get("clip").is_none() {
            train_options.grad_clip = resume.grad_clip;
        }
        train_options.step = resume.step;
        if patience == 0 {
            early = resume.early_stopping.clone();
        }
        start_epoch = resume.epoch;
        println!(
            "resumed from {resume_path}: epoch {}, step {}, schedule {}",
            resume.epoch,
            resume.step,
            train_options.schedule.name()
        );
    }
    println!("model: MLP {sizes:?} activation={}", activation.name());
    println!("parameters: {}", model.param_count());
    if train_options.schedule != LrSchedule::Constant || train_options.grad_clip.is_some() {
        println!(
            "schedule: {} (base lr {}), grad clip: {}",
            train_options.schedule.name(),
            train_options.base_lr.unwrap_or(lr),
            train_options
                .grad_clip
                .map(|c| c.to_string())
                .unwrap_or_else(|| "off".into())
        );
    }

    let print_every = (epochs / 10).max(1);
    let mut final_loss = f64::NAN;
    let mut best_params: Option<Vec<mm_ai_train_engine::nn::Param>> = None;
    let mut epochs_done: u64 = 0;
    for epoch in 1..=epochs {
        let stats = if regression {
            train_epoch_regression_with_stats(
                &mut model,
                &mut loader,
                &mut optimizer,
                &mut train_options,
            )?
        } else {
            train_epoch_classification_with_stats(
                &mut model,
                &mut loader,
                &mut optimizer,
                &mut train_options,
            )?
        };
        final_loss = stats.loss;
        epochs_done = epoch as u64;
        let monitored = match &val_set {
            Some(val) => Some(validation_loss(&model, val, regression)?),
            None => None,
        };
        if epoch == 1 || epoch % print_every == 0 || epoch == epochs {
            match monitored {
                Some(val_loss) => println!(
                    "epoch {}/{}  loss {final_loss:.6}  val_loss {val_loss:.6}  lr {:.6}",
                    start_epoch + epoch as u64,
                    start_epoch + epochs as u64,
                    stats.last_lr
                ),
                None => println!(
                    "epoch {}/{}  loss {final_loss:.6}  lr {:.6}",
                    start_epoch + epoch as u64,
                    start_epoch + epochs as u64,
                    stats.last_lr
                ),
            }
        }
        if let Some(early) = &mut early {
            let stop = early.update(monitored.unwrap_or(final_loss));
            if early.is_best() {
                best_params = Some(model.params().to_vec());
            }
            if stop {
                println!(
                    "early stopping at epoch {} (best val loss {:.6}, patience {})",
                    start_epoch + epoch as u64,
                    early.best(),
                    early.patience()
                );
                if let Some(best) = best_params.take() {
                    model.params_mut().clone_from_slice(&best);
                    println!("restored best-epoch weights");
                }
                break;
            }
        }
    }

    let flat_inputs: Vec<f32> = standardized.inputs().iter().flatten().copied().collect();
    let (final_accuracy, metric_line) = if regression {
        let raw_preds = model.predict(&flat_inputs, standardized.len())?;
        let out_dim = standardized.target_dim();
        let preds: Vec<f32> = raw_preds
            .chunks(out_dim)
            .flat_map(|chunk| {
                chunk
                    .iter()
                    .zip(&target_mean)
                    .zip(&target_std)
                    .map(|((v, m), s)| v * s + m)
                    .collect::<Vec<_>>()
            })
            .collect();
        let targets: Vec<f32> = dataset.targets().iter().flatten().copied().collect();
        let mse = preds
            .iter()
            .zip(&targets)
            .map(|(p, t)| (p - t) * (p - t))
            .sum::<f32>()
            / targets.len() as f32;
        (None, format!("final train RMSE: {:.6}", mse.sqrt()))
    } else {
        let acc = accuracy(&model, &flat_inputs, standardized.labels())? as f64;
        (
            Some(acc),
            format!("final train accuracy: {:.1}%", acc * 100.0),
        )
    };
    println!("{metric_line}");

    let model_file = ModelFile {
        sizes,
        activation,
        classification: !regression,
        feature_names,
        label_name,
        class_names,
        output_names,
        mean,
        std,
        target_mean,
        target_std,
        final_loss,
        final_accuracy,
        params: model.params().to_vec(),
    };
    if out_path.to_lowercase().ends_with(".gguf") {
        save_model_any(&out_path, &model_file)?;
        println!(
            "saved model to {out_path} (note: GGUF cannot carry resume state;              save .bin/.json to use --resume later)"
        );
    } else {
        let resume = ResumeState {
            epoch: start_epoch + epochs_done,
            step: train_options.step,
            base_lr: train_options.base_lr,
            schedule: Some(train_options.schedule.clone()),
            grad_clip: train_options.grad_clip,
            rng_state: Some(loader.rng_state()),
            adamw: Some(optimizer.state()),
            early_stopping: early.clone(),
        };
        save_model_any_with_resume(&out_path, &model_file, &resume)?;
        println!("saved model to {out_path} (with resume state)");
    }
    Ok(())
}

/// Mean validation loss: softmax cross-entropy (classification) or MSE
/// (regression) on standardized data.
fn validation_loss(model: &Mlp, val: &Dataset, regression: bool) -> Result<f64> {
    let flat: Vec<f32> = val.inputs().iter().flatten().copied().collect();
    let preds = model.predict(&flat, val.len())?;
    let out_dim = preds.len() / val.len().max(1);
    let mut total = 0f64;
    if regression {
        for (row, target) in preds.chunks(out_dim).zip(val.targets()) {
            for (p, t) in row.iter().zip(target) {
                total += ((p - t) as f64).powi(2);
            }
        }
        Ok(total / (val.len() * out_dim) as f64)
    } else {
        for (row, &label) in preds.chunks(out_dim).zip(val.labels()) {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f64 = row.iter().map(|v| ((v - max) as f64).exp()).sum();
            total += (max as f64) + sum_exp.ln() - (row[label] as f64);
        }
        Ok(total / val.len() as f64)
    }
}

fn load_csv(
    path: &str,
    options: &HashMap<String, String>,
    regression: bool,
) -> Result<(Dataset, Vec<String>, String, Vec<String>)> {
    let text = std::fs::read_to_string(path)?;
    let columns = formats::csv_columns(&text)?;
    if regression {
        let targets = split_list(required(options, "target").map_err(to_engine_error)?);
        let features = match options.get("features") {
            Some(raw) => split_list(raw),
            None => columns
                .iter()
                .filter(|c| !targets.contains(c))
                .cloned()
                .collect(),
        };
        let feature_refs: Vec<&str> = features.iter().map(|s| s.as_str()).collect();
        let target_refs: Vec<&str> = targets.iter().map(|s| s.as_str()).collect();
        let dataset = formats::regression_from_csv_str(&text, &feature_refs, &target_refs)?;
        Ok((dataset, features, targets.join(","), Vec::new()))
    } else {
        let label = required(options, "label")
            .map_err(to_engine_error)?
            .to_string();
        let features = match options.get("features") {
            Some(raw) => split_list(raw),
            None => columns.iter().filter(|c| **c != label).cloned().collect(),
        };
        let feature_refs: Vec<&str> = features.iter().map(|s| s.as_str()).collect();
        let (dataset, class_names) =
            formats::classification_from_csv_str_labeled(&text, &feature_refs, &label)?;
        Ok((dataset, features, label, class_names))
    }
}

fn load_jsonl(path: &str, regression: bool) -> Result<(Dataset, Vec<String>, String, Vec<String>)> {
    if regression {
        let dataset = formats::regression_from_jsonl(path)?;
        let features = (0..dataset.input_dim()).map(|i| format!("f{i}")).collect();
        Ok((dataset, features, "target".to_string(), Vec::new()))
    } else {
        let dataset = formats::classification_from_jsonl(path)?;
        let features = (0..dataset.input_dim()).map(|i| format!("f{i}")).collect();
        let num_classes = dataset.labels().iter().max().map(|m| m + 1).unwrap_or(0);
        let class_names = (0..num_classes).map(|i| i.to_string()).collect();
        Ok((dataset, features, "label".to_string(), class_names))
    }
}

// ------------------------------------------------------------------ sqlite

fn sqlite_number(value: &Value, column: &str, row: usize) -> Result<f32> {
    match value {
        Value::Integer(n) => Ok(*n as f32),
        Value::Real(x) => Ok(*x as f32),
        Value::Text(text) => text.trim().parse::<f32>().map_err(|_| {
            to_engine_error(format!(
                "sqlite row {}: column {column:?} value {text:?} is not numeric",
                row + 1
            ))
        }),
        Value::Null => Err(to_engine_error(format!(
            "sqlite row {}: column {column:?} is NULL (fill or filter it first)",
            row + 1
        ))),
        Value::Blob(_) => Err(to_engine_error(format!(
            "sqlite row {}: column {column:?} is a BLOB, not numeric",
            row + 1
        ))),
    }
}

fn load_sqlite(
    path: &str,
    options: &HashMap<String, String>,
    regression: bool,
) -> Result<(Dataset, Vec<String>, String, Vec<String>)> {
    let db = Database::open(path)?;
    let tables = db.tables()?;
    if tables.is_empty() {
        return Err(to_engine_error(format!(
            "{path}: no tables found in SQLite database"
        )));
    }
    let table_name = match options.get("table") {
        Some(name) => name.clone(),
        None if tables.len() == 1 => tables[0].name.clone(),
        None => {
            return Err(to_engine_error(format!(
                "--table is required: {path} has {} tables ({})",
                tables.len(),
                tables
                    .iter()
                    .map(|t| t.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )))
        }
    };
    let (columns, rows) = db.read_table(&table_name)?;
    if rows.is_empty() {
        return Err(to_engine_error(format!(
            "sqlite table {table_name:?} has no rows"
        )));
    }
    let column_index = |name: &str| -> Result<usize> {
        columns
            .iter()
            .position(|c| c == name)
            .or_else(|| columns.iter().position(|c| c.eq_ignore_ascii_case(name)))
            .ok_or_else(|| {
                to_engine_error(format!(
                    "sqlite table {table_name:?} has no column {name:?} (columns: {})",
                    columns.join(", ")
                ))
            })
    };
    println!("sqlite table: {table_name} ({} rows)", rows.len());

    if regression {
        let targets = split_list(required(options, "target").map_err(to_engine_error)?);
        let features = match options.get("features") {
            Some(raw) => split_list(raw),
            None => columns
                .iter()
                .filter(|c| !targets.contains(c))
                .cloned()
                .collect(),
        };
        if features.is_empty() {
            return Err(to_engine_error(
                "no feature columns left (use --features to choose)".into(),
            ));
        }
        let feature_idx: Vec<usize> = features
            .iter()
            .map(|f| column_index(f))
            .collect::<Result<_>>()?;
        let target_idx: Vec<usize> = targets
            .iter()
            .map(|t| column_index(t))
            .collect::<Result<_>>()?;
        let mut inputs = Vec::with_capacity(rows.len());
        let mut target_rows = Vec::with_capacity(rows.len());
        for (r, row) in rows.iter().enumerate() {
            inputs.push(
                feature_idx
                    .iter()
                    .zip(&features)
                    .map(|(&i, name)| sqlite_number(&row[i], name, r))
                    .collect::<Result<Vec<_>>>()?,
            );
            target_rows.push(
                target_idx
                    .iter()
                    .zip(&targets)
                    .map(|(&i, name)| sqlite_number(&row[i], name, r))
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        Ok((
            Dataset::regression(inputs, target_rows)?,
            features,
            targets.join(","),
            Vec::new(),
        ))
    } else {
        let label = required(options, "label")
            .map_err(to_engine_error)?
            .to_string();
        let features = match options.get("features") {
            Some(raw) => split_list(raw),
            None => columns.iter().filter(|c| **c != label).cloned().collect(),
        };
        if features.is_empty() {
            return Err(to_engine_error(
                "no feature columns left (use --features to choose)".into(),
            ));
        }
        let feature_idx: Vec<usize> = features
            .iter()
            .map(|f| column_index(f))
            .collect::<Result<_>>()?;
        let label_idx = column_index(&label)?;
        let mut inputs = Vec::with_capacity(rows.len());
        let mut class_names: Vec<String> = Vec::new();
        let mut labels = Vec::with_capacity(rows.len());
        for (r, row) in rows.iter().enumerate() {
            inputs.push(
                feature_idx
                    .iter()
                    .zip(&features)
                    .map(|(&i, name)| sqlite_number(&row[i], name, r))
                    .collect::<Result<Vec<_>>>()?,
            );
            let raw = match &row[label_idx] {
                Value::Text(text) => text.trim().to_string(),
                Value::Integer(n) => n.to_string(),
                Value::Real(x) if x.fract() == 0.0 => format!("{}", *x as i64),
                Value::Real(x) => x.to_string(),
                Value::Null => {
                    return Err(to_engine_error(format!(
                        "sqlite row {}: label column {label:?} is NULL",
                        r + 1
                    )))
                }
                Value::Blob(_) => {
                    return Err(to_engine_error(format!(
                        "sqlite row {}: label column {label:?} is a BLOB",
                        r + 1
                    )))
                }
            };
            if raw.is_empty() {
                return Err(to_engine_error(format!(
                    "sqlite row {}: empty label in column {label:?}",
                    r + 1
                )));
            }
            let id = match class_names.iter().position(|c| *c == raw) {
                Some(id) => id,
                None => {
                    class_names.push(raw);
                    class_names.len() - 1
                }
            };
            labels.push(id);
        }
        if class_names.len() < 2 {
            return Err(to_engine_error(format!(
                "sqlite label column {label:?} has only {} class(es), need at least 2",
                class_names.len()
            )));
        }
        Ok((
            Dataset::classification(inputs, labels)?,
            features,
            label,
            class_names,
        ))
    }
}

fn cmd_tables(args: &[String]) -> Result<()> {
    let options = parse_options(args, &["data"]).map_err(to_engine_error)?;
    let data_path = required(&options, "data").map_err(to_engine_error)?;
    let db = Database::open(data_path)?;
    let tables = db.tables()?;
    if tables.is_empty() {
        println!("{data_path}: no tables found");
        return Ok(());
    }
    println!("{data_path}: {} table(s)", tables.len());
    for table in &tables {
        let rows = db
            .read_table(&table.name)
            .map(|(_, rows)| rows.len().to_string())
            .unwrap_or_else(|e| format!("unreadable ({e})"));
        println!(
            "  {} ({} rows): {}",
            table.name,
            rows,
            table.columns.join(", ")
        );
    }
    Ok(())
}

fn cmd_extract_pdf(args: &[String]) -> Result<()> {
    let options = parse_options(args, &["input", "out"]).map_err(to_engine_error)?;
    let input = required(&options, "input").map_err(to_engine_error)?;
    let text = pdf::extract_text_from_file(input)?;
    match options.get("out") {
        Some(out) => {
            if let Some(parent) = Path::new(out).parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::write(out, &text)?;
            println!(
                "extracted {} characters from {input} -> {out}",
                text.chars().count()
            );
        }
        None => print!("{text}"),
    }
    Ok(())
}

fn standardization_stats(inputs: &[Vec<f32>]) -> (Vec<f32>, Vec<f32>) {
    let dim = inputs.first().map(|r| r.len()).unwrap_or(0);
    let n = inputs.len() as f32;
    let mut mean = vec![0.0f32; dim];
    for row in inputs {
        for (i, v) in row.iter().enumerate() {
            mean[i] += v / n;
        }
    }
    let mut var = vec![0.0f32; dim];
    for row in inputs {
        for (i, v) in row.iter().enumerate() {
            var[i] += (v - mean[i]) * (v - mean[i]) / n;
        }
    }
    let std = var
        .iter()
        .map(|v| {
            let s = v.sqrt();
            if s < 1e-8 {
                1.0 // constant feature: leave it unscaled
            } else {
                s
            }
        })
        .collect();
    (mean, std)
}

fn standardize_dataset(
    dataset: &Dataset,
    mean: &[f32],
    std: &[f32],
    target_mean: &[f32],
    target_std: &[f32],
) -> Result<Dataset> {
    let inputs: Vec<Vec<f32>> = dataset
        .inputs()
        .iter()
        .map(|row| {
            row.iter()
                .zip(mean)
                .zip(std)
                .map(|((x, m), s)| (x - m) / s)
                .collect()
        })
        .collect();
    if dataset.is_classification() {
        Dataset::classification(inputs, dataset.labels().to_vec())
    } else {
        let targets: Vec<Vec<f32>> = dataset
            .targets()
            .iter()
            .map(|row| {
                row.iter()
                    .zip(target_mean)
                    .zip(target_std)
                    .map(|((x, m), s)| (x - m) / s)
                    .collect()
            })
            .collect();
        Dataset::regression(inputs, targets)
    }
}

// ----------------------------------------------------------------- predict

fn cmd_distill(args: &[String]) -> Result<()> {
    let (json, args) = extract_bool_flag(args, "json").map_err(to_engine_error)?;
    let options = parse_options(
        &args,
        &[
            "teacher",
            "data",
            "out",
            "temperature",
            "alpha",
            "hidden",
            "epochs",
            "lr",
            "batch",
            "seed",
        ],
    )
    .map_err(to_engine_error)?;
    let teacher = required(&options, "teacher")
        .map_err(to_engine_error)?
        .to_string();
    let data = required(&options, "data")
        .map_err(to_engine_error)?
        .to_string();
    let out = required(&options, "out")
        .map_err(to_engine_error)?
        .to_string();
    if !data.to_lowercase().ends_with(".csv") {
        return Err(to_engine_error(format!(
            "distill reads CSV data; {data:?} is not a .csv file"
        )));
    }
    let config = DistillConfig::default()
        .with_temperature(parse_or(&options, "temperature", 2.0f32).map_err(to_engine_error)?)
        .with_alpha(parse_or(&options, "alpha", 0.7f32).map_err(to_engine_error)?)
        .with_hidden(parse_or(&options, "hidden", 32).map_err(to_engine_error)?)
        .with_epochs(parse_or(&options, "epochs", 100).map_err(to_engine_error)?)
        .with_lr(parse_or(&options, "lr", 0.01f32).map_err(to_engine_error)?)
        .with_batch_size(parse_or(&options, "batch", 32).map_err(to_engine_error)?)
        .with_seed(parse_or(&options, "seed", 42).map_err(to_engine_error)?);
    let report = distill_file(&teacher, &data, &out, &config)?;
    if json {
        println!("{}", report.to_json());
    } else {
        print!("{}", report.to_text());
        println!("wrote {out}");
    }
    Ok(())
}

fn cmd_active(args: &[String]) -> Result<()> {
    let (json, args) = extract_bool_flag(args, "json").map_err(to_engine_error)?;
    let options = parse_options(&args, &["model", "data", "top-k", "strategy", "out"])
        .map_err(to_engine_error)?;
    let model_path = required(&options, "model").map_err(to_engine_error)?;
    let data_path = required(&options, "data").map_err(to_engine_error)?;
    if !data_path.to_lowercase().ends_with(".csv") {
        return Err(to_engine_error(format!(
            "active reads CSV data; {data_path:?} is not a .csv file"
        )));
    }
    let strategy = match options.get("strategy").map(|s| s.as_str()) {
        None => Strategy::Entropy,
        Some(name) => Strategy::from_name(name).ok_or_else(|| {
            to_engine_error(format!(
                "--strategy must be entropy, margin, least-confidence or disagreement, got {name:?}"
            ))
        })?,
    };
    let csv = std::fs::read_to_string(data_path)?;
    // Default top-k: 20, capped at pool size (explicit --top-k is
    // validated strictly by the library, never clamped).
    let pool_rows = csv.lines().count().saturating_sub(1);
    let top_k: usize = match options.get("top-k") {
        Some(_) => parse_or(&options, "top-k", 20).map_err(to_engine_error)?,
        None => pool_rows.min(20),
    };
    let config = ActiveConfig::default()
        .with_strategy(strategy)
        .with_top_k(top_k);
    let report = active_model_path(model_path, &csv, &config)?;
    if json {
        println!("{}", report.to_json());
    } else {
        print!("{}", report.to_text());
    }
    if let Some(out) = options.get("out") {
        if let Some(parent) = Path::new(out).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(out, report.selected_csv())?;
        println!("wrote {top_k} selected rows to {out}");
    }
    Ok(())
}

/// Print per-row uncertainty lines for `predict --uncertainty`.
/// `outputs` are mean probabilities when `outputs_are_probs`, else
/// raw logits (softmaxed here). Classification only.
fn print_uncertainty(
    model_file: &ModelFile,
    outputs: &[f32],
    output_dim: usize,
    outputs_are_probs: bool,
) -> Result<()> {
    if !model_file.classification {
        return Err(to_engine_error(
            "predict --uncertainty is classification only (regression model given)".into(),
        ));
    }
    println!("uncertainty (heuristic, not calibrated):");
    for (i, chunk) in outputs.chunks(output_dim).enumerate() {
        let probs: Vec<f64> = if outputs_are_probs {
            chunk.iter().map(|v| *v as f64).collect()
        } else {
            softmax(chunk).iter().map(|v| *v as f64).collect()
        };
        let u = uncertainty(&probs)?;
        println!(
            "  row {}: entropy={:.4} normalized={:.4} margin={:.4} least-confidence={:.4} top={:.4}",
            i + 1,
            u.entropy,
            u.normalized_entropy,
            u.margin,
            u.least_confidence,
            u.top_prob
        );
    }
    Ok(())
}

fn cmd_predict(args: &[String]) -> Result<()> {
    let (show_uncertainty, args) =
        extract_bool_flag(args, "uncertainty").map_err(to_engine_error)?;
    let options = parse_options(&args, &["model", "input", "data", "format", "predict-out"])
        .map_err(to_engine_error)?;
    let model_path = required(&options, "model").map_err(to_engine_error)?;
    // Ensemble GGUF bundle: members average their predictions. The
    // first member carries the shared metadata used for rendering;
    // classification outputs are already mean probabilities.
    let model_bytes = std::fs::read(model_path).unwrap_or_default();
    if is_ensemble_gguf(&model_bytes) {
        let ensemble = load_ensemble_gguf(model_path)?;
        let head = ensemble
            .members
            .first()
            .cloned()
            .ok_or_else(|| to_engine_error(format!("{model_path}: ensemble has no members")))?;
        let rows = predict_rows(&options, &head)?;
        let outputs: Vec<f32> = ensemble
            .predict_batch(&rows)?
            .into_iter()
            .flatten()
            .collect();
        let output_dim = head.sizes.last().copied().unwrap_or(0);
        render_and_save_predictions(&options, &head, &rows, &outputs, output_dim, true)?;
        if show_uncertainty {
            print_uncertainty(&head, &outputs, output_dim, true)?;
        }
        return Ok(());
    }
    let model_file = load_mlp_model(model_path)?;
    let model = model_file.to_mlp()?;

    let rows = predict_rows(&options, &model_file)?;

    let standardized: Vec<f32> = rows
        .iter()
        .map(|row| model_file.standardize(row))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    let raw_outputs = model.predict(&standardized, rows.len())?;
    let output_dim = model.output_dim();
    let outputs: Vec<f32> = raw_outputs
        .chunks(output_dim)
        .flat_map(|chunk| model_file.display_outputs(chunk))
        .collect();

    render_and_save_predictions(&options, &model_file, &rows, &outputs, output_dim, false)?;
    if show_uncertainty {
        print_uncertainty(&model_file, &outputs, output_dim, false)?;
    }
    Ok(())
}

/// Feature rows for `predict`: --input one row or --data CSV.
fn predict_rows(
    options: &HashMap<String, String>,
    model_file: &ModelFile,
) -> Result<Vec<Vec<f32>>> {
    if let Some(raw) = options.get("input") {
        let row = raw
            .split(',')
            .map(|s| {
                s.trim()
                    .parse::<f32>()
                    .map_err(|_| format!("--input value {s:?} is not a number"))
            })
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(to_engine_error)?;
        Ok(vec![row])
    } else if let Some(data_path) = options.get("data") {
        let text = std::fs::read_to_string(data_path)?;
        let feature_refs: Vec<&str> = model_file
            .feature_names
            .iter()
            .map(|s| s.as_str())
            .collect();
        formats::csv_feature_rows(&text, &feature_refs)
    } else {
        Err(to_engine_error(
            "predict needs --input \"1.2,3.4\" or --data <file.csv>".into(),
        ))
    }
}

/// Format selection + render + optional --predict-out save, shared by
/// single-model and ensemble predict. `outputs_are_probs` is true for
/// ensemble classification (mean probabilities, no second softmax).
fn render_and_save_predictions(
    options: &HashMap<String, String>,
    model_file: &ModelFile,
    rows: &[Vec<f32>],
    outputs: &[f32],
    output_dim: usize,
    outputs_are_probs: bool,
) -> Result<()> {
    // Format: explicit --format wins, else --predict-out extension, else text.
    let predict_out = options.get("predict-out").cloned();
    let format = match options.get("format").map(|s| s.as_str()) {
        Some(f @ ("text" | "json" | "csv")) => f.to_string(),
        Some(other) => {
            return Err(to_engine_error(format!(
                "unknown --format {other:?} (use text, json or csv)"
            )))
        }
        None => match predict_out
            .as_deref()
            .and_then(|path| Path::new(path).extension())
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref()
        {
            Some("json") => "json".to_string(),
            Some("csv") => "csv".to_string(),
            _ => "text".to_string(),
        },
    };
    let rendered = render_predictions(
        model_file,
        rows,
        outputs,
        output_dim,
        &format,
        outputs_are_probs,
    );
    print!("{rendered}");
    if !rendered.ends_with('\n') {
        println!();
    }
    if let Some(path) = &predict_out {
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path, &rendered)?;
        println!("saved predictions to {path}");
    }
    Ok(())
}

fn render_predictions(
    model_file: &ModelFile,
    rows: &[Vec<f32>],
    outputs: &[f32],
    output_dim: usize,
    format: &str,
    outputs_are_probs: bool,
) -> String {
    let probs_of = |values: &[f32]| -> Vec<f32> {
        if outputs_are_probs {
            values.to_vec()
        } else {
            softmax(values)
        }
    };
    let mut out = String::new();
    match format {
        "json" => {
            out.push_str(
                "[
",
            );
            for (i, row) in rows.iter().enumerate() {
                let values = &outputs[i * output_dim..(i + 1) * output_dim];
                let input_json = row
                    .iter()
                    .map(|v| format!("{v:?}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                if model_file.classification {
                    let probs = probs_of(values);
                    let best = argmax(&probs);
                    let prob_json = model_file
                        .class_names
                        .iter()
                        .zip(&probs)
                        .map(|(name, p)| format!("{}: {p:.6}", json_string(name)))
                        .collect::<Vec<_>>()
                        .join(", ");
                    out.push_str(&format!(
                        "  {{\"input\": [{input_json}], \"prediction\": {}, \"probabilities\": {{{prob_json}}}}}{}
",
                        json_string(&model_file.class_names[best]),
                        if i + 1 < rows.len() { "," } else { "" }
                    ));
                } else {
                    let outputs_json = model_file
                        .output_names
                        .iter()
                        .zip(values)
                        .map(|(name, v)| format!("{}: {v:.6}", json_string(name)))
                        .collect::<Vec<_>>()
                        .join(", ");
                    out.push_str(&format!(
                        "  {{\"input\": [{input_json}], \"outputs\": {{{outputs_json}}}}}{}
",
                        if i + 1 < rows.len() { "," } else { "" }
                    ));
                }
            }
            out.push_str(
                "]
",
            );
        }
        "csv" => {
            let mut header = model_file.feature_names.clone();
            if model_file.classification {
                header.push("prediction".to_string());
                for name in &model_file.class_names {
                    header.push(format!("prob_{name}"));
                }
            } else {
                header.extend(model_file.output_names.iter().cloned());
            }
            out.push_str(&header.join(","));
            out.push('\n');
            for (i, row) in rows.iter().enumerate() {
                let values = &outputs[i * output_dim..(i + 1) * output_dim];
                let mut fields: Vec<String> = row.iter().map(|v| format!("{v}")).collect();
                if model_file.classification {
                    let probs = probs_of(values);
                    fields.push(model_file.class_names[argmax(&probs)].clone());
                    fields.extend(probs.iter().map(|p| format!("{p:.6}")));
                } else {
                    fields.extend(values.iter().map(|v| format!("{v:.6}")));
                }
                out.push_str(&fields.join(","));
                out.push('\n');
            }
        }
        _ => {
            for (i, row) in rows.iter().enumerate() {
                let values = &outputs[i * output_dim..(i + 1) * output_dim];
                let input_str = row
                    .iter()
                    .map(|v| format!("{v}"))
                    .collect::<Vec<_>>()
                    .join(",");
                if model_file.classification {
                    let probs = probs_of(values);
                    let best = argmax(&probs);
                    let prob_str = model_file
                        .class_names
                        .iter()
                        .zip(&probs)
                        .map(|(name, p)| format!("{name}={p:.4}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    out.push_str(&format!(
                        "input [{input_str}] -> prediction: {} (probabilities: {prob_str})
",
                        model_file.class_names[best]
                    ));
                } else {
                    let pred_str = model_file
                        .output_names
                        .iter()
                        .zip(values)
                        .map(|(name, v)| format!("{name}={v:.4}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    out.push_str(&format!(
                        "input [{input_str}] -> prediction: {pred_str}
"
                    ));
                }
            }
        }
    }
    out
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

fn json_string(value: &str) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|e| e / sum).collect()
}

// ----------------------------------------------------------------- inspect

fn cmd_inspect(args: &[String]) -> Result<()> {
    let options = parse_options(args, &["model", "llama-compat"]).map_err(to_engine_error)?;
    let llama_compat = match options.get("llama-compat").map(|v| v.as_str()) {
        None | Some("false") | Some("no") | Some("0") => false,
        Some("true") | Some("yes") | Some("1") => true,
        Some(other) => {
            return Err(to_engine_error(format!(
                "--llama-compat takes true or false, got {other:?}"
            )))
        }
    };
    let model_path = required(&options, "model").map_err(to_engine_error)?;
    let model_bytes = std::fs::read(model_path).unwrap_or_default();
    if is_ensemble_gguf(&model_bytes) {
        let ensemble = load_ensemble_gguf(model_path)?;
        let head = ensemble
            .members
            .first()
            .ok_or_else(|| to_engine_error(format!("{model_path}: ensemble has no members")))?;
        println!("model file: {model_path}");
        println!(
            "task: {} (ensemble of {} MLPs, averaged predictions)",
            if head.classification {
                "classification"
            } else {
                "regression"
            },
            ensemble.len()
        );
        println!("architecture: mmte-ensemble GGUF bundle");
        println!("features: {}", head.feature_names.join(", "));
        if head.classification {
            println!("label: {}", head.label_name);
            println!("classes: {}", head.class_names.join(", "));
        } else {
            println!("outputs: {}", head.output_names.join(", "));
        }
        for (i, member) in ensemble.members.iter().enumerate() {
            println!(
                "member {}: MLP {:?} activation={} final_loss={:.6}",
                i + 1,
                member.sizes,
                member.activation.name(),
                member.final_loss
            );
        }
        println!("parameters: {}", ensemble.param_count());
        return Ok(());
    }
    let model = match load_any_model(model_path)? {
        AnyModelFile::Mlp(model) => model,
        AnyModelFile::Text(model) => {
            println!("model file: {model_path}");
            println!("task: text-generation (tiny GPT)");
            println!(
                "architecture: GPT layers={} heads={} d_model={} context={}",
                model.config.n_layer,
                model.config.n_head,
                model.config.d_model,
                model.config.context
            );
            println!(
                "tokenizer: byte-level BPE, vocab={} ({} merges + 256 bytes + <eos>)",
                model.config.vocab_size,
                model.merges.len()
            );
            println!("parameters: {}", model.param_count());
            println!("trained on: {} tokens", model.train_tokens);
            println!("final train loss: {:.6}", model.final_loss);
            if llama_compat {
                println!(
                    "{}",
                    mm_ai_train_engine::gguf::llama_compat_report(&model).summary()
                );
            }
            return Ok(());
        }
        AnyModelFile::Llama(model) => {
            println!("model file: {model_path}");
            println!("task: text-generation (llama)");
            println!(
                "architecture: llama layers={} heads={} kv_heads={} d_model={} \
                 ffn_dim={} context={} rope_theta={} rms_eps={}",
                model.config.n_layer,
                model.config.n_head,
                model.config.n_kv_head,
                model.config.d_model,
                model.config.ffn_dim,
                model.config.context,
                model.config.rope_theta,
                model.config.rms_eps
            );
            println!(
                "tokenizer: byte-level BPE, vocab={} ({} merges + 256 bytes + <eos>)",
                model.config.vocab_size,
                model.merges.len()
            );
            println!("parameters: {}", model.param_count());
            if let Some(train_tokens) = model.train_tokens {
                println!("trained on: {train_tokens} tokens");
            }
            if let Some(final_loss) = model.final_loss {
                println!("final train loss: {final_loss:.6}");
            }
            if llama_compat {
                println!(
                    "llama-compat: already llama architecture — no conversion \
                     needed; verified in CI against a real llama.cpp build \
                     (tiny models; tokenizer caveat in docs/en/09-llama-gguf.md)"
                );
            }
            return Ok(());
        }
        AnyModelFile::Image(model) => {
            println!("model file: {model_path}");
            println!("task: image-classification (small CNN)");
            println!(
                "architecture: CNN conv3x3({}) -> relu -> pool -> conv3x3({}) -> relu -> pool -> linear({})",
                model.config.channels1, model.config.channels2, model.config.num_classes
            );
            println!(
                "input: {}x{} grayscale",
                model.config.input_size, model.config.input_size
            );
            println!("parameters: {}", model.param_count());
            println!(
                "output spec: classification, classes: {}",
                model.class_names.join(", ")
            );
            println!("trained on: {} images", model.train_images);
            println!("final train loss: {:.6}", model.final_loss);
            if let Some(acc) = model.final_accuracy {
                println!("final accuracy: {:.1}%", acc * 100.0);
            }
            return Ok(());
        }
        AnyModelFile::Audio(model) => {
            println!("model file: {model_path}");
            println!("task: audio-classification (log-mel MLP)");
            println!(
                "architecture: {} log-mel dims -> hidden {:?} -> {} classes",
                model.classifier.input_dim(),
                model.classifier.hidden_sizes(),
                model.classifier.num_classes()
            );
            println!(
                "output spec: classification, classes: {}",
                model.classifier.classes().join(", ")
            );
            println!("trained on: {} audio files", model.train_files);
            println!("final train loss: {:.6}", model.final_loss);
            if let Some(acc) = model.final_accuracy {
                println!("final accuracy: {:.1}%", acc * 100.0);
            }
            return Ok(());
        }
        AnyModelFile::Forecast(model) => {
            println!("model file: {model_path}");
            println!("task: forecasting ({})", model.model.kind().name());
            println!(
                "architecture: window {} -> sizes {:?} -> horizon {}",
                model.model.window(),
                model.model.sizes(),
                model.model.horizon()
            );
            if model.model.is_multivariate() {
                println!(
                    "columns: {} (target: {})",
                    model.model.column_names().join(", "),
                    model.model.target_name().unwrap_or("?")
                );
            }
            println!("trained on: {} points", model.train_points);
            println!(
                "validation MAE: {:.4}  RMSE: {:.4} (naive MAE: {:.4})",
                model.val_mae, model.val_rmse, model.naive_val_mae
            );
            return Ok(());
        }
    };
    println!("model file: {model_path}");
    println!(
        "task: {}",
        if model.classification {
            "classification"
        } else {
            "regression"
        }
    );
    println!("architecture: MLP {:?}", model.sizes);
    println!("activation: {}", model.activation.name());
    println!("parameters: {}", model.param_count());
    println!("features: {}", model.feature_names.join(", "));
    println!("label: {}", model.label_name);
    if model.classification {
        println!(
            "output spec: classification, classes: {}",
            model.class_names.join(", ")
        );
    } else {
        println!(
            "output spec: regression, output name(s): {}",
            model.output_names.join(", ")
        );
    }
    println!("standardization mean: [{}]", join_floats(&model.mean));
    println!("standardization std:  [{}]", join_floats(&model.std));
    println!("final train loss: {:.6}", model.final_loss);
    if let Some(acc) = model.final_accuracy {
        println!("final train accuracy: {:.1}%", acc * 100.0);
    }
    Ok(())
}

fn join_floats(values: &[f32]) -> String {
    values
        .iter()
        .map(|v| format!("{v:.4}"))
        .collect::<Vec<_>>()
        .join(", ")
}

// ------------------------------------------------------------------ export

fn cmd_export(args: &[String]) -> Result<()> {
    let options = parse_options(args, &["model", "out", "quantize", "softmax", "format"])
        .map_err(to_engine_error)?;
    let model_path = required(&options, "model").map_err(to_engine_error)?;
    let out_path = required(&options, "out").map_err(to_engine_error)?;
    let quant = match options.get("quantize").map(|v| v.as_str()) {
        None | Some("f32") => Quantization::F32,
        Some(name @ ("q8_0" | "q8" | "q4_0" | "q4")) => {
            if !out_path.to_lowercase().ends_with(".gguf") {
                return Err(to_engine_error(format!(
                    "--quantize {name} needs a .gguf output file"
                )));
            }
            Quantization::from_name(name).expect("known quantization name")
        }
        Some(other) => {
            return Err(to_engine_error(format!(
                "unknown --quantize {other:?} (use f32, q8_0 or q4_0)"
            )))
        }
    };
    let want_onnx = out_path.to_lowercase().ends_with(".onnx")
        || matches!(options.get("format").map(|v| v.as_str()), Some("onnx"));
    if let Some(fmt) = options.get("format") {
        if fmt == "gguf-llama" {
            // A llama model already is the llama.cpp architecture:
            // rewrite it (honouring --quantize). An mmte-gpt model
            // relabelled `llama` would load in llama.cpp and compute
            // garbage, so refuse before writing anything and explain
            // the blockers.
            return match load_any_model(model_path)? {
                AnyModelFile::Llama(model) => {
                    export_llama_gguf(model_path, out_path, &model, quant)
                }
                AnyModelFile::Text(model) => {
                    mm_ai_train_engine::gguf::check_llama_exportable(&model)
                }
                _ => Err(to_engine_error(
                    "--format gguf-llama applies to text (mmte-gpt/llama) models only".into(),
                )),
            };
        }
        if fmt != "onnx" {
            return Err(to_engine_error(format!(
                "unknown --format {fmt:?} for export (use onnx, gguf-llama, or pick the format by --out extension)"
            )));
        }
    }
    let softmax = match options.get("softmax").map(|v| v.as_str()) {
        None | Some("false") | Some("no") | Some("0") => false,
        Some("true") | Some("yes") | Some("1") => true,
        Some(other) => {
            return Err(to_engine_error(format!(
                "--softmax takes true or false, got {other:?}"
            )))
        }
    };
    let model_bytes = std::fs::read(model_path)?;
    if is_ensemble_gguf(&model_bytes) {
        let ensemble = load_ensemble_gguf(model_path)?;
        if want_onnx {
            if quant != Quantization::F32 {
                return Err(to_engine_error(
                    "--quantize applies to GGUF output, not ONNX".into(),
                ));
            }
            let exported =
                mm_ai_train_engine::onnx::export_ensemble_onnx_first_member(&ensemble, softmax)?;
            if let Some(parent) = Path::new(out_path).parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::write(out_path, &exported.bytes)?;
            println!(
                "exported {model_path} -> {out_path} (ONNX, {} bytes)",
                exported.bytes.len()
            );
            println!("warning: {}", exported.warning);
            return Ok(());
        }
        if !out_path.to_lowercase().ends_with(".gguf") {
            return Err(to_engine_error(
                "ensemble models are GGUF bundles; export to .gguf (or .onnx first-member-only)"
                    .into(),
            ));
        }
        let exported = requantize_ensemble_gguf_bytes(&model_bytes, quant)?;
        if let Some(parent) = Path::new(out_path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(out_path, &exported.bytes)?;
        println!(
            "exported {model_path} -> {out_path} (mmte-ensemble GGUF, {} members, {} parameters, quantization {})",
            exported.members,
            exported.params,
            exported.quantization.name()
        );
        if quant != Quantization::F32 && exported.quantized_tensors == 0 {
            println!(
                "warning: no tensor was eligible for {} quantization (tensors need >=32 elements, multiple of 32); bundle stayed F32",
                quant.name()
            );
        } else if quant != Quantization::F32 {
            println!(
                "quantized {}/{} tensors to {} (lossy; small tensors stay F32)",
                exported.quantized_tensors,
                exported.total_tensors,
                quant.name()
            );
        }
        return Ok(());
    }
    match load_any_model(model_path)? {
        AnyModelFile::Mlp(model) if want_onnx => {
            if quant != Quantization::F32 {
                return Err(to_engine_error(
                    "--quantize applies to GGUF output, not ONNX".into(),
                ));
            }
            let mlp = model.to_mlp()?;
            let bytes = mm_ai_train_engine::onnx::export_mlp_onnx(&mlp, softmax)?;
            if let Some(parent) = Path::new(out_path).parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::write(out_path, &bytes)?;
            println!(
                "exported {model_path} -> {out_path} (ONNX ir 7, opset 13, {} bytes, {} parameters, output: {})",
                bytes.len(),
                model.param_count(),
                if softmax { "class probabilities (Softmax)" } else { "raw logits / regression values" }
            );
            println!(
                "note: ONNX input is the raw feature vector in training order ({});                  apply the model's normalization (mean/std, see inspect) yourself",
                model.feature_names.join(", ")
            );
        }
        AnyModelFile::Mlp(model) => {
            if quant != Quantization::F32 {
                mm_ai_train_engine::gguf::save_mlp_gguf_quantized(out_path, &model, quant)?;
            } else {
                save_model_any(out_path, &model)?;
            }
            println!(
                "exported {model_path} -> {out_path} ({} parameters, self-contained: weights + architecture + features + normalization + output spec)",
                model.param_count()
            );
        }
        AnyModelFile::Text(model) => {
            if want_onnx {
                return Err(to_engine_error(
                    "ONNX export supports MLP models only (this is a text/GPT model)".into(),
                ));
            }
            if quant != Quantization::F32 {
                mm_ai_train_engine::gguf::save_text_gguf_quantized(out_path, &model, quant)?;
            } else {
                save_text_model_any(out_path, &model)?;
            }
            println!(
                "exported {model_path} -> {out_path} ({} parameters, self-contained: weights + GPT config + byte-BPE tokenizer)",
                model.param_count()
            );
        }
        AnyModelFile::Llama(model) => {
            if want_onnx {
                return Err(to_engine_error(
                    "ONNX export supports MLP models only (this is a text/llama model)".into(),
                ));
            }
            export_llama_gguf(model_path, out_path, &model, quant)?;
        }
        AnyModelFile::Image(model) => {
            if want_onnx {
                return Err(to_engine_error(
                    "ONNX export supports MLP models only (this is a CNN image model)".into(),
                ));
            }
            if quant != Quantization::F32 {
                mm_ai_train_engine::gguf::save_image_gguf_quantized(out_path, &model, quant)?;
            } else {
                save_image_model_any(out_path, &model)?;
            }
            println!(
                "exported {model_path} -> {out_path} ({} parameters, self-contained: weights + CNN config + class names)",
                model.param_count()
            );
        }
        AnyModelFile::Audio(model) => {
            if want_onnx {
                return Err(to_engine_error(
                    "ONNX export supports MLP models only (this is an audio model)".into(),
                ));
            }
            if !out_path.to_lowercase().ends_with(".gguf") {
                return Err(to_engine_error(
                    "audio models are GGUF-native; export to .gguf".into(),
                ));
            }
            mm_ai_train_engine::gguf::save_audio_gguf_quantized(out_path, &model, quant)?;
            println!(
                "exported {model_path} -> {out_path} (mmte-audio GGUF, classes: {})",
                model.classifier.classes().join(", ")
            );
        }
        AnyModelFile::Forecast(model) => {
            if want_onnx {
                return Err(to_engine_error(
                    "ONNX export supports MLP models only (this is a forecast model)".into(),
                ));
            }
            if !out_path.to_lowercase().ends_with(".gguf") {
                return Err(to_engine_error(
                    "forecast models are GGUF-native; export to .gguf".into(),
                ));
            }
            mm_ai_train_engine::gguf::save_forecast_gguf_quantized(out_path, &model, quant)?;
            println!(
                "exported {model_path} -> {out_path} (mmte-forecast GGUF, window {}, horizon {})",
                model.model.window(),
                model.model.horizon()
            );
        }
    }
    Ok(())
}

/// Export a llama model as a llama-architecture GGUF (the only
/// format it has), honouring `--quantize`. Shared by plain
/// `export --out x.gguf` and `--format gguf-llama`.
fn export_llama_gguf(
    model_path: &str,
    out_path: &str,
    model: &LlamaModelFile,
    quant: Quantization,
) -> Result<()> {
    if !out_path.to_lowercase().ends_with(".gguf") {
        return Err(to_engine_error(
            "llama models are GGUF-native; export to .gguf \
             (add --quantize q8_0/q4_0 for a smaller llama.cpp file)"
                .into(),
        ));
    }
    model.save_gguf(out_path, quant)?;
    println!(
        "exported {model_path} -> {out_path} ({} parameters, llama architecture{}, \
         self-contained: weights + llama config + byte-BPE tokenizer)",
        model.param_count(),
        match quant {
            Quantization::F32 => String::new(),
            other => format!(", quantized {}", other.name()),
        }
    );
    Ok(())
}

// --------------------------------------------------------------------- bot

fn cmd_bot(args: &[String]) -> Result<()> {
    let options = parse_options(args, &["model"]).map_err(to_engine_error)?;
    let model_path = required(&options, "model").map_err(to_engine_error)?;
    let model_bytes = std::fs::read(model_path)?;
    if is_ensemble_gguf(&model_bytes) {
        return cmd_bot_ensemble(model_path);
    }
    let model_file = load_mlp_model(model_path)?;
    let model = model_file.to_mlp()?;

    println!("Mm AI Train Engine bot");
    println!("မင်္ဂလာပါ! Train ပြီးသား model ကို bot အနေနဲ့ စမ်းနိုင်ပါပြီ။");
    println!("model: {model_path}");
    if model_file.classification {
        println!(
            "task: classification, classes: {}",
            model_file.class_names.join(", ")
        );
    } else {
        println!(
            "task: regression, output: {}",
            model_file.output_names.join(", ")
        );
    }
    println!("features: {}", model_file.feature_names.join(", "));
    println!(
        "Type each feature value when asked, or all values comma-separated. Type quit to exit."
    );

    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    'session: loop {
        let mut row: Vec<f32> = Vec::with_capacity(model_file.feature_names.len());
        let mut feature_idx = 0;
        while feature_idx < model_file.feature_names.len() {
            print!("{}: ", model_file.feature_names[feature_idx]);
            std::io::stdout().flush().ok();
            let Some(line) = lines.next() else {
                println!("\nbye!");
                return Ok(());
            };
            let line = line?;
            let trimmed = line.trim();
            if trimmed.eq_ignore_ascii_case("quit") || trimmed.eq_ignore_ascii_case("exit") {
                println!("bye!");
                return Ok(());
            }
            if feature_idx == 0 && trimmed.contains(',') {
                // One-line mode: all values comma-separated in feature order.
                let parsed: std::result::Result<Vec<f32>, _> = trimmed
                    .split(',')
                    .map(|v| v.trim().parse::<f32>())
                    .collect();
                match parsed {
                    Ok(values) if values.len() == model_file.feature_names.len() => {
                        row = values;
                        break;
                    }
                    Ok(values) => {
                        println!(
                            "expected {} values ({}) but got {}; try again",
                            model_file.feature_names.len(),
                            model_file.feature_names.join(", "),
                            values.len()
                        );
                        continue 'session;
                    }
                    Err(_) => {
                        println!("could not parse numbers from {trimmed:?}; try again");
                        continue 'session;
                    }
                }
            }
            match trimmed.parse::<f32>() {
                Ok(value) if value.is_finite() => {
                    row.push(value);
                    feature_idx += 1;
                }
                _ => {
                    println!(
                        "please enter a number for {} (got {trimmed:?})",
                        model_file.feature_names[feature_idx]
                    );
                }
            }
        }

        let standardized = model_file.standardize(&row)?;
        let outputs = model_file.display_outputs(&model.predict(&standardized, 1)?);
        if model_file.classification {
            let probs = softmax(&outputs);
            let best = argmax(&probs);
            let prob_str = model_file
                .class_names
                .iter()
                .zip(&probs)
                .map(|(name, p)| format!("{name}={p:.4}"))
                .collect::<Vec<_>>()
                .join(", ");
            println!(
                "prediction: {} (probabilities: {prob_str})",
                model_file.class_names[best]
            );
        } else {
            let pred_str = model_file
                .output_names
                .iter()
                .zip(&outputs)
                .map(|(name, v)| format!("{name}={v:.4}"))
                .collect::<Vec<_>>()
                .join(", ");
            println!("prediction: {pred_str}");
        }
    }
}

/// Interactive bot for an ensemble GGUF bundle: same feature prompts
/// as the MLP bot, prediction is the averaged ensemble output.
fn cmd_bot_ensemble(model_path: &str) -> Result<()> {
    let ensemble = load_ensemble_gguf(model_path)?.prepare()?;
    let feature_names: Vec<String> = ensemble.feature_names().to_vec();
    println!(
        "Mm AI Train Engine bot (ensemble of {} members, averaged)",
        ensemble.len()
    );
    println!("မင်္ဂလာပါ! Ensemble model ကို bot အနေနဲ့ စမ်းနိုင်ပါပြီ။");
    println!("model: {model_path}");
    if ensemble.classification() {
        println!(
            "task: classification, classes: {}",
            ensemble.class_names().join(", ")
        );
    } else {
        println!(
            "task: regression, output: {}",
            ensemble.output_names().join(", ")
        );
    }
    println!("features: {}", feature_names.join(", "));
    println!(
        "Type each feature value when asked, or all values comma-separated. Type quit to exit."
    );
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    'session: loop {
        let mut row: Vec<f32> = Vec::with_capacity(feature_names.len());
        let mut feature_idx = 0;
        while feature_idx < feature_names.len() {
            print!("{}: ", feature_names[feature_idx]);
            std::io::stdout().flush().ok();
            let Some(line) = lines.next() else {
                println!("\nbye!");
                return Ok(());
            };
            let line = line?;
            let trimmed = line.trim();
            if trimmed.eq_ignore_ascii_case("quit") || trimmed.eq_ignore_ascii_case("exit") {
                println!("bye!");
                return Ok(());
            }
            if feature_idx == 0 && trimmed.contains(',') {
                let parsed: std::result::Result<Vec<f32>, _> = trimmed
                    .split(',')
                    .map(|v| v.trim().parse::<f32>())
                    .collect();
                match parsed {
                    Ok(values) if values.len() == feature_names.len() => {
                        row = values;
                        break;
                    }
                    Ok(values) => {
                        println!(
                            "expected {} values ({}) but got {}; try again",
                            feature_names.len(),
                            feature_names.join(", "),
                            values.len()
                        );
                        continue 'session;
                    }
                    Err(_) => {
                        println!("could not parse numbers from {trimmed:?}; try again");
                        continue 'session;
                    }
                }
            }
            match trimmed.parse::<f32>() {
                Ok(value) if value.is_finite() => {
                    row.push(value);
                    feature_idx += 1;
                }
                _ => println!(
                    "please enter a number for {} (got {trimmed:?})",
                    feature_names[feature_idx]
                ),
            }
        }
        if ensemble.classification() {
            let probs = ensemble.predict_proba(&row)?;
            let best = argmax(&probs);
            let prob_str = ensemble
                .class_names()
                .iter()
                .zip(&probs)
                .map(|(name, p)| format!("{name}={p:.4}"))
                .collect::<Vec<_>>()
                .join(", ");
            println!(
                "prediction: {} (probabilities: {prob_str}) (ensemble of {} members, averaged)",
                ensemble.class_names()[best],
                ensemble.len()
            );
        } else {
            let outputs = ensemble.predict(&row)?;
            let pred_str = ensemble
                .output_names()
                .iter()
                .zip(&outputs)
                .map(|(name, v)| format!("{name}={v:.4}"))
                .collect::<Vec<_>>()
                .join(", ");
            println!(
                "prediction: {pred_str} (ensemble of {} members, averaged)",
                ensemble.len()
            );
        }
    }
}

// -------------------------------------------------------------------- demo

fn cmd_serve(args: &[String]) -> Result<()> {
    let options = parse_options(args, &["model", "host", "port"]).map_err(to_engine_error)?;
    let model_path = required(&options, "model").map_err(to_engine_error)?;
    let host = options
        .get("host")
        .cloned()
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let port: u16 = options
        .get("port")
        .map(|v| {
            v.parse()
                .map_err(|_| to_engine_error(format!("bad --port {v:?}")))
        })
        .transpose()?
        .unwrap_or(8080);
    if host == "0.0.0.0" || host == "::" {
        eprintln!("warning: binding {host} exposes the model on your network with no auth/TLS");
    }
    let model_bytes = std::fs::read(model_path)?;
    if is_ensemble_gguf(&model_bytes) {
        return serve_ensemble(
            load_ensemble_gguf(model_path)?,
            ServeConfig::new(host, port),
        );
    }
    serve(load_any_model(model_path)?, ServeConfig::new(host, port))
}

fn cmd_telegram(args: &[String]) -> Result<()> {
    let options = parse_options(args, &["model", "token", "api-base"]).map_err(to_engine_error)?;
    let model_path = required(&options, "model").map_err(to_engine_error)?;
    let token = options
        .get("token")
        .cloned()
        .or_else(|| std::env::var("TELEGRAM_BOT_TOKEN").ok())
        .filter(|t| !t.trim().is_empty())
        .ok_or_else(|| {
            to_engine_error(
                "missing Telegram token: pass --token or set TELEGRAM_BOT_TOKEN (from @BotFather)"
                    .to_string(),
            )
        })?;
    let api_base = options.get("api-base").cloned().unwrap_or_default();
    let model_bytes = std::fs::read(model_path)?;
    if is_ensemble_gguf(&model_bytes) {
        return run_bot_ensemble(load_ensemble_gguf(model_path)?, &token, &api_base);
    }
    run_bot(load_any_model(model_path)?, &token, &api_base)
}

fn cmd_demo() -> Result<()> {
    println!("mm-ai-train demo: XOR with MLP [2, 16, 1] (tanh, AdamW, MSE)");
    let dataset = Dataset::regression(
        vec![
            vec![0.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 0.0],
            vec![1.0, 1.0],
        ],
        vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]],
    )?;
    let mut loader = DataLoader::new(dataset, 4, false, 42)?;
    let mut model = Mlp::new(&[2, 16, 1], Activation::Tanh, &mut Rng::new(42))?;
    let mut optimizer = AdamW::new(0.05);
    let mut loss = f64::NAN;
    for epoch in 1..=200 {
        loss = train_epoch_regression(&mut model, &mut loader, &mut optimizer)?;
        if epoch == 1 || epoch % 50 == 0 {
            println!("epoch {epoch}/200  loss {loss:.3e}");
        }
    }
    let preds = model.predict(&[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], 4)?;
    let expected = [0, 1, 1, 0];
    for i in 0..4 {
        let class = if preds[i] > 0.5 { 1 } else { 0 };
        println!(
            "input [{}, {}] -> pred {:.4} class {class} expected {} {}",
            [0, 0, 1, 1][i],
            [0, 1, 0, 1][i],
            preds[i],
            expected[i],
            if class == expected[i] { "OK" } else { "WRONG" }
        );
    }
    println!("demo done: final loss {loss:.3e}");
    Ok(())
}

// -------------------------------------------------------------- train-text

fn load_mlp_model(path: &str) -> Result<ModelFile> {
    match load_any_model(path)? {
        AnyModelFile::Mlp(model) => Ok(model),
        AnyModelFile::Text(_) | AnyModelFile::Llama(_) => Err(to_engine_error(format!(
            "{path} is a text (mmte-gpt/llama) model; use `generate` or `chat`, not predict/bot"
        ))),
        AnyModelFile::Audio(_) | AnyModelFile::Forecast(_) => Err(to_engine_error(format!(
            "{path} is an audio/forecast model; use predict-audio/predict-forecast"
        ))),
        AnyModelFile::Image(_) => Err(to_engine_error(format!(
            "{path} is an image (CNN) model; use `predict-image`, not predict/bot"
        ))),
    }
}

fn load_image_model(path: &str) -> Result<(ImageModelFile, Cnn)> {
    let model_file = match load_any_model(path)? {
        AnyModelFile::Image(model) => model,
        AnyModelFile::Mlp(_) => {
            return Err(to_engine_error(format!(
                "{path} is a tabular MLP model; use `predict` or `bot`, not predict-image"
            )))
        }
        AnyModelFile::Text(_) | AnyModelFile::Llama(_) => {
            return Err(to_engine_error(format!(
            "{path} is a text (mmte-gpt/llama) model; use `generate` or `chat`, not predict-image"
        )))
        }
        AnyModelFile::Audio(_) | AnyModelFile::Forecast(_) => {
            return Err(to_engine_error(format!(
                "{path} is an audio/forecast model; use predict-audio/predict-forecast"
            )))
        }
    };
    let model = model_file.to_cnn()?;
    Ok((model_file, model))
}

/// A loaded text model of either architecture, ready to generate.
/// `generate`/`chat` dispatch on the file's architecture, not a flag.
#[allow(dead_code)] // file kept for inspect-style reporting
enum TextRuntime {
    Mmte {
        file: TextModelFile,
        model: Gpt,
        tokenizer: Tokenizer,
    },
    Llama {
        file: LlamaModelFile,
        model: Llama,
        tokenizer: Tokenizer,
    },
}

impl TextRuntime {
    fn tokenizer(&self) -> &Tokenizer {
        match self {
            TextRuntime::Mmte { tokenizer, .. } | TextRuntime::Llama { tokenizer, .. } => tokenizer,
        }
    }

    fn generate_with_sampling(
        &self,
        prompt: &[usize],
        max_tokens: usize,
        sampling: &SamplingConfig,
        rng: &mut Rng,
    ) -> Result<Vec<usize>> {
        match self {
            TextRuntime::Mmte { model, .. } => {
                model.generate_with_sampling(prompt, max_tokens, sampling, rng)
            }
            TextRuntime::Llama { model, .. } => {
                model.generate_with_sampling(prompt, max_tokens, sampling, rng)
            }
        }
    }
}

fn load_text_model(path: &str) -> Result<TextRuntime> {
    match load_any_model(path)? {
        AnyModelFile::Text(file) => {
            let tokenizer = file.tokenizer()?;
            let model = file.to_gpt()?;
            Ok(TextRuntime::Mmte {
                file,
                model,
                tokenizer,
            })
        }
        AnyModelFile::Llama(file) => {
            let tokenizer = file.tokenizer()?;
            let model = file.to_llama()?;
            Ok(TextRuntime::Llama {
                file,
                model,
                tokenizer,
            })
        }
        AnyModelFile::Mlp(_) => Err(to_engine_error(format!(
            "{path} is a tabular MLP model; use `predict` or `bot`, not generate/chat"
        ))),
        AnyModelFile::Image(_) => Err(to_engine_error(format!(
            "{path} is an image (CNN) model; use `predict-image`, not generate/chat"
        ))),
        AnyModelFile::Audio(_) | AnyModelFile::Forecast(_) => Err(to_engine_error(format!(
            "{path} is an audio/forecast model; use predict-audio/predict-forecast, not generate/chat"
        ))),
    }
}

/// Apply explicit `--lr` / schedule / `--clip` flags over a base
/// [`GptTrainOptions`] (fresh defaults, or a resumed checkpoint's
/// stored options). `total_steps` is the schedule horizon estimate
/// for an explicitly requested schedule.
fn apply_text_option_overrides(
    options: &std::collections::HashMap<String, String>,
    train_options: &mut GptTrainOptions,
    total_steps: u64,
) -> Result<()> {
    if let Some(raw) = options.get("lr") {
        train_options.base_lr = raw
            .parse::<f32>()
            .map_err(|_| to_engine_error(format!("--lr value {raw:?} is not valid")))?;
    }
    if let Some(schedule) = schedule_from_options(options, total_steps)? {
        train_options.schedule = schedule;
        println!(
            "schedule: {} (base lr {})",
            train_options.schedule.name(),
            train_options.base_lr
        );
    }
    if let Some(raw) = options.get("clip") {
        train_options.grad_clip = raw
            .parse::<f32>()
            .map_err(|_| to_engine_error(format!("--clip value {raw:?} is not valid")))?;
        if train_options.grad_clip < 0.0 {
            return Err(to_engine_error("--clip must be >= 0 (0 disables)".into()));
        }
    }
    Ok(())
}

/// On `--resume`, an explicitly given architecture flag must agree
/// with the checkpoint's config (the checkpoint is authoritative;
/// silently training a different shape would corrupt the resume).
fn check_resume_flag<T: PartialEq + std::fmt::Display>(
    options: &std::collections::HashMap<String, String>,
    flag: &str,
    checkpoint_value: T,
    flag_value: T,
) -> Result<()> {
    if options.contains_key(flag) && flag_value != checkpoint_value {
        return Err(to_engine_error(format!(
            "--{flag} {flag_value} does not match the resume checkpoint \
             ({checkpoint_value}); config mismatch — drop the flag or \
             start a fresh run"
        )));
    }
    Ok(())
}

fn cmd_train_text(args: &[String]) -> Result<()> {
    let (augment_flag, args_owned) = extract_bool_flag(args, "augment").map_err(to_engine_error)?;
    let args = &args_owned[..];
    // `--tied-embeddings` may be given bare (meaning true) as well
    // as `--tied-embeddings true|false`, like other boolean flags.
    let args: Vec<String> = {
        let mut out: Vec<String> = Vec::with_capacity(args.len());
        for (i, arg) in args.iter().enumerate() {
            let bare = arg == "--tied-embeddings"
                && args
                    .get(i + 1)
                    .map(|next| next.starts_with("--"))
                    .unwrap_or(true);
            out.push(if bare {
                "--tied-embeddings=true".to_string()
            } else {
                arg.clone()
            });
        }
        out
    };
    let args = &args[..];
    let options = parse_options_with_config(
        args,
        "train-text",
        &[
            "data",
            "out",
            "epochs",
            "layers",
            "heads",
            "d-model",
            "context",
            "vocab",
            "lr",
            "seed",
            "mask-prompt",
            "schedule",
            "warmup",
            "min-lr-ratio",
            "step-size",
            "gamma",
            "clip",
            "arch",
            "ffn-dim",
            "kv-heads",
            "rope-theta",
            "rms-eps",
            "tied-embeddings",
            "aug-copies",
            "aug-dropout",
            "aug-swap",
            "resume",
            "checkpoint-out",
        ],
    )
    .map_err(to_engine_error)?;
    let data_path = required(&options, "data")
        .map_err(to_engine_error)?
        .to_string();
    let out_path = options
        .get("out")
        .cloned()
        .unwrap_or_else(|| "text-model.bin".to_string());
    let epochs: usize = parse_or(&options, "epochs", 30).map_err(to_engine_error)?;
    let layers: usize = parse_or(&options, "layers", 2).map_err(to_engine_error)?;
    let heads: usize = parse_or(&options, "heads", 4).map_err(to_engine_error)?;
    let d_model: usize = parse_or(&options, "d-model", 64).map_err(to_engine_error)?;
    let context: usize = parse_or(&options, "context", 64).map_err(to_engine_error)?;
    let vocab: usize = parse_or(&options, "vocab", 512).map_err(to_engine_error)?;
    let lr: f32 = parse_or(&options, "lr", 0.003).map_err(to_engine_error)?;
    let seed: u64 = parse_or(&options, "seed", 42).map_err(to_engine_error)?;
    let mask_prompt = match options.get("mask-prompt").map(|v| v.as_str()) {
        None | Some("true") | Some("yes") | Some("1") => true,
        Some("false") | Some("no") | Some("0") => false,
        Some(other) => {
            return Err(to_engine_error(format!(
                "--mask-prompt takes true or false, got {other:?}"
            )))
        }
    };
    if epochs == 0 {
        return Err(to_engine_error("--epochs must be at least 1".into()));
    }
    let tied_flag: Option<bool> = match options.get("tied-embeddings").map(|v| v.as_str()) {
        None => None,
        Some("true") | Some("yes") | Some("1") => Some(true),
        Some("false") | Some("no") | Some("0") => Some(false),
        Some(other) => {
            return Err(to_engine_error(format!(
                "--tied-embeddings takes true or false, got {other:?}"
            )))
        }
    };
    let checkpoint_out = options.get("checkpoint-out").cloned();
    if let Some(path) = &checkpoint_out {
        if path == &out_path {
            return Err(to_engine_error(
                "--checkpoint-out must differ from --out (the checkpoint is \
                 a separate file from the finished model)"
                    .into(),
            ));
        }
        if path.to_lowercase().ends_with(".gguf") {
            return Err(to_engine_error(
                "GGUF cannot carry resume state; use --checkpoint-out \
                 <name>.ckpt (a separate checkpoint file)"
                    .into(),
            ));
        }
    }
    // Resume checkpoint (separate MMTC file; model files/GGUF carry
    // no resume state), loaded before arch validation so the arch
    // can be inferred from it.
    let resume_ckpt: Option<TextTrainCheckpoint> = match options.get("resume") {
        Some(path) => Some(load_text_train_checkpoint(path)?),
        None => None,
    };
    if resume_ckpt.is_some() && options.contains_key("seed") {
        println!("warning: --seed is ignored on --resume (RNG state comes from the checkpoint)");
    }
    // Architecture, validated before any data loading so a bad
    // combination fails fast instead of after training.
    let arch = match options.get("arch").map(|v| v.as_str()) {
        Some("mmte") => "mmte",
        Some("llama") => "llama",
        Some(other) => {
            return Err(to_engine_error(format!(
                "--arch must be mmte or llama, got {other:?}"
            )))
        }
        None => resume_ckpt.as_ref().map(|c| c.arch()).unwrap_or("mmte"),
    };
    if let Some(ckpt) = &resume_ckpt {
        if ckpt.arch() != arch {
            return Err(to_engine_error(format!(
                "--arch {arch} does not match the resume checkpoint \
                 (arch {}); config mismatch",
                ckpt.arch()
            )));
        }
        if let Some(tied) = tied_flag {
            if tied != ckpt.tied_embeddings() {
                return Err(to_engine_error(format!(
                    "--tied-embeddings {tied} does not match the resume \
                     checkpoint (tied_embeddings={}); config mismatch",
                    ckpt.tied_embeddings()
                )));
            }
        }
    }
    let tied_embeddings = tied_flag
        .or_else(|| resume_ckpt.as_ref().map(|c| c.tied_embeddings()))
        .unwrap_or(false);
    if arch == "mmte" {
        for flag in ["ffn-dim", "kv-heads", "rope-theta", "rms-eps"] {
            if options.contains_key(flag) {
                return Err(to_engine_error(format!(
                    "--{flag} only applies with --arch llama"
                )));
            }
        }
    }
    if arch == "llama" && !out_path.to_lowercase().ends_with(".gguf") {
        return Err(to_engine_error(
            "llama models are saved as GGUF; use --out <name>.gguf".into(),
        ));
    }
    let ffn_dim: usize = parse_or(&options, "ffn-dim", LlamaConfig::default_ffn_dim(d_model))
        .map_err(to_engine_error)?;
    let kv_heads: usize = parse_or(&options, "kv-heads", heads).map_err(to_engine_error)?;
    let rope_theta: f32 = parse_or(&options, "rope-theta", 10_000.0).map_err(to_engine_error)?;
    let rms_eps: f32 = parse_or(&options, "rms-eps", 0.00001).map_err(to_engine_error)?;
    if arch == "llama" {
        if ffn_dim == 0 {
            return Err(to_engine_error("--ffn-dim must be at least 1".into()));
        }
        if kv_heads == 0 || heads % kv_heads != 0 {
            return Err(to_engine_error(format!(
                "--kv-heads {kv_heads} must be at least 1 and divide --heads {heads}"
            )));
        }
        if heads == 0 || d_model % heads != 0 || (d_model / heads) % 2 != 0 {
            return Err(to_engine_error(format!(
                "head_dim (d_model {d_model} / heads {heads}) must be even for RoPE"
            )));
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(to_engine_error(
                "--rope-theta must be finite and > 0".into(),
            ));
        }
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return Err(to_engine_error("--rms-eps must be finite and > 0".into()));
        }
    }

    let extension = Path::new(&data_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    // Each document is encoded and terminated with <eos>.
    let records: Vec<formats::TextDocument> = match extension.as_str() {
        "txt" | "text" | "md" => {
            let text = std::fs::read_to_string(&data_path)?;
            if text.trim().is_empty() {
                return Err(to_engine_error(format!("{data_path} is empty")));
            }
            vec![formats::TextDocument::Text(text)]
        }
        "jsonl" | "ndjson" => {
            formats::text_records_from_jsonl_str(&std::fs::read_to_string(&data_path)?)?
        }
        "pdf" => {
            let text = pdf::extract_text_from_file(&data_path)?;
            println!(
                "extracted {} characters of text from PDF",
                text.chars().count()
            );
            vec![formats::TextDocument::Text(text)]
        }
        _ => {
            return Err(to_engine_error(format!(
                "unsupported data file {data_path:?}: use .txt, .jsonl or .pdf \
                 ({{\"text\": ..}} / {{\"question\": .., \"answer\": ..}})"
            )))
        }
    };

    let records: Vec<formats::TextDocument> = {
        let aug_copies: Option<usize> = match options.get("aug-copies") {
            Some(_) => Some(parse_or(&options, "aug-copies", 1).map_err(to_engine_error)?),
            None => None,
        };
        if augment_flag || aug_copies.is_some() {
            if resume_ckpt.is_some() {
                return Err(to_engine_error(
                    "--augment cannot combine with --resume (exact resume needs the same data)"
                        .into(),
                ));
            }
            let config = TextAugmentConfig {
                copies: aug_copies.unwrap_or(1),
                dropout_rate: parse_or(&options, "aug-dropout", 0.05).map_err(to_engine_error)?,
                swap_rate: parse_or(&options, "aug-swap", 0.02).map_err(to_engine_error)?,
                seed,
                ..TextAugmentConfig::default()
            };
            let augmented = augment_documents(&records, &config)?;
            println!(
                "text augmentation: {} documents -> {} ({} extra copies each, dropout {}, swap {}; Q&A question only, answer verbatim)",
                records.len(),
                augmented.len(),
                config.copies,
                config.dropout_rate,
                config.swap_rate
            );
            augmented
        } else {
            records
        }
    };
    let documents: Vec<String> = records.iter().map(|r| r.text()).collect();
    let corpus = documents.join("\n");
    let tokenizer = Tokenizer::train(&corpus, vocab)?;
    // One sequence per document, each terminated with <eos>, so Q&A
    // models learn to answer the question rather than memorize order.
    // With --mask-prompt (default), Q&A prompt tokens condition the model
    // but contribute no loss; only answer + <eos> tokens are trained on.
    let sequences: Vec<MaskedSequence> = records
        .iter()
        .map(|record| match record {
            formats::TextDocument::Qa { question, answer } if mask_prompt => {
                let prompt_tokens = tokenizer.encode(&formats::qa_prompt(question));
                let prompt_len = prompt_tokens.len();
                let mut seq = prompt_tokens;
                seq.extend(tokenizer.encode(&format!(" {}", answer.trim())));
                seq.push(EOS_ID);
                MaskedSequence::with_prompt_len(seq, prompt_len)
            }
            _ => {
                let mut seq = tokenizer.encode(&record.text());
                seq.push(EOS_ID);
                Ok(MaskedSequence::unmasked(seq))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let token_count: usize = sequences.iter().map(|seq| seq.tokens.len()).sum();
    if token_count < 2 {
        return Err(to_engine_error("not enough text to train on".into()));
    }

    println!(
        "data: {data_path} ({} document(s), {} characters)",
        documents.len(),
        corpus.chars().count()
    );
    println!(
        "tokenizer: byte-level BPE, vocab {} ({} merges)",
        tokenizer.vocab_size(),
        tokenizer.merges().len()
    );
    println!("tokens: {token_count}");

    // Resume needs the identical tokenizer: the data (and --vocab /
    // --mask-prompt setup) must reproduce the checkpoint's merges,
    // or token ids would mean something else than the weights expect.
    if let Some(ckpt) = &resume_ckpt {
        if ckpt.merges() != tokenizer.merges() {
            return Err(to_engine_error(format!(
                "tokenizer mismatch: this data/--vocab produces {} merges, \
                 the resume checkpoint has {}; exact resume needs the same \
                 data and vocab setup",
                tokenizer.merges().len(),
                ckpt.merges().len()
            )));
        }
        println!(
            "resumed from {}: arch {}, epoch {}, step {}, schedule {} \
             (--epochs counts additional epochs)",
            options.get("resume").map(|v| v.as_str()).unwrap_or(""),
            ckpt.arch(),
            ckpt.state().epoch,
            ckpt.state().options.step,
            ckpt.state().options.schedule.name()
        );
    }

    let print_every = (epochs / 10).max(1);
    // Steps estimate: one optimizer step per sequence per epoch (long
    // sequences split into windows, so this is a lower bound).
    let total_steps = (epochs as u64) * (sequences.len() as u64).max(1);
    let start_epoch = resume_ckpt
        .as_ref()
        .map(|c| c.state().epoch as usize)
        .unwrap_or(0);
    let total_epochs = start_epoch + epochs;
    // Only model construction + train call + save branch on arch;
    // data/tokenizer/masking above are shared verbatim. On resume the
    // checkpoint's config/weights/state are authoritative and
    // explicit arch flags must agree with them (config mismatch is
    // an error); explicit --lr/schedule/--clip override the stored
    // options, as in `train --resume`.
    let on_epoch = |epoch: usize, loss: f64| {
        if epoch == start_epoch + 1 || epoch % print_every == 0 || epoch == total_epochs {
            println!("epoch {epoch}/{total_epochs}  loss {loss:.6}");
        }
    };
    if arch == "llama" {
        let (mut model, mut state) = match resume_ckpt {
            Some(TextTrainCheckpoint::Llama(ckpt)) => {
                let config = ckpt.config;
                check_resume_flag(&options, "layers", config.n_layer, layers)?;
                check_resume_flag(&options, "heads", config.n_head, heads)?;
                check_resume_flag(&options, "d-model", config.d_model, d_model)?;
                check_resume_flag(&options, "context", config.context, context)?;
                check_resume_flag(&options, "kv-heads", config.n_kv_head, kv_heads)?;
                check_resume_flag(&options, "ffn-dim", config.ffn_dim, ffn_dim)?;
                check_resume_flag(&options, "rope-theta", config.rope_theta, rope_theta)?;
                check_resume_flag(&options, "rms-eps", config.rms_eps, rms_eps)?;
                let model = ckpt.to_llama()?;
                let mut state = ckpt.state;
                let horizon = state.options.step + total_steps;
                apply_text_option_overrides(&options, &mut state.options, horizon)?;
                (model, state)
            }
            Some(TextTrainCheckpoint::Gpt(_)) => unreachable!("arch checked above"),
            None => {
                let config = LlamaConfig {
                    vocab_size: tokenizer.vocab_size(),
                    context,
                    d_model,
                    n_layer: layers,
                    n_head: heads,
                    n_kv_head: kv_heads,
                    ffn_dim,
                    rope_theta,
                    rms_eps,
                    tied_embeddings,
                };
                let mut train_options = GptTrainOptions::new(lr);
                apply_text_option_overrides(&options, &mut train_options, total_steps)?;
                (
                    Llama::new(config, &mut Rng::new(seed))?,
                    TextTrainState::new(train_options, seed),
                )
            }
        };
        let config = model.config();
        println!(
            "model: llama layers={} heads={} kv_heads={} d_model={} \
             ffn_dim={} context={} tied_embeddings={}",
            config.n_layer,
            config.n_head,
            config.n_kv_head,
            config.d_model,
            config.ffn_dim,
            config.context,
            config.tied_embeddings
        );
        println!("parameters: {}", model.param_count());
        let final_loss =
            model.train_on_masked_sequences_with_state(&sequences, epochs, &mut state, on_epoch)?;
        println!("final train loss: {final_loss:.6}");
        let model_file = LlamaModelFile {
            config,
            merges: tokenizer.merges().to_vec(),
            final_loss: Some(final_loss),
            train_tokens: Some(token_count),
            params: model.params().to_vec(),
        };
        // Tied: params have no output.weight, so the GGUF omits it
        // and llama.cpp reuses token_embd.weight as the head.
        model_file.save_gguf(&out_path, Quantization::F32)?;
        if let Some(path) = &checkpoint_out {
            save_llama_train_checkpoint(path, &model, tokenizer.merges(), &state)?;
            println!(
                "saved resume checkpoint to {path} (epoch {}, step {})",
                state.epoch, state.options.step
            );
        }
    } else {
        let (mut model, mut state) = match resume_ckpt {
            Some(TextTrainCheckpoint::Gpt(ckpt)) => {
                let config = ckpt.config;
                check_resume_flag(&options, "layers", config.n_layer, layers)?;
                check_resume_flag(&options, "heads", config.n_head, heads)?;
                check_resume_flag(&options, "d-model", config.d_model, d_model)?;
                check_resume_flag(&options, "context", config.context, context)?;
                let model = ckpt.to_gpt()?;
                let mut state = ckpt.state;
                let horizon = state.options.step + total_steps;
                apply_text_option_overrides(&options, &mut state.options, horizon)?;
                (model, state)
            }
            Some(TextTrainCheckpoint::Llama(_)) => unreachable!("arch checked above"),
            None => {
                let config = GptConfig {
                    vocab_size: tokenizer.vocab_size(),
                    context,
                    d_model,
                    n_layer: layers,
                    n_head: heads,
                };
                let mut train_options = GptTrainOptions::new(lr);
                apply_text_option_overrides(&options, &mut train_options, total_steps)?;
                (
                    Gpt::new_with_tied_embeddings(config, &mut Rng::new(seed), tied_embeddings)?,
                    TextTrainState::new(train_options, seed),
                )
            }
        };
        let config = model.config();
        println!(
            "model: tiny GPT layers={} heads={} d_model={} context={} \
             tied_embeddings={}",
            config.n_layer,
            config.n_head,
            config.d_model,
            config.context,
            model.tied_embeddings()
        );
        println!("parameters: {}", model.param_count());
        let final_loss =
            model.train_on_masked_sequences_with_state(&sequences, epochs, &mut state, on_epoch)?;
        println!("final train loss: {final_loss:.6}");
        let model_file = TextModelFile {
            config,
            merges: tokenizer.merges().to_vec(),
            final_loss,
            train_tokens: token_count,
            params: model.params().to_vec(),
        };
        save_text_model_any(&out_path, &model_file)?;
        if let Some(path) = &checkpoint_out {
            save_gpt_train_checkpoint(path, &model, tokenizer.merges(), &state)?;
            println!(
                "saved resume checkpoint to {path} (epoch {}, step {})",
                state.epoch, state.options.step
            );
        }
    }
    println!("saved model to {out_path}");
    Ok(())
}

// ---------------------------------------------------------------- generate

fn cmd_generate(args: &[String]) -> Result<()> {
    let options = parse_options(
        args,
        &[
            "model",
            "prompt",
            "tokens",
            "temperature",
            "top-k",
            "top-p",
            "repetition-penalty",
            "seed",
        ],
    )
    .map_err(to_engine_error)?;
    let model_path = required(&options, "model").map_err(to_engine_error)?;
    let prompt = required(&options, "prompt")
        .map_err(to_engine_error)?
        .to_string();
    let max_tokens: usize = parse_or(&options, "tokens", 80).map_err(to_engine_error)?;
    let sampling = SamplingConfig {
        temperature: parse_or(&options, "temperature", 0.8).map_err(to_engine_error)?,
        top_k: parse_or(&options, "top-k", 40).map_err(to_engine_error)?,
        top_p: parse_or(&options, "top-p", 1.0).map_err(to_engine_error)?,
        repetition_penalty: parse_or(&options, "repetition-penalty", 1.0)
            .map_err(to_engine_error)?,
    };
    // Validate before loading the model: a bad flag value is a
    // clear error (--top-p in (0, 1], --repetition-penalty > 0,
    // --temperature finite), not a silent clamp.
    sampling.validate()?;
    let seed: u64 = parse_or(&options, "seed", 42).map_err(to_engine_error)?;

    let runtime = load_text_model(model_path)?;
    let tokenizer = runtime.tokenizer();
    let prompt_tokens = tokenizer.encode(&prompt);
    if prompt_tokens.is_empty() {
        return Err(to_engine_error("--prompt must be non-empty".into()));
    }
    let generated = runtime.generate_with_sampling(
        &prompt_tokens,
        max_tokens,
        &sampling,
        &mut Rng::new(seed),
    )?;
    let continuation = tokenizer.decode(&generated)?;
    println!("{prompt}{continuation}");
    Ok(())
}

// -------------------------------------------------------------------- chat

fn cmd_chat(args: &[String]) -> Result<()> {
    let options = parse_options(
        args,
        &[
            "model",
            "tokens",
            "temperature",
            "top-k",
            "top-p",
            "repetition-penalty",
            "seed",
        ],
    )
    .map_err(to_engine_error)?;
    let model_path = required(&options, "model").map_err(to_engine_error)?;
    let max_tokens: usize = parse_or(&options, "tokens", 80).map_err(to_engine_error)?;
    let sampling = SamplingConfig {
        temperature: parse_or(&options, "temperature", 0.7).map_err(to_engine_error)?,
        top_k: parse_or(&options, "top-k", 40).map_err(to_engine_error)?,
        top_p: parse_or(&options, "top-p", 1.0).map_err(to_engine_error)?,
        repetition_penalty: parse_or(&options, "repetition-penalty", 1.0)
            .map_err(to_engine_error)?,
    };
    // Validate before loading the model (see cmd_generate).
    sampling.validate()?;
    let seed: u64 = parse_or(&options, "seed", 42).map_err(to_engine_error)?;

    let runtime = load_text_model(model_path)?;
    let tokenizer = runtime.tokenizer();
    println!("Mm AI Train Engine chat");
    println!("မင်္ဂလာပါ! မေးခွန်းမေးပါ၊ model က ဖြေပေးပါမယ်။");
    println!("model: {model_path}");
    println!("Type a question and press Enter. Type quit to exit.");

    let mut rng = Rng::new(seed);
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        print!("you: ");
        std::io::stdout().flush().ok();
        let Some(line) = lines.next() else {
            println!("\nbye!");
            return Ok(());
        };
        let line = line?;
        let question = line.trim();
        if question.eq_ignore_ascii_case("quit") || question.eq_ignore_ascii_case("exit") {
            println!("bye!");
            return Ok(());
        }
        if question.is_empty() {
            continue;
        }
        let prompt = formats::qa_prompt(question);
        let prompt_tokens = tokenizer.encode(&prompt);
        let generated =
            runtime.generate_with_sampling(&prompt_tokens, max_tokens, &sampling, &mut rng)?;
        let answer = tokenizer.decode(&generated)?;
        // Cut anything after a hallucinated next question.
        let answer = answer
            .split("\nQuestion:")
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        println!("bot: {answer}");
    }
}

// ------------------------------------------------------------- train-image

/// Stratified split: per class, the last `fraction` (after a seeded
/// shuffle) goes to validation. Classes with fewer than 5 images stay
/// entirely in training so validation never starves a class.
fn split_dataset(
    dataset: &ImageDataset,
    fraction: f64,
    seed: u64,
) -> (ImageDataset, Option<ImageDataset>) {
    if fraction <= 0.0 {
        return (dataset.clone(), None);
    }
    let mut rng = Rng::new(seed);
    let mut train = ImageDataset {
        size: dataset.size,
        class_names: dataset.class_names.clone(),
        images: Vec::new(),
        labels: Vec::new(),
    };
    let mut val = train.clone();
    for class in 0..dataset.num_classes() {
        let mut indices: Vec<usize> = dataset
            .labels
            .iter()
            .enumerate()
            .filter(|(_, &label)| label == class)
            .map(|(i, _)| i)
            .collect();
        rng.shuffle(&mut indices);
        let val_count = if indices.len() >= 5 {
            ((indices.len() as f64 * fraction).round() as usize).clamp(1, indices.len() - 1)
        } else {
            0
        };
        for (position, &index) in indices.iter().enumerate() {
            let target = if position < val_count {
                &mut val
            } else {
                &mut train
            };
            target.images.push(dataset.images[index].clone());
            target.labels.push(dataset.labels[index]);
        }
    }
    if val.is_empty() {
        (train, None)
    } else {
        (train, Some(val))
    }
}

fn cmd_train_image(args: &[String]) -> Result<()> {
    let (augment_flag, args) = extract_bool_flag(args, "augment").map_err(to_engine_error)?;
    let options = parse_options_with_config(
        &args,
        "train-image",
        &[
            "data",
            "out",
            "epochs",
            "size",
            "channels",
            "classes",
            "val-split",
            "lr",
            "batch",
            "seed",
            "augment",
            "aug-copies",
        ],
    )
    .map_err(to_engine_error)?;
    let augment_flag = augment_flag
        || matches!(
            options.get("augment").map(|s| s.as_str()),
            Some("true" | "yes" | "1")
        );
    let aug_copies: Option<usize> = match options.get("aug-copies") {
        Some(_) => Some(parse_or(&options, "aug-copies", 3).map_err(to_engine_error)?),
        None => None,
    };
    let data_path = required(&options, "data")
        .map_err(to_engine_error)?
        .to_string();
    let out_path = options
        .get("out")
        .cloned()
        .unwrap_or_else(|| "image-model.bin".to_string());
    let epochs: usize = parse_or(&options, "epochs", 30).map_err(to_engine_error)?;
    let size: usize = parse_or(&options, "size", 16).map_err(to_engine_error)?;
    let lr: f32 = parse_or(&options, "lr", 0.005).map_err(to_engine_error)?;
    let batch: usize = parse_or(&options, "batch", 32).map_err(to_engine_error)?;
    let seed: u64 = parse_or(&options, "seed", 42).map_err(to_engine_error)?;
    let val_split: f64 = parse_or(&options, "val-split", 0.2).map_err(to_engine_error)?;
    if epochs == 0 {
        return Err(to_engine_error("--epochs must be at least 1".into()));
    }
    if !(0.0..1.0).contains(&val_split) {
        return Err(to_engine_error("--val-split must be in [0, 1)".into()));
    }
    let channels: Vec<usize> = match options.get("channels") {
        Some(raw) => split_list(raw)
            .iter()
            .map(|v| {
                v.parse::<usize>()
                    .map_err(|_| to_engine_error(format!("--channels value {v:?} is not valid")))
            })
            .collect::<Result<Vec<_>>>()?,
        None => vec![8, 16],
    };
    if channels.len() != 2 {
        return Err(to_engine_error(
            "--channels needs two values, e.g. 8,16".into(),
        ));
    }

    let mut dataset = image::load_folder_dataset(&data_path, size)?;
    if let Some(raw) = options.get("classes") {
        let classes = split_list(raw);
        if classes.len() != dataset.num_classes() {
            return Err(to_engine_error(format!(
                "--classes has {} names but {} class folders were found ({})",
                classes.len(),
                dataset.num_classes(),
                dataset.class_names.join(", ")
            )));
        }
        dataset.class_names = classes;
    }
    let counts = dataset.class_counts();
    println!(
        "data: {data_path} ({} images, {} classes: {})",
        dataset.len(),
        dataset.num_classes(),
        dataset
            .class_names
            .iter()
            .zip(&counts)
            .map(|(name, count)| format!("{name}={count}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let (train_set, val_set) = split_dataset(&dataset, val_split, seed);
    match &val_set {
        Some(val) => println!(
            "split: {} train / {} validation images",
            train_set.len(),
            val.len()
        ),
        None => println!(
            "split: {} train images (no validation split)",
            train_set.len()
        ),
    }
    // Augmentation expands the TRAINING split only, after the split,
    // so validation accuracy stays measured on real, unseen images.
    let train_set = if augment_flag || aug_copies.is_some() {
        let copies = aug_copies.unwrap_or(3);
        let config = AugmentConfig {
            copies_per_image: copies,
            seed,
            ..AugmentConfig::default()
        };
        let expanded = augment_dataset(&train_set, &config)?;
        println!(
            "augmentation: {} train images -> {} ({} augmented copies per image; validation untouched)",
            train_set.len(),
            expanded.len(),
            copies
        );
        expanded
    } else {
        train_set
    };

    let config = CnnConfig {
        input_size: size,
        channels1: channels[0],
        channels2: channels[1],
        num_classes: dataset.num_classes(),
    };
    let mut model = Cnn::new(config, &mut Rng::new(seed))?;
    println!(
        "model: CNN conv3x3({}) -> relu -> pool -> conv3x3({}) -> relu -> pool -> linear({}), input {}x{} grayscale",
        channels[0], channels[1], config.num_classes, size, size
    );
    println!("parameters: {}", model.param_count());

    let print_every = (epochs / 10).max(1);
    let (final_loss, train_accuracy) =
        model.train(&train_set, epochs, batch, lr, seed, |epoch, loss, acc| {
            if epoch == 1 || epoch % print_every == 0 || epoch == epochs {
                println!(
                    "epoch {epoch}/{epochs}  loss {loss:.6}  train accuracy {:.1}%",
                    acc * 100.0
                );
            }
        })?;
    let final_accuracy = match &val_set {
        Some(val) => {
            let acc = model.accuracy(val)?;
            println!("validation accuracy: {:.1}%", acc * 100.0);
            acc
        }
        None => train_accuracy,
    };
    println!("final train loss: {final_loss:.6}");

    let model_file = ImageModelFile {
        config,
        class_names: dataset.class_names.clone(),
        final_loss,
        final_accuracy: Some(final_accuracy),
        train_images: train_set.len(),
        params: model.params().to_vec(),
    };
    save_image_model_any(&out_path, &model_file)?;
    println!("saved model to {out_path}");
    Ok(())
}

// ----------------------------------------------------------- predict-image

fn cmd_predict_image(args: &[String]) -> Result<()> {
    let options = parse_options(args, &["model", "input"]).map_err(to_engine_error)?;
    let model_path = required(&options, "model").map_err(to_engine_error)?;
    let input_path = required(&options, "input").map_err(to_engine_error)?;
    let (model_file, model) = load_image_model(model_path)?;
    let image = image::load_image(input_path)?.resized_square(model_file.config.input_size);
    let probs = model.predict_proba(&image.pixels)?;
    let best = argmax(&probs);
    let prob_str = model_file
        .class_names
        .iter()
        .zip(&probs)
        .map(|(name, p)| format!("{name}={p:.4}"))
        .collect::<Vec<_>>()
        .join(", ");
    println!(
        "input {input_path} -> prediction: {} (probabilities: {prob_str})",
        model_file.class_names[best]
    );
    Ok(())
}

// -------------------------------------------------------------- demo-image

fn cmd_demo_image(args: &[String]) -> Result<()> {
    let options = parse_options_with_config(args, "demo-image", &["epochs", "seed", "out"])
        .map_err(to_engine_error)?;
    let epochs: usize = parse_or(&options, "epochs", 25).map_err(to_engine_error)?;
    let seed: u64 = parse_or(&options, "seed", 42).map_err(to_engine_error)?;
    let mask_prompt = match options.get("mask-prompt").map(|v| v.as_str()) {
        None | Some("true") | Some("yes") | Some("1") => true,
        Some("false") | Some("no") | Some("0") => false,
        Some(other) => {
            return Err(to_engine_error(format!(
                "--mask-prompt takes true or false, got {other:?}"
            )))
        }
    };
    if epochs == 0 {
        return Err(to_engine_error("--epochs must be at least 1".into()));
    }
    let size = 16;
    // Different seeds for train/test so held-out shapes are truly unseen.
    let train_set = image::synthetic_shapes(size, 100, seed);
    let test_set = image::synthetic_shapes(size, 50, seed.wrapping_add(1_000_000));
    println!(
        "mm-ai-train demo-image: synthetic shapes ({}), {}x{} grayscale",
        train_set.class_names.join(", "),
        size,
        size
    );
    println!(
        "data: {} train / {} held-out test images (generated, seed {seed})",
        train_set.len(),
        test_set.len()
    );
    let config = CnnConfig {
        input_size: size,
        channels1: 8,
        channels2: 16,
        num_classes: train_set.num_classes(),
    };
    let mut model = Cnn::new(config, &mut Rng::new(seed))?;
    println!("model: CNN conv3x3(8) -> relu -> pool -> conv3x3(16) -> relu -> pool -> linear(3)");
    println!("parameters: {}", model.param_count());
    if mask_prompt {
        println!("loss masking: Q&A prompts masked (answer-only loss; not comparable to --mask-prompt false)");
    }
    let print_every = (epochs / 5).max(1);
    let (final_loss, train_accuracy) =
        model.train(&train_set, epochs, 32, 0.005, seed, |epoch, loss, acc| {
            if epoch == 1 || epoch % print_every == 0 || epoch == epochs {
                println!(
                    "epoch {epoch}/{epochs}  loss {loss:.6}  train accuracy {:.1}%",
                    acc * 100.0
                );
            }
        })?;
    let test_accuracy = model.accuracy(&test_set)?;
    println!("final train loss: {final_loss:.6}");
    println!("train accuracy: {:.1}%", train_accuracy * 100.0);
    println!(
        "held-out test accuracy: {:.1}% ({} images)",
        test_accuracy * 100.0,
        test_set.len()
    );
    if let Some(out_path) = options.get("out") {
        let model_file = ImageModelFile {
            config,
            class_names: train_set.class_names.clone(),
            final_loss,
            final_accuracy: Some(test_accuracy),
            train_images: train_set.len(),
            params: model.params().to_vec(),
        };
        save_image_model_any(out_path, &model_file)?;
        println!("saved model to {out_path}");
    }
    Ok(())
}

// ------------------------------------------------------------- train-audio

/// One decoded clip kept for augmentation: (samples, sample_rate).
type AudioClip = (Vec<f32>, u32);

fn load_audio_folder(
    data_path: &str,
) -> Result<(Vec<String>, Vec<Vec<f32>>, Vec<usize>, u32, Vec<AudioClip>)> {
    let root = Path::new(data_path);
    let mut class_dirs: Vec<(String, std::path::PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            class_dirs.push((
                entry.file_name().to_string_lossy().to_string(),
                entry.path(),
            ));
        }
    }
    class_dirs.sort_by(|a, b| a.0.cmp(&b.0));
    if class_dirs.len() < 2 {
        return Err(to_engine_error(format!(
            "{data_path}: need at least 2 class sub-folders with .wav/.flac files, found {}",
            class_dirs.len()
        )));
    }
    let mut class_names = Vec::new();
    let mut features = Vec::new();
    let mut labels = Vec::new();
    let mut clips: Vec<AudioClip> = Vec::new();
    let mut sample_rate = 0u32;
    for (label, (name, dir)) in class_dirs.iter().enumerate() {
        let mut files: Vec<std::path::PathBuf> = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("wav") || e.eq_ignore_ascii_case("flac"))
            {
                files.push(path);
            }
        }
        files.sort();
        if files.is_empty() {
            return Err(to_engine_error(format!(
                "class folder {} has no .wav/.flac files",
                dir.display()
            )));
        }
        println!("class {name}: {} audio files", files.len());
        for path in &files {
            let wav = mm_ai_train_engine::audio::decode_audio_file(path).map_err(|e| {
                to_engine_error(format!("{}: cannot decode audio ({e})", path.display()))
            })?;
            if sample_rate == 0 {
                sample_rate = wav.sample_rate;
            }
            features.push(mm_ai_train_engine::audio::extract_features(
                &wav.samples,
                wav.sample_rate,
            ));
            clips.push((wav.samples, wav.sample_rate));
            labels.push(label);
        }
        class_names.push(name.clone());
    }
    Ok((class_names, features, labels, sample_rate, clips))
}

fn parse_hidden(options: &HashMap<String, String>, default: &[usize]) -> Result<Vec<usize>> {
    match options.get("hidden") {
        Some(raw) => split_list(raw)
            .iter()
            .map(|v| {
                v.parse::<usize>()
                    .map_err(|_| to_engine_error(format!("--hidden value {v:?} is not valid")))
            })
            .collect(),
        None => Ok(default.to_vec()),
    }
}

fn cmd_train_audio(args: &[String]) -> Result<()> {
    let (augment, args) = extract_bool_flag(args, "augment").map_err(to_engine_error)?;
    let options = parse_options(
        &args,
        &[
            "data",
            "out",
            "epochs",
            "hidden",
            "lr",
            "seed",
            "val-split",
            "aug-copies",
        ],
    )
    .map_err(to_engine_error)?;
    let data_path = required(&options, "data")
        .map_err(to_engine_error)?
        .to_string();
    let out_path = options
        .get("out")
        .cloned()
        .unwrap_or_else(|| "audio-model.gguf".to_string());
    if !out_path.to_lowercase().ends_with(".gguf") {
        return Err(to_engine_error(
            "audio models are saved as GGUF; use --out <model.gguf>".into(),
        ));
    }
    let epochs: usize = parse_or(&options, "epochs", 60).map_err(to_engine_error)?;
    let lr: f32 = parse_or(&options, "lr", 0.01).map_err(to_engine_error)?;
    let seed: u64 = parse_or(&options, "seed", 42).map_err(to_engine_error)?;
    let val_split: f64 = parse_or(&options, "val-split", 0.2).map_err(to_engine_error)?;
    let hidden = parse_hidden(&options, &[32])?;
    let (class_names, features, labels, sample_rate, clips) = load_audio_folder(&data_path)?;
    println!(
        "data: {data_path} ({} audio files, {} classes: {})",
        features.len(),
        class_names.len(),
        class_names.join(", ")
    );
    // Stratified held-out split when every class has >=5 files.
    let mut rng = Rng::new(seed);
    let mut train_idx: Vec<usize> = Vec::new();
    let mut val_idx: Vec<usize> = Vec::new();
    for label in 0..class_names.len() {
        let mut idx: Vec<usize> = (0..features.len())
            .filter(|&i| labels[i] == label)
            .collect();
        // Fisher-Yates with engine RNG.
        for i in (1..idx.len()).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            idx.swap(i, j);
        }
        let n_val = if idx.len() >= 5 && val_split > 0.0 {
            ((idx.len() as f64 * val_split).round() as usize).clamp(1, idx.len() - 1)
        } else {
            0
        };
        val_idx.extend(&idx[..n_val]);
        train_idx.extend(&idx[n_val..]);
    }
    let pick = |idx: &[usize]| -> (Vec<Vec<f32>>, Vec<usize>) {
        (
            idx.iter().map(|&i| features[i].clone()).collect(),
            idx.iter().map(|&i| labels[i]).collect(),
        )
    };
    let (mut train_x, mut train_y) = pick(&train_idx);
    if augment {
        let copies: usize = parse_or(&options, "aug-copies", 2).map_err(to_engine_error)?;
        if copies == 0 || copies > 10 {
            return Err(to_engine_error(format!(
                "--aug-copies must be 1..=10, got {copies}"
            )));
        }
        if train_idx.len() * copies > 20_000 {
            return Err(to_engine_error(
                "augmentation would add over 20000 clips; lower --aug-copies".into(),
            ));
        }
        // Train clips only: validation stays clean (no leakage).
        let config = AudioAugmentConfig {
            seed,
            ..AudioAugmentConfig::default()
        };
        let mut added = 0usize;
        for (n, &i) in train_idx.iter().enumerate() {
            let (samples, clip_rate) = &clips[i];
            for copy in 0..copies {
                let clip_seed = seed
                    .wrapping_add((n as u64) << 16)
                    .wrapping_add(copy as u64 + 1);
                let augmented = augment_samples(samples, *clip_rate, &config, clip_seed)?;
                train_x.push(mm_ai_train_engine::audio::extract_features(
                    &augmented, *clip_rate,
                ));
                train_y.push(labels[i]);
                added += 1;
            }
        }
        println!("augmentation: +{added} augmented train clips ({copies} per train clip)");
    }
    println!(
        "split: {} train / {} validation files; features: {} log-mel dims",
        train_idx.len(),
        val_idx.len(),
        mm_ai_train_engine::audio::FEATURE_DIM
    );
    let (classifier, report) = mm_ai_train_engine::audio::AudioClassifier::train_at_sample_rate(
        &train_x,
        &train_y,
        class_names.clone(),
        &hidden,
        epochs,
        lr,
        seed,
        sample_rate,
    )?;
    println!("final train loss: {:.6}", report.final_loss);
    println!("train accuracy: {:.1}%", report.accuracy * 100.0);
    let final_accuracy = if val_idx.is_empty() {
        report.accuracy as f64
    } else {
        let correct = val_idx
            .iter()
            .filter(|&&i| classifier.predict(&features[i]) == labels[i])
            .count();
        let acc = correct as f64 / val_idx.len() as f64;
        println!("validation accuracy: {:.1}%", acc * 100.0);
        acc
    };
    let model_file = mm_ai_train_engine::checkpoint::AudioModelFile {
        classifier,
        final_loss: report.final_loss,
        final_accuracy: Some(final_accuracy),
        train_files: train_x.len(),
    };
    mm_ai_train_engine::gguf::save_audio_gguf(&out_path, &model_file)?;
    println!("saved model to {out_path} (mmte-audio GGUF)");
    Ok(())
}

fn cmd_predict_audio(args: &[String]) -> Result<()> {
    let options = parse_options(args, &["model", "input"]).map_err(to_engine_error)?;
    let model_path = required(&options, "model").map_err(to_engine_error)?;
    let input_path = required(&options, "input").map_err(to_engine_error)?;
    let file = match load_any_model(model_path)? {
        AnyModelFile::Audio(file) => file,
        _ => {
            return Err(to_engine_error(format!(
                "{model_path} is not an audio (mmte-audio) model; use train-audio first"
            )))
        }
    };
    let wav = mm_ai_train_engine::audio::decode_audio_file(Path::new(input_path))?;
    let probs = file.classifier.predict_wav(&wav);
    let best = argmax(&probs);
    let prob_str = file
        .classifier
        .classes()
        .iter()
        .zip(&probs)
        .map(|(name, p)| format!("{name}={p:.4}"))
        .collect::<Vec<_>>()
        .join(", ");
    println!(
        "input {input_path} -> prediction: {} (probabilities: {prob_str})",
        file.classifier.classes()[best]
    );
    Ok(())
}

fn cmd_demo_audio(args: &[String]) -> Result<()> {
    let options = parse_options(args, &["epochs", "seed", "out"]).map_err(to_engine_error)?;
    let epochs: usize = parse_or(&options, "epochs", 150).map_err(to_engine_error)?;
    let seed: u64 = parse_or(&options, "seed", 42).map_err(to_engine_error)?;
    let sample_rate = 16_000u32;
    let freqs = [220.0f32, 440.0, 880.0];
    let class_names: Vec<String> = vec!["low".into(), "mid".into(), "high".into()];
    let make = |rng: &mut Rng, per_class: usize| -> (Vec<Vec<f32>>, Vec<usize>) {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for (label, &freq) in freqs.iter().enumerate() {
            for _ in 0..per_class {
                let phase = rng.next_f32() * std::f32::consts::TAU;
                let amp = 0.5 + rng.next_f32() * 0.5;
                let detune = 1.0 + (rng.next_f32() - 0.5) * 0.04;
                let samples: Vec<f32> = (0..sample_rate as usize / 2)
                    .map(|i| {
                        let t = i as f32 / sample_rate as f32;
                        amp * (std::f32::consts::TAU * freq * detune * t + phase).sin()
                            + (rng.next_f32() - 0.5) * 0.05
                    })
                    .collect();
                x.push(mm_ai_train_engine::audio::extract_features(
                    &samples,
                    sample_rate,
                ));
                y.push(label);
            }
        }
        (x, y)
    };
    let (train_x, train_y) = make(&mut Rng::new(seed), 12);
    let (test_x, test_y) = make(&mut Rng::new(seed.wrapping_add(1_000_000)), 6);
    println!("mm-ai-train demo-audio: synthetic tones low=220Hz mid=440Hz high=880Hz");
    println!(
        "data: {} train / {} held-out test clips (generated, seed {seed})",
        train_x.len(),
        test_x.len()
    );
    let (classifier, report) = mm_ai_train_engine::audio::AudioClassifier::train_at_sample_rate(
        &train_x,
        &train_y,
        class_names,
        &[64],
        epochs,
        0.01,
        seed,
        sample_rate,
    )?;
    let correct = test_x
        .iter()
        .zip(&test_y)
        .filter(|(x, &y)| classifier.predict(x) == y)
        .count();
    let acc = correct as f64 / test_x.len() as f64;
    println!("final train loss: {:.6}", report.final_loss);
    println!("train accuracy: {:.1}%", report.accuracy * 100.0);
    println!(
        "held-out test accuracy: {:.1}% ({} clips)",
        acc * 100.0,
        test_x.len()
    );
    if let Some(out_path) = options.get("out") {
        let model_file = mm_ai_train_engine::checkpoint::AudioModelFile {
            classifier,
            final_loss: report.final_loss,
            final_accuracy: Some(acc),
            train_files: train_x.len(),
        };
        mm_ai_train_engine::gguf::save_audio_gguf(out_path, &model_file)?;
        println!("saved model to {out_path} (mmte-audio GGUF)");
    }
    Ok(())
}

// ---------------------------------------------------------- train-forecast

fn cmd_train_forecast(args: &[String]) -> Result<()> {
    let (future_exog, args) = extract_bool_flag(args, "future-exog").map_err(to_engine_error)?;
    let options = parse_options(
        &args,
        &[
            "data", "out", "window", "horizon", "epochs", "hidden", "lr", "seed", "column",
            "columns", "target", "model",
        ],
    )
    .map_err(to_engine_error)?;
    let data_path = required(&options, "data")
        .map_err(to_engine_error)?
        .to_string();
    let out_path = options
        .get("out")
        .cloned()
        .unwrap_or_else(|| "forecast-model.gguf".to_string());
    if !out_path.to_lowercase().ends_with(".gguf") {
        return Err(to_engine_error(
            "forecast models are saved as GGUF; use --out <model.gguf>".into(),
        ));
    }
    let window: usize = parse_or(&options, "window", 24).map_err(to_engine_error)?;
    let horizon: usize = parse_or(&options, "horizon", 6).map_err(to_engine_error)?;
    let epochs: usize = parse_or(&options, "epochs", 100).map_err(to_engine_error)?;
    let lr: f32 = parse_or(&options, "lr", 0.01).map_err(to_engine_error)?;
    let seed: u64 = parse_or(&options, "seed", 42).map_err(to_engine_error)?;
    let kind = match options.get("model") {
        None => mm_ai_train_engine::forecast::ForecastKind::Mlp,
        Some(name) => mm_ai_train_engine::forecast::ForecastKind::from_name(name)
            .ok_or_else(|| to_engine_error(format!("--model {name:?}: use mlp or gru")))?,
    };
    let hidden = match kind {
        mm_ai_train_engine::forecast::ForecastKind::Gru => parse_hidden(&options, &[32])?,
        mm_ai_train_engine::forecast::ForecastKind::Mlp => parse_hidden(&options, &[64, 32])?,
    };
    let text = std::fs::read_to_string(&data_path)?;
    // Multivariate (--columns a,b,c --target a) or the legacy
    // univariate path, unchanged. `series` is the target column in
    // both cases (for the next-values forecast print + train_points).
    let columns: Vec<String> = match options.get("columns") {
        Some(raw) => split_list(raw),
        None => Vec::new(),
    };
    let (model, report, series) = if !columns.is_empty() {
        if options.contains_key("column") {
            return Err(to_engine_error(
                "--column is univariate; use --columns a,b,c --target a for multivariate".into(),
            ));
        }
        let target = required(&options, "target").map_err(to_engine_error)?;
        let target_idx = columns.iter().position(|c| c == target).ok_or_else(|| {
            to_engine_error(format!(
                "--target {target:?} is not one of --columns {}",
                columns.join(",")
            ))
        })?;
        let refs: Vec<&str> = columns.iter().map(|s| s.as_str()).collect();
        let multi = mm_ai_train_engine::forecast::parse_series_csv_multi(&text, &refs)?;
        let points = multi.first().map_or(0, |c| c.len());
        println!(
            "data: {data_path} ({points} points, columns {}, target {target}, model {}, window {window}, horizon {horizon})",
            columns.join(", "),
            kind.name()
        );
        let (mut model, report) = if future_exog {
            mm_ai_train_engine::forecast::ForecastModel::train_multi_with_kind_future_exog(
                kind, &multi, target_idx, window, horizon, &hidden, epochs, lr, seed,
            )?
        } else {
            mm_ai_train_engine::forecast::ForecastModel::train_multi_with_kind(
                kind, &multi, target_idx, window, horizon, &hidden, epochs, lr, seed,
            )?
        };
        model.set_column_names(columns.clone())?;
        if future_exog {
            println!(
                "future-exog model: next forecast needs the known future values of {} — predict with --future-data <future.csv>",
                model.exog_column_names().join(", ")
            );
        } else {
            let forecast = model.predict_multi_columns(&multi)?;
            println!(
                "next {horizon} forecast ({target}): [{}]",
                forecast
                    .iter()
                    .map(|v| format!("{v:.4}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        (model, report, multi[target_idx].clone())
    } else {
        if future_exog {
            return Err(to_engine_error(
                "--future-exog needs --columns a,b,c --target a (multivariate)".into(),
            ));
        }
        if options.contains_key("target") {
            return Err(to_engine_error(
                "--target needs --columns a,b,c (multivariate);                  use --column for a single column"
                    .into(),
            ));
        }
        let series = mm_ai_train_engine::forecast::parse_series_csv(
            &text,
            options.get("column").map(|s| s.as_str()),
        )?;
        println!(
            "data: {data_path} ({} points, model {}, window {window}, horizon {horizon})",
            series.len(),
            kind.name()
        );
        let (model, report) = mm_ai_train_engine::forecast::ForecastModel::train_with_kind(
            kind, &series, window, horizon, &hidden, epochs, lr, seed,
        )?;
        (model, report, series)
    };
    println!("final train loss: {:.6}", report.final_loss);
    println!("train MAE: {:.4}", report.train_mae);
    println!(
        "validation MAE: {:.4}  RMSE: {:.4}",
        report.val_mae, report.val_rmse
    );
    println!(
        "naive baseline (last value) validation MAE: {:.4}  RMSE: {:.4}",
        report.naive_val_mae, report.naive_val_rmse
    );
    if let Some(calibration) = model.interval_calibration() {
        println!(
            "interval calibration: {} validation windows, mean 90% half-width {:.4} (approximate coverage; predict with --interval 80|90|95)",
            calibration.windows(),
            calibration.mean_half_width(90).unwrap_or(0.0)
        );
    }
    if report.val_mae < report.naive_val_mae {
        println!("model beats the naive baseline on held-out data");
    } else {
        println!("note: model does not beat the naive baseline yet; try more data/epochs");
    }
    if !model.is_multivariate() {
        let forecast = model.predict(&series)?;
        println!(
            "next {horizon} forecast: [{}]",
            forecast
                .iter()
                .map(|v| format!("{v:.4}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    let model_file = mm_ai_train_engine::checkpoint::ForecastModelFile {
        model,
        val_mae: report.val_mae as f64,
        val_rmse: report.val_rmse as f64,
        naive_val_mae: report.naive_val_mae as f64,
        naive_val_rmse: report.naive_val_rmse as f64,
        train_points: series.len(),
    };
    mm_ai_train_engine::gguf::save_forecast_gguf(&out_path, &model_file)?;
    println!("saved model to {out_path} (mmte-forecast GGUF)");
    Ok(())
}

fn cmd_predict_forecast(args: &[String]) -> Result<()> {
    let options = parse_options(
        args,
        &[
            "model",
            "input",
            "data",
            "column",
            "columns",
            "interval",
            "future-data",
        ],
    )
    .map_err(to_engine_error)?;
    let interval: Option<u8> = match options.get("interval") {
        None => None,
        Some(raw) => match raw.parse::<u8>() {
            Ok(level @ (80 | 90 | 95)) => Some(level),
            _ => {
                return Err(to_engine_error(format!(
                    "--interval {raw:?}: use 80, 90, or 95"
                )))
            }
        },
    };
    let model_path = required(&options, "model").map_err(to_engine_error)?;
    let file = match load_any_model(model_path)? {
        AnyModelFile::Forecast(file) => file,
        _ => {
            return Err(to_engine_error(format!(
                "{model_path} is not a forecast (mmte-forecast) model; use train-forecast first"
            )))
        }
    };
    // Interval forecasts carry point+lower+upper per step; plain
    // forecasts keep the historical one-line format.
    let intervals: Option<Vec<mm_ai_train_engine::forecast::ForecastInterval>>;
    let forecast = if file.model.is_multivariate() {
        // Multivariate: --data CSV carrying the model's stored
        // columns (or --columns to name them in the file).
        if options.contains_key("input") || options.contains_key("column") {
            return Err(to_engine_error(format!(
                "this is a multivariate forecast model (columns {}, target {});                  predict with --data <file.csv> carrying those columns",
                file.model.column_names().join(", "),
                file.model.target_name().unwrap_or("?")
            )));
        }
        let data_path = required(&options, "data").map_err(to_engine_error)?;
        let columns: Vec<String> = match options.get("columns") {
            Some(raw) => split_list(raw),
            None => file.model.column_names().to_vec(),
        };
        if columns.len() != file.model.n_columns() {
            return Err(to_engine_error(format!(
                "--columns has {} name(s) but the model takes {} columns ({})",
                columns.len(),
                file.model.n_columns(),
                file.model.column_names().join(", ")
            )));
        }
        let text = std::fs::read_to_string(data_path)?;
        let refs: Vec<&str> = columns.iter().map(|s| s.as_str()).collect();
        let multi = mm_ai_train_engine::forecast::parse_series_csv_multi(&text, &refs)?;
        if file.model.future_exog() {
            let future_path = options.get("future-data").ok_or_else(|| {
                to_engine_error(format!(
                    "this is a future-exog forecast model; predict with --future-data <future.csv> carrying the known future values of {} (header + {} rows)",
                    file.model.exog_column_names().join(", "),
                    file.model.horizon()
                ))
            })?;
            let future_text = std::fs::read_to_string(future_path)?;
            let future = mm_ai_train_engine::forecast::parse_future_exog_csv(
                &future_text,
                &file.model.exog_column_names(),
                file.model.horizon(),
            )?;
            match interval {
                Some(level) => {
                    let rows = file
                        .model
                        .predict_future_exog_columns_with_interval(&multi, &future, level)?;
                    let point = rows.iter().map(|r| r.point).collect();
                    intervals = Some(rows);
                    point
                }
                None => {
                    intervals = None;
                    file.model.predict_future_exog_columns(&multi, &future)?
                }
            }
        } else {
            if options.contains_key("future-data") {
                return Err(to_engine_error(
                    "--future-data is for future-exog models; this model was not trained with --future-exog".into(),
                ));
            }
            match interval {
                Some(level) => {
                    let rows = file
                        .model
                        .predict_multi_columns_with_interval(&multi, level)?;
                    let point = rows.iter().map(|r| r.point).collect();
                    intervals = Some(rows);
                    point
                }
                None => {
                    intervals = None;
                    file.model.predict_multi_columns(&multi)?
                }
            }
        }
    } else {
        if options.contains_key("future-data") {
            return Err(to_engine_error(
                "--future-data is for future-exog models; this model is univariate".into(),
            ));
        }
        if options.contains_key("columns") {
            return Err(to_engine_error(
                "--columns is for multivariate models; this model is univariate                  (use --column or --input)"
                    .into(),
            ));
        }
        let recent: Vec<f32> = if let Some(input) = options.get("input") {
            input
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .map(|v| {
                    v.parse::<f32>().map_err(|_| {
                        to_engine_error(format!("--input value {v:?} is not a number"))
                    })
                })
                .collect::<Result<Vec<_>>>()?
        } else if let Some(data_path) = options.get("data") {
            let text = std::fs::read_to_string(data_path)?;
            mm_ai_train_engine::forecast::parse_series_csv(
                &text,
                options.get("column").map(|s| s.as_str()),
            )?
        } else {
            return Err(to_engine_error(
                "predict-forecast needs --input \"v1,v2,...\" or --data <file.csv>".into(),
            ));
        };
        match interval {
            Some(level) => {
                let rows = file.model.predict_with_interval(&recent, level)?;
                let point = rows.iter().map(|r| r.point).collect();
                intervals = Some(rows);
                point
            }
            None => {
                intervals = None;
                file.model.predict(&recent)?
            }
        }
    };
    match (&intervals, interval) {
        (Some(rows), Some(level)) => {
            println!("forecast (next {} values, {level}% interval):", rows.len());
            for (step, row) in rows.iter().enumerate() {
                println!(
                    "  step {}: {:.4} [{:.4}, {:.4}]",
                    step + 1,
                    row.point,
                    row.lower,
                    row.upper
                );
            }
        }
        _ => {
            println!(
                "forecast (next {} values): [{}]",
                forecast.len(),
                forecast
                    .iter()
                    .map(|v| format!("{v:.4}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
    Ok(())
}

fn to_engine_error(message: String) -> mm_ai_train_engine::error::Error {
    mm_ai_train_engine::error::Error::ShapeMismatch(message)
}
