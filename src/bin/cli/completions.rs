//! Shell completion generation for `mm-ai-train completions <shell>`.
//!
//! [`COMMANDS`] is the single table of subcommands and flags that the
//! bash, zsh and fish scripts are generated from, so the three shells
//! can never drift apart. When a subcommand or flag is added to the
//! CLI, add it here too: the unit tests below assert every table entry
//! appears in every shell's output, and `tests/cli_polish.rs` asserts
//! every command's `--help` mentions every flag in this table, which
//! keeps table, help text and the real parser in sync.
//!
//! Descriptions are short English (completion menus are narrow); the
//! full EN+MY documentation lives in `--help`.

/// What kind of value a flag takes, for completion purposes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ValueKind {
    /// Boolean flag, no value (e.g. `bench --quick`).
    None,
    /// Free-form value (number, name, text): no completion offered.
    Free,
    /// A file or folder path: complete filenames.
    File,
    /// One of a fixed set of choices.
    Choices(&'static [&'static str]),
}

/// One `--flag` of a subcommand.
#[derive(Clone, Copy, Debug)]
pub struct FlagSpec {
    /// Flag name without the leading `--`.
    pub name: &'static str,
    /// Short description shown in completion menus.
    pub help: &'static str,
    pub value: ValueKind,
}

/// One subcommand.
#[derive(Clone, Copy, Debug)]
pub struct CommandSpec {
    pub name: &'static str,
    /// Short description shown in completion menus.
    pub help: &'static str,
    pub flags: &'static [FlagSpec],
    /// Positional argument choices, if the command takes one
    /// (only `completions <shell>` today).
    pub positional: &'static [&'static str],
}

const fn flag(name: &'static str, help: &'static str, value: ValueKind) -> FlagSpec {
    FlagSpec { name, help, value }
}

const SCHEDULES: ValueKind = ValueKind::Choices(&["constant", "cosine", "warmup-cosine", "step"]);
const CONFIG_FLAG: FlagSpec = flag(
    "config",
    "Config file with default options (key=value)",
    ValueKind::File,
);

/// Every subcommand, in the order shown by `mm-ai-train --help`.
/// `--help`/`-h` are added by the generators for every command.
pub const COMMANDS: &[CommandSpec] = &[
    CommandSpec {
        name: "train",
        help: "Train a model from CSV/JSONL/SQLite",
        positional: &[],
        flags: &[
            flag(
                "data",
                "Training file (.csv, .jsonl or SQLite .db)",
                ValueKind::File,
            ),
            flag("table", "Table name for SQLite data", ValueKind::Free),
            flag("label", "Label column for classification", ValueKind::Free),
            flag(
                "target",
                "Target column(s) for regression, comma-separated",
                ValueKind::Free,
            ),
            flag(
                "features",
                "Feature columns, comma-separated",
                ValueKind::Free,
            ),
            flag(
                "task",
                "Task kind",
                ValueKind::Choices(&["classification", "regression"]),
            ),
            flag("epochs", "Training epochs", ValueKind::Free),
            flag("hidden", "Hidden layers, e.g. 16,8", ValueKind::Free),
            flag(
                "activation",
                "Activation function",
                ValueKind::Choices(&["relu", "tanh", "sigmoid"]),
            ),
            flag("lr", "Learning rate", ValueKind::Free),
            flag("batch", "Batch size", ValueKind::Free),
            flag("seed", "Random seed", ValueKind::Free),
            flag("schedule", "Learning-rate schedule", SCHEDULES),
            flag("warmup", "LR warmup optimizer steps", ValueKind::Free),
            flag(
                "min-lr-ratio",
                "LR floor as fraction of --lr",
                ValueKind::Free,
            ),
            flag("step-size", "Step-decay interval in steps", ValueKind::Free),
            flag("gamma", "Step-decay factor", ValueKind::Free),
            flag(
                "clip",
                "Gradient clipping max norm, 0 = off",
                ValueKind::Free,
            ),
            flag(
                "patience",
                "Early stopping patience, 0 = off",
                ValueKind::Free,
            ),
            flag(
                "min-delta",
                "Early stopping min improvement",
                ValueKind::Free,
            ),
            flag("val-split", "Held-out validation fraction", ValueKind::Free),
            flag(
                "resume",
                "Checkpoint to continue training from",
                ValueKind::File,
            ),
            flag(
                "ensemble",
                "Train N bagged members into one GGUF bundle",
                ValueKind::Free,
            ),
            flag(
                "no-bootstrap",
                "Ensemble without bootstrap resampling",
                ValueKind::None,
            ),
            flag(
                "classes",
                "Custom class names, comma-separated",
                ValueKind::Free,
            ),
            flag(
                "output-name",
                "Regression output name(s), comma-separated",
                ValueKind::Free,
            ),
            flag("out", "Model file to write", ValueKind::File),
            CONFIG_FLAG,
        ],
    },
    CommandSpec {
        name: "tune",
        help: "Hyperparameter search (grid/random) for a tabular MLP",
        positional: &[],
        flags: &[
            flag("data", "CSV training file", ValueKind::File),
            flag(
                "label",
                "Label/target column(s), comma-separated",
                ValueKind::Free,
            ),
            flag(
                "task",
                "Task kind",
                ValueKind::Choices(&["classification", "regression"]),
            ),
            flag(
                "search",
                "Search kind",
                ValueKind::Choices(&["grid", "random"]),
            ),
            flag("trials", "Random-search draws", ValueKind::Free),
            flag("lrs", "Candidate learning rates", ValueKind::Free),
            flag("hidden", "Candidate hidden widths", ValueKind::Free),
            flag("epochs", "Candidate epoch counts", ValueKind::Free),
            flag(
                "val-fraction",
                "Held-out validation fraction",
                ValueKind::Free,
            ),
            flag("seed", "Random seed", ValueKind::Free),
            flag("batch-size", "Mini-batch size", ValueKind::Free),
            flag(
                "log-uniform-lr",
                "Random search: sample lr log-uniformly",
                ValueKind::None,
            ),
            flag("lr-range", "Log-uniform lr range lo,hi", ValueKind::Free),
            flag(
                "activation",
                "Activation function",
                ValueKind::Choices(&["relu", "tanh", "sigmoid"]),
            ),
            flag("out", "Model file to write", ValueKind::File),
        ],
    },
    CommandSpec {
        name: "cv",
        help: "K-fold cross-validation metrics for a tabular MLP",
        positional: &[],
        flags: &[
            flag("data", "CSV training file", ValueKind::File),
            flag(
                "label",
                "Label/target column(s), comma-separated",
                ValueKind::Free,
            ),
            flag(
                "task",
                "Task kind",
                ValueKind::Choices(&["classification", "regression"]),
            ),
            flag("folds", "Number of folds (2..=20)", ValueKind::Free),
            flag("hidden", "Hidden width (single layer)", ValueKind::Free),
            flag("epochs", "Training epochs per fold", ValueKind::Free),
            flag("lr", "Learning rate", ValueKind::Free),
            flag("batch-size", "Mini-batch size", ValueKind::Free),
            flag("seed", "Random seed", ValueKind::Free),
            flag(
                "no-shuffle",
                "Do not shuffle before splitting",
                ValueKind::None,
            ),
        ],
    },
    CommandSpec {
        name: "explain",
        help: "Permutation feature importance for a tabular model",
        positional: &[],
        flags: &[
            flag("model", "Trained MLP or ensemble GGUF", ValueKind::File),
            flag("data", "CSV with feature + label columns", ValueKind::File),
            flag("label", "Label/target column", ValueKind::Free),
            flag("repeats", "Shuffles per feature (1..=100)", ValueKind::Free),
            flag("seed", "Random seed", ValueKind::Free),
            flag("json", "Print JSON instead of a table", ValueKind::None),
        ],
    },
    CommandSpec {
        name: "evaluate",
        help: "Held-out metrics: confusion, ROC/PR AUC, calibration, drift",
        positional: &[],
        flags: &[
            flag("model", "Trained MLP or ensemble GGUF", ValueKind::File),
            flag("data", "CSV with feature + label columns", ValueKind::File),
            flag("label", "Label/target column(s)", ValueKind::Free),
            flag("reference", "Reference CSV for drift PSI", ValueKind::File),
            flag("psi-bins", "PSI quantile bins (2..=50)", ValueKind::Free),
            flag(
                "calibration-bins",
                "Calibration bins (2..=50)",
                ValueKind::Free,
            ),
            flag("json", "Print JSON instead of a table", ValueKind::None),
        ],
    },
    CommandSpec {
        name: "prune",
        help: "Magnitude pruning with sparsity report",
        positional: &[],
        flags: &[
            flag("model", "Trained MLP or ensemble GGUF", ValueKind::File),
            flag(
                "out",
                "Pruned model file (same format family)",
                ValueKind::File,
            ),
            flag(
                "sparsity",
                "Fraction of weights to zero (0..=0.95)",
                ValueKind::Free,
            ),
            flag(
                "scope",
                "Ranking scope",
                ValueKind::Choices(&["global", "per-layer"]),
            ),
            flag(
                "data",
                "CSV for metric + fine-tune recovery",
                ValueKind::File,
            ),
            flag("label", "Label/target column", ValueKind::Free),
            flag("epochs", "Fine-tune epochs (needs --data)", ValueKind::Free),
            flag("lr", "Fine-tune learning rate", ValueKind::Free),
            flag("batch", "Fine-tune batch size", ValueKind::Free),
            flag("seed", "Random seed", ValueKind::Free),
            flag(
                "quantize",
                "GGUF quantization",
                ValueKind::Choices(&["f32", "q8_0", "q4_0"]),
            ),
            flag("json", "Print JSON instead of a table", ValueKind::None),
        ],
    },
    CommandSpec {
        name: "distill",
        help: "Distill an ensemble/single teacher into one MLP",
        positional: &[],
        flags: &[
            flag("teacher", "Ensemble GGUF or single model", ValueKind::File),
            flag(
                "data",
                "CSV transfer rows (labels optional)",
                ValueKind::File,
            ),
            flag("out", "Student model file to write", ValueKind::File),
            flag("temperature", "Soft-target temperature", ValueKind::Free),
            flag("alpha", "Weight on soft term (0..=1)", ValueKind::Free),
            flag("hidden", "Student hidden size", ValueKind::Free),
            flag("epochs", "Training epochs", ValueKind::Free),
            flag("lr", "Learning rate", ValueKind::Free),
            flag("batch", "Batch size", ValueKind::Free),
            flag("seed", "Random seed", ValueKind::Free),
            flag("json", "Print JSON instead of a table", ValueKind::None),
        ],
    },
    CommandSpec {
        name: "active",
        help: "Active learning: pick most uncertain rows to label",
        positional: &[],
        flags: &[
            flag("model", "Trained MLP or ensemble GGUF", ValueKind::File),
            flag("data", "CSV pool of unlabeled rows", ValueKind::File),
            flag("top-k", "Rows to select", ValueKind::Free),
            flag(
                "strategy",
                "Uncertainty strategy",
                ValueKind::Choices(&["entropy", "margin", "least-confidence", "disagreement"]),
            ),
            flag("out", "Write selected rows CSV", ValueKind::File),
            flag("json", "Print JSON instead of a table", ValueKind::None),
        ],
    },
    CommandSpec {
        name: "tables",
        help: "List tables/columns in a SQLite file",
        positional: &[],
        flags: &[flag("data", "SQLite database file", ValueKind::File)],
    },
    CommandSpec {
        name: "extract-pdf",
        help: "Extract text from a PDF file",
        positional: &[],
        flags: &[
            flag("input", "PDF file", ValueKind::File),
            flag("out", "Write text to this file", ValueKind::File),
        ],
    },
    CommandSpec {
        name: "train-text",
        help: "Train a tiny GPT/llama text model",
        positional: &[],
        flags: &[
            flag(
                "data",
                "Training file (.txt, .jsonl or .pdf)",
                ValueKind::File,
            ),
            flag("out", "Model file to write", ValueKind::File),
            flag("epochs", "Training epochs", ValueKind::Free),
            flag("layers", "Transformer blocks", ValueKind::Free),
            flag("heads", "Attention heads", ValueKind::Free),
            flag("d-model", "Model width", ValueKind::Free),
            flag("context", "Context length in tokens", ValueKind::Free),
            flag("vocab", "Byte-BPE vocabulary size", ValueKind::Free),
            flag("lr", "Learning rate", ValueKind::Free),
            flag("seed", "Random seed", ValueKind::Free),
            flag(
                "mask-prompt",
                "Q&A: train loss on answer tokens only",
                ValueKind::Choices(&["true", "false"]),
            ),
            flag("schedule", "Learning-rate schedule", SCHEDULES),
            flag("warmup", "LR warmup optimizer steps", ValueKind::Free),
            flag(
                "min-lr-ratio",
                "LR floor as fraction of --lr",
                ValueKind::Free,
            ),
            flag("step-size", "Step-decay interval in steps", ValueKind::Free),
            flag("gamma", "Step-decay factor", ValueKind::Free),
            flag(
                "clip",
                "Gradient clipping max norm, 0 = off",
                ValueKind::Free,
            ),
            flag(
                "arch",
                "Text architecture",
                ValueKind::Choices(&["mmte", "llama"]),
            ),
            flag(
                "ffn-dim",
                "SwiGLU hidden width (llama arch)",
                ValueKind::Free,
            ),
            flag("kv-heads", "Key/value heads (llama arch)", ValueKind::Free),
            flag("rope-theta", "RoPE theta (llama arch)", ValueKind::Free),
            flag("rms-eps", "RMSNorm epsilon (llama arch)", ValueKind::Free),
            flag(
                "augment",
                "Word dropout/swap augmented copies",
                ValueKind::None,
            ),
            flag("aug-copies", "Extra copies per document", ValueKind::Free),
            flag("aug-dropout", "Word dropout rate 0..=1", ValueKind::Free),
            flag("aug-swap", "Word swap rate 0..=1", ValueKind::Free),
            CONFIG_FLAG,
        ],
    },
    CommandSpec {
        name: "generate",
        help: "Generate text from a text model",
        positional: &[],
        flags: &[
            flag("model", "Text model from train-text", ValueKind::File),
            flag("prompt", "Starting text", ValueKind::Free),
            flag("tokens", "Max new tokens", ValueKind::Free),
            flag(
                "temperature",
                "0 = greedy, higher = more random",
                ValueKind::Free,
            ),
            flag(
                "top-k",
                "Sample from top-k tokens, 0 = off",
                ValueKind::Free,
            ),
            flag(
                "top-p",
                "Nucleus sampling mass in (0, 1], 1 = off",
                ValueKind::Free,
            ),
            flag(
                "repetition-penalty",
                "Penalize repeating seen tokens, 1 = off",
                ValueKind::Free,
            ),
            flag("seed", "Random seed", ValueKind::Free),
        ],
    },
    CommandSpec {
        name: "chat",
        help: "Chat with a Q&A text model",
        positional: &[],
        flags: &[
            flag("model", "Text model from train-text", ValueKind::File),
            flag("tokens", "Max answer tokens", ValueKind::Free),
            flag(
                "temperature",
                "0 = greedy, higher = more random",
                ValueKind::Free,
            ),
            flag(
                "top-k",
                "Sample from top-k tokens, 0 = off",
                ValueKind::Free,
            ),
            flag(
                "top-p",
                "Nucleus sampling mass in (0, 1], 1 = off",
                ValueKind::Free,
            ),
            flag(
                "repetition-penalty",
                "Penalize repeating seen tokens, 1 = off",
                ValueKind::Free,
            ),
            flag("seed", "Random seed", ValueKind::Free),
        ],
    },
    CommandSpec {
        name: "train-image",
        help: "Train a CNN on image folders",
        positional: &[],
        flags: &[
            flag(
                "data",
                "Dataset folder, one sub-folder per class",
                ValueKind::File,
            ),
            flag("out", "Model file to write", ValueKind::File),
            flag("epochs", "Training epochs", ValueKind::Free),
            flag("size", "Square input size", ValueKind::Free),
            flag("channels", "Conv channels, e.g. 8,16", ValueKind::Free),
            flag(
                "classes",
                "Custom class names, comma-separated",
                ValueKind::Free,
            ),
            flag("val-split", "Held-out fraction per class", ValueKind::Free),
            flag("lr", "Learning rate", ValueKind::Free),
            flag("batch", "Batch size", ValueKind::Free),
            flag("seed", "Random seed", ValueKind::Free),
            flag(
                "augment",
                "Augment the training split only",
                ValueKind::None,
            ),
            flag(
                "aug-copies",
                "Augmented copies per training image (implies --augment)",
                ValueKind::Free,
            ),
            CONFIG_FLAG,
        ],
    },
    CommandSpec {
        name: "predict-image",
        help: "Predict an image's class",
        positional: &[],
        flags: &[
            flag("model", "CNN model from train-image", ValueKind::File),
            flag("input", "Image file (.png/.jpg/.pgm/.ppm)", ValueKind::File),
        ],
    },
    CommandSpec {
        name: "demo-image",
        help: "Synthetic shapes CNN demo",
        positional: &[],
        flags: &[
            flag("epochs", "Training epochs", ValueKind::Free),
            flag("seed", "Random seed", ValueKind::Free),
            flag("out", "Also save the trained model", ValueKind::File),
            CONFIG_FLAG,
        ],
    },
    CommandSpec {
        name: "train-audio",
        help: "Train a log-mel audio classifier on WAV folders",
        positional: &[],
        flags: &[
            flag(
                "data",
                "Dataset folder, one sub-folder per class",
                ValueKind::File,
            ),
            flag("out", "GGUF model file to write", ValueKind::File),
            flag("epochs", "Training epochs", ValueKind::Free),
            flag("hidden", "Hidden layers, e.g. 64,32", ValueKind::Free),
            flag("val-split", "Held-out fraction per class", ValueKind::Free),
            flag("lr", "Learning rate", ValueKind::Free),
            flag("seed", "Random seed", ValueKind::Free),
            flag(
                "augment",
                "Augment train clips (noise/gain/stretch/pitch/shift)",
                ValueKind::None,
            ),
            flag(
                "aug-copies",
                "Augmented copies per train clip",
                ValueKind::Free,
            ),
        ],
    },
    CommandSpec {
        name: "predict-audio",
        help: "Predict a WAV file's class",
        positional: &[],
        flags: &[
            flag("model", "Audio GGUF from train-audio", ValueKind::File),
            flag("input", "WAV file", ValueKind::File),
        ],
    },
    CommandSpec {
        name: "demo-audio",
        help: "Synthetic tones audio demo",
        positional: &[],
        flags: &[
            flag("epochs", "Training epochs", ValueKind::Free),
            flag("seed", "Random seed", ValueKind::Free),
            flag("out", "Also save the trained model (GGUF)", ValueKind::File),
        ],
    },
    CommandSpec {
        name: "train-forecast",
        help: "Train a time-series forecast model",
        positional: &[],
        flags: &[
            flag("data", "CSV file with a numeric series", ValueKind::File),
            flag("column", "Numeric column name", ValueKind::Free),
            flag(
                "columns",
                "Multivariate input columns, comma-separated",
                ValueKind::Free,
            ),
            flag(
                "target",
                "Multivariate target column (one of --columns)",
                ValueKind::Free,
            ),
            flag("out", "GGUF model file to write", ValueKind::File),
            flag("window", "Past values per input", ValueKind::Free),
            flag("horizon", "Future values to predict", ValueKind::Free),
            flag("epochs", "Training epochs", ValueKind::Free),
            flag("model", "Model kind", ValueKind::Choices(&["mlp", "gru"])),
            flag("hidden", "Hidden layers, e.g. 64,32", ValueKind::Free),
            flag("lr", "Learning rate", ValueKind::Free),
            flag("seed", "Random seed", ValueKind::Free),
        ],
    },
    CommandSpec {
        name: "predict-forecast",
        help: "Forecast the next values",
        positional: &[],
        flags: &[
            flag(
                "model",
                "Forecast GGUF from train-forecast",
                ValueKind::File,
            ),
            flag("input", "Recent values, comma-separated", ValueKind::Free),
            flag(
                "data",
                "CSV file to take recent values from",
                ValueKind::File,
            ),
            flag("column", "Numeric column name for --data", ValueKind::Free),
            flag(
                "columns",
                "Column names for --data (multivariate)",
                ValueKind::Free,
            ),
        ],
    },
    CommandSpec {
        name: "predict",
        help: "Predict with a trained model",
        positional: &[],
        flags: &[
            flag("model", "Model file from train", ValueKind::File),
            flag(
                "uncertainty",
                "Also print entropy/margin per row",
                ValueKind::None,
            ),
            flag(
                "input",
                "One row of feature values, comma-separated",
                ValueKind::Free,
            ),
            flag(
                "data",
                "CSV file with the model's feature columns",
                ValueKind::File,
            ),
            flag(
                "format",
                "Output format",
                ValueKind::Choices(&["text", "json", "csv"]),
            ),
            flag(
                "predict-out",
                "Also save predictions to this file",
                ValueKind::File,
            ),
        ],
    },
    CommandSpec {
        name: "inspect",
        help: "Show a trained model's metadata",
        positional: &[],
        flags: &[
            flag("model", "Model file to inspect", ValueKind::File),
            flag(
                "llama-compat",
                "Text models: print llama.cpp conversion blockers",
                ValueKind::Choices(&["true", "false"]),
            ),
        ],
    },
    CommandSpec {
        name: "export",
        help: "Convert model file bin/json/gguf/onnx",
        positional: &[],
        flags: &[
            flag("model", "Model file to convert", ValueKind::File),
            flag(
                "out",
                "Output file (.json/.bin/.gguf/.onnx)",
                ValueKind::File,
            ),
            flag(
                "quantize",
                "GGUF quantization",
                ValueKind::Choices(&["f32", "q8_0", "q4_0"]),
            ),
            flag(
                "softmax",
                "ONNX: append Softmax (classification probabilities)",
                ValueKind::Choices(&["true", "false"]),
            ),
            flag(
                "format",
                "Force output format",
                ValueKind::Choices(&["onnx", "gguf-llama"]),
            ),
        ],
    },
    CommandSpec {
        name: "bot",
        help: "Interactive prediction bot",
        positional: &[],
        flags: &[flag("model", "Model file from train", ValueKind::File)],
    },
    CommandSpec {
        name: "serve",
        help: "Web chat server for a model",
        positional: &[],
        flags: &[
            flag("model", "Model file to serve", ValueKind::File),
            flag("host", "Bind address", ValueKind::Free),
            flag("port", "Bind port", ValueKind::Free),
        ],
    },
    CommandSpec {
        name: "telegram",
        help: "Telegram bot for a model",
        positional: &[],
        flags: &[
            flag("model", "Model file for the bot", ValueKind::File),
            flag(
                "token",
                "Bot token (or TELEGRAM_BOT_TOKEN)",
                ValueKind::Free,
            ),
            flag("api-base", "Telegram API base URL", ValueKind::Free),
        ],
    },
    CommandSpec {
        name: "demo",
        help: "XOR end-to-end demo",
        positional: &[],
        flags: &[],
    },
    CommandSpec {
        name: "doctor",
        help: "Check engine health + self-checks",
        positional: &[],
        flags: &[],
    },
    CommandSpec {
        name: "bench",
        help: "Measure engine speed on this machine",
        positional: &[],
        flags: &[
            flag("quick", "Fewer repeats, finishes quickly", ValueKind::None),
            flag("full", "More repeats for stabler numbers", ValueKind::None),
        ],
    },
    CommandSpec {
        name: "completions",
        help: "Print shell completion script (bash/zsh/fish)",
        positional: &["bash", "zsh", "fish"],
        flags: &[],
    },
];

/// Shells `mm-ai-train completions <shell>` can generate for.
pub const SHELLS: &[&str] = &["bash", "zsh", "fish"];

/// Generate the completion script for `shell`, or `None` if unknown.
pub fn generate(shell: &str) -> Option<String> {
    match shell {
        "bash" => Some(bash()),
        "zsh" => Some(zsh()),
        "fish" => Some(fish()),
        _ => None,
    }
}

fn command_names() -> String {
    COMMANDS
        .iter()
        .map(|c| c.name)
        .collect::<Vec<_>>()
        .join(" ")
}

fn flag_names(command: &CommandSpec) -> String {
    let mut names: Vec<String> = command
        .flags
        .iter()
        .map(|f| format!("--{}", f.name))
        .collect();
    names.push("--help".to_string());
    names.push("-h".to_string());
    names.join(" ")
}

/// Escape a string for use inside single quotes in bash/zsh/fish.
fn sq(text: &str) -> String {
    text.replace('\'', "'\\''")
}

fn bash() -> String {
    let mut out = String::from(
        "# bash completion for mm-ai-train (generated by `mm-ai-train completions bash`)\n\
         # Install: mm-ai-train completions bash > ~/.local/share/bash-completion/completions/mm-ai-train\n\
         _mm_ai_train() {\n\
         \x20   local cur prev cmd\n\
         \x20   cur=\"${COMP_WORDS[COMP_CWORD]}\"\n\
         \x20   prev=\"${COMP_WORDS[COMP_CWORD-1]}\"\n\
         \x20   cmd=\"${COMP_WORDS[1]}\"\n\
         \x20   if [[ $COMP_CWORD -eq 1 ]]; then\n",
    );
    out.push_str(&format!(
        "        COMPREPLY=( $(compgen -W \"{} --help -h\" -- \"$cur\") )\n        return\n    fi\n",
        command_names()
    ));
    // Value completion for choice flags, keyed on command + previous
    // word (the same flag name can mean different choices in
    // different commands, e.g. --format in predict vs export).
    out.push_str("    case \"$cmd:$prev\" in\n");
    for command in COMMANDS {
        for f in command.flags {
            if let ValueKind::Choices(choices) = f.value {
                out.push_str(&format!(
                    "        {}:--{})\n            COMPREPLY=( $(compgen -W \"{}\" -- \"$cur\") )\n            return\n            ;;\n",
                    command.name,
                    f.name,
                    choices.join(" ")
                ));
            }
        }
    }
    out.push_str("    esac\n");
    // Per-command flag completion; anything else falls back to files
    // (flag values that are paths, and free-form values).
    out.push_str("    case \"$cmd\" in\n");
    for command in COMMANDS {
        if !command.positional.is_empty() {
            out.push_str(&format!(
                "        {})\n            COMPREPLY=( $(compgen -W \"{} --help -h\" -- \"$cur\") )\n            ;;\n",
                command.name,
                command.positional.join(" ")
            ));
        } else {
            out.push_str(&format!(
                "        {})\n            if [[ \"$cur\" == -* ]]; then\n                COMPREPLY=( $(compgen -W \"{}\" -- \"$cur\") )\n            else\n                COMPREPLY=( $(compgen -f -- \"$cur\") )\n            fi\n            ;;\n",
                command.name,
                flag_names(command)
            ));
        }
    }
    out.push_str(
        "        *)\n            COMPREPLY=( $(compgen -f -- \"$cur\") )\n            ;;\n    esac\n}\ncomplete -F _mm_ai_train mm-ai-train\n",
    );
    out
}

fn zsh() -> String {
    let mut out = String::from(
        "#compdef mm-ai-train\n\
         # zsh completion for mm-ai-train (generated by `mm-ai-train completions zsh`)\n\
         # Install: mm-ai-train completions zsh > \"${fpath[1]}/_mm-ai-train\"\n\
         _mm-ai-train() {\n\
         \x20   local -a commands\n\
         \x20   commands=(\n",
    );
    for command in COMMANDS {
        out.push_str(&format!(
            "        '{}:{}'\n",
            command.name,
            sq(command.help)
        ));
    }
    out.push_str(
        "    )\n    _arguments -C \\\n        '(-h --help)'{-h,--help}'[Show help]' \\\n        '1:command:->command' \\\n        '*::arg:->args'\n    case $state in\n        command)\n            _describe 'command' commands\n            ;;\n        args)\n            case $words[1] in\n",
    );
    for command in COMMANDS {
        out.push_str(&format!("                {})\n", command.name));
        if !command.positional.is_empty() {
            out.push_str(&format!(
                "                    _arguments '1:shell:({})' '(-h --help)'{{-h,--help}}'[Show help]'\n",
                command.positional.join(" ")
            ));
        } else {
            out.push_str("                    _arguments \\\n");
            for f in command.flags {
                let action = match f.value {
                    ValueKind::None => String::new(),
                    ValueKind::Free => format!(":{}:", f.name),
                    ValueKind::File => format!(":{}:_files", f.name),
                    ValueKind::Choices(choices) => {
                        format!(":{}:({})", f.name, choices.join(" "))
                    }
                };
                let takes_value = if f.value == ValueKind::None { "" } else { "=" };
                out.push_str(&format!(
                    "                        '--{}{}[{}]{}' \\\n",
                    f.name,
                    takes_value,
                    sq(f.help),
                    action
                ));
            }
            out.push_str("                        '(-h --help)'{-h,--help}'[Show help]'\n");
        }
        out.push_str("                    ;;\n");
    }
    out.push_str("            esac\n            ;;\n    esac\n}\n_mm-ai-train \"$@\"\n");
    out
}

fn fish() -> String {
    let mut out = String::from(
        "# fish completion for mm-ai-train (generated by `mm-ai-train completions fish`)\n\
         # Install: mm-ai-train completions fish > ~/.config/fish/completions/mm-ai-train.fish\n\
",
    );
    for command in COMMANDS {
        out.push_str(&format!(
            "complete -c mm-ai-train -f -n '__fish_use_subcommand' -a {} -d '{}'\n",
            command.name,
            sq(command.help)
        ));
    }
    out.push_str(
        "complete -c mm-ai-train -f -n '__fish_use_subcommand' -s h -l help -d 'Show help'\n",
    );
    for command in COMMANDS {
        for choice in command.positional {
            out.push_str(&format!(
                "complete -c mm-ai-train -f -n '__fish_seen_subcommand_from {}' -a {} -d 'Shell'\n",
                command.name, choice
            ));
        }
        for f in command.flags {
            let mut line = format!(
                "complete -c mm-ai-train -n '__fish_seen_subcommand_from {}' -l {}",
                command.name, f.name
            );
            match f.value {
                ValueKind::None => line.push_str(" -f"),
                ValueKind::Free => line.push_str(" -r -f"),
                ValueKind::File => line.push_str(" -r -F"),
                ValueKind::Choices(choices) => {
                    line.push_str(&format!(" -r -f -a '{}'", choices.join(" ")))
                }
            }
            line.push_str(&format!(" -d '{}'\n", sq(f.help)));
            out.push_str(&line);
        }
        out.push_str(&format!(
            "complete -c mm-ai-train -f -n '__fish_seen_subcommand_from {}' -s h -l help -d 'Show help'\n",
            command.name
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_command_and_flag_appears_in_every_shell() {
        for shell in SHELLS {
            let script = generate(shell).unwrap();
            for command in COMMANDS {
                assert!(
                    script.contains(command.name),
                    "{shell} completion is missing command {}",
                    command.name
                );
                for f in command.flags {
                    assert!(
                        script.contains(&format!("--{}", f.name))
                            || script.contains(&format!("-l {}", f.name)),
                        "{shell} completion is missing flag --{} of {}",
                        f.name,
                        command.name
                    );
                    if let ValueKind::Choices(choices) = f.value {
                        for choice in choices {
                            assert!(
                                script.contains(choice),
                                "{shell} completion is missing choice {choice} for --{}",
                                f.name
                            );
                        }
                    }
                }
                for choice in command.positional {
                    assert!(
                        script.contains(choice),
                        "{shell} completion is missing positional {choice}"
                    );
                }
            }
        }
    }

    #[test]
    fn table_has_no_duplicate_commands_or_flags() {
        let mut names: Vec<&str> = COMMANDS.iter().map(|c| c.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), COMMANDS.len(), "duplicate command in table");
        for command in COMMANDS {
            let mut flags: Vec<&str> = command.flags.iter().map(|f| f.name).collect();
            flags.sort_unstable();
            flags.dedup();
            assert_eq!(
                flags.len(),
                command.flags.len(),
                "duplicate flag in {}",
                command.name
            );
        }
    }

    #[test]
    fn bash_choice_completion_is_keyed_by_command() {
        // --format means text/json/csv for predict but
        // onnx/gguf-llama for export; both must appear, keyed by
        // their command.
        let bash = generate("bash").unwrap();
        assert!(bash.contains("predict:--format)"), "{bash}");
        assert!(bash.contains("export:--format)"), "{bash}");
        assert!(bash.contains("\"text json csv\""), "{bash}");
        assert!(bash.contains("\"onnx gguf-llama\""), "{bash}");
    }

    #[test]
    fn unknown_shell_is_none() {
        assert!(generate("powershell").is_none());
        assert!(generate("").is_none());
    }

    #[test]
    fn scripts_have_expected_headers() {
        assert!(generate("bash")
            .unwrap()
            .contains("complete -F _mm_ai_train mm-ai-train"));
        assert!(generate("zsh").unwrap().starts_with("#compdef mm-ai-train"));
        assert!(generate("fish")
            .unwrap()
            .contains("complete -c mm-ai-train"));
    }
}
