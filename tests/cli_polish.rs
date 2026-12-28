//! CLI polish tests: shell completions, config file, and help text
//! completeness, using the real `mm-ai-train` binary.

use std::path::PathBuf;
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_mm-ai-train")
}

/// Every subcommand, in `--help` order. Adding a subcommand means
/// adding it here, to the completions table and to the help text;
/// these tests fail until all three agree.
const COMMANDS: &[&str] = &[
    "train",
    "tune",
    "cv",
    "explain",
    "evaluate",
    "prune",
    "distill",
    "active",
    "tables",
    "extract-pdf",
    "train-text",
    "generate",
    "chat",
    "train-image",
    "predict-image",
    "demo-image",
    "train-audio",
    "predict-audio",
    "demo-audio",
    "train-forecast",
    "predict-forecast",
    "predict",
    "inspect",
    "export",
    "bot",
    "serve",
    "telegram",
    "demo",
    "doctor",
    "bench",
    "completions",
];

fn run(args: &[&str]) -> (bool, String) {
    run_env(args, None)
}

fn run_env(args: &[&str], config_env: Option<&str>) -> (bool, String) {
    let mut command = Command::new(bin());
    command.args(args).env_remove("MM_AI_TRAIN_CONFIG");
    if let Some(path) = config_env {
        command.env("MM_AI_TRAIN_CONFIG", path);
    }
    let output = command.output().unwrap();
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    (output.status.success(), text)
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mm-ai-train-cli-polish-{}-{tag}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn sample_csv(dir: &PathBuf) -> PathBuf {
    let path = dir.join("data.csv");
    std::fs::write(
        &path,
        "x1,x2,label\n-2,-2,cat\n2,2,dog\n-2.1,-1.9,cat\n2.1,1.9,dog\n",
    )
    .unwrap();
    path
}

#[test]
fn completions_cover_every_command_in_every_shell() {
    for shell in ["bash", "zsh", "fish"] {
        let (ok, out) = run(&["completions", shell]);
        assert!(ok, "completions {shell} failed: {out}");
        for command in COMMANDS {
            assert!(
                out.contains(command),
                "{shell} completion is missing command {command}:\n{out}"
            );
        }
    }
    // Spot-check flags and value choices survive generation.
    let (_, bash) = run(&["completions", "bash"]);
    for needle in ["--config", "--resume", "warmup-cosine", "complete -F"] {
        assert!(bash.contains(needle), "bash completion missing {needle}");
    }
    let (_, zsh) = run(&["completions", "zsh"]);
    assert!(zsh.starts_with("#compdef mm-ai-train"), "{zsh}");
    let (_, fish) = run(&["completions", "fish"]);
    assert!(fish.contains("-l config"), "{fish}");
}

#[test]
fn completions_rejects_unknown_or_missing_shell() {
    let (ok, out) = run(&["completions", "powershell"]);
    assert!(!ok);
    assert!(out.contains("unknown shell"), "{out}");
    let (ok, out) = run(&["completions"]);
    assert!(!ok);
    assert!(out.contains("missing shell"), "{out}");
    let (ok, out) = run(&["completions", "--help"]);
    assert!(ok);
    assert!(out.contains("completions bash"), "{out}");
}

#[test]
fn every_command_help_is_complete_en_my_with_example() {
    // Flags per command, read back out of the generated bash script
    // so this test tracks the completions table automatically.
    let (_, bash) = run(&["completions", "bash"]);
    let mut flags_by_command: Vec<(String, Vec<String>)> = Vec::new();
    let mut current: Option<String> = None;
    for line in bash.lines() {
        let trimmed = line.trim();
        if let Some(name) = trimmed.strip_suffix(')') {
            if COMMANDS.contains(&name) {
                current = Some(name.to_string());
            }
        }
        if trimmed.contains("compgen -W \"--") {
            if let Some(command) = &current {
                let start = trimmed.find('"').unwrap() + 1;
                let end = trimmed[start..].find('"').unwrap() + start;
                let flags = trimmed[start..end]
                    .split_whitespace()
                    .filter(|f| *f != "--help" && *f != "-h")
                    .map(|f| f.to_string())
                    .collect();
                flags_by_command.push((command.clone(), flags));
            }
        }
    }

    let (ok, main_help) = run(&["--help"]);
    assert!(ok);
    for command in COMMANDS {
        assert!(
            main_help.contains(command),
            "main --help is missing {command}"
        );
        let (ok, help) = run(&[command, "--help"]);
        assert!(ok, "{command} --help failed: {help}");
        assert!(
            help.contains(&format!("mm-ai-train {command}")),
            "{command} --help has no title line:\n{help}"
        );
        assert!(
            help.contains("EXAMPLE:"),
            "{command} --help has no EXAMPLE section:\n{help}"
        );
        assert!(
            help.chars().any(|c| ('\u{1000}'..='\u{109f}').contains(&c)),
            "{command} --help has no Myanmar text:\n{help}"
        );
        if let Some((_, flags)) = flags_by_command.iter().find(|(c, _)| c == command) {
            for flag in flags {
                assert!(
                    help.contains(flag.as_str()),
                    "{command} --help does not document {flag}:\n{help}"
                );
            }
        }
    }
}

#[test]
fn config_supplies_defaults_and_cli_flags_override() {
    let dir = temp_dir("config-override");
    let csv = sample_csv(&dir);
    let model = dir.join("from-config.bin");
    let conf = dir.join("mm-ai-train.conf");
    std::fs::write(
        &conf,
        format!(
            "# defaults\nepochs = 1\nhidden = 4\nout = {}\n\n[train-text]\nepochs = 99\n",
            model.display()
        ),
    )
    .unwrap();

    // Config epochs=1, CLI --epochs 2 must win; out comes from config.
    let (ok, out) = run(&[
        "train",
        "--config",
        conf.to_str().unwrap(),
        "--data",
        csv.to_str().unwrap(),
        "--label",
        "label",
        "--epochs",
        "2",
    ]);
    assert!(ok, "train with config failed: {out}");
    assert!(out.contains("config:"), "{out}");
    assert!(out.contains("epoch 2/2"), "CLI --epochs did not win: {out}");
    assert!(model.exists(), "config `out` was not used: {out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn config_env_var_and_inapplicable_global_key_warning() {
    let dir = temp_dir("config-env");
    let conf = dir.join("shared.conf");
    // `hidden` is train-only: demo-image must warn and ignore it,
    // while still applying the shared `epochs` default.
    std::fs::write(&conf, "epochs = 1\nhidden = 4\n").unwrap();
    let (ok, out) = run_env(&["demo-image"], Some(conf.to_str().unwrap()));
    assert!(ok, "demo-image with env config failed: {out}");
    assert!(out.contains("warning: config"), "{out}");
    assert!(out.contains("hidden"), "{out}");
    assert!(
        out.contains("epoch 1/1"),
        "config epochs not applied: {out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn config_errors_are_clear() {
    let dir = temp_dir("config-errors");
    let csv = sample_csv(&dir);

    // Unknown key inside the command's own section: hard error.
    let conf = dir.join("bad-section.conf");
    std::fs::write(&conf, "[train]\nepohcs = 3\n").unwrap();
    let (ok, out) = run(&[
        "train",
        "--config",
        conf.to_str().unwrap(),
        "--data",
        csv.to_str().unwrap(),
        "--label",
        "label",
    ]);
    assert!(!ok);
    assert!(out.contains("epohcs"), "{out}");

    // --resume cannot be a saved default.
    let conf = dir.join("resume.conf");
    std::fs::write(&conf, "[train]\nresume = old.bin\n").unwrap();
    let (ok, out) = run(&[
        "train",
        "--config",
        conf.to_str().unwrap(),
        "--data",
        csv.to_str().unwrap(),
        "--label",
        "label",
    ]);
    assert!(!ok);
    assert!(out.contains("resume"), "{out}");

    // Missing config file.
    let (ok, out) = run(&[
        "train",
        "--config",
        dir.join("nope.conf").to_str().unwrap(),
        "--data",
        csv.to_str().unwrap(),
        "--label",
        "label",
    ]);
    assert!(!ok);
    assert!(out.contains("cannot read config file"), "{out}");

    // --config is only for the training commands.
    let (ok, out) = run(&["predict", "--config", "x.conf", "--model", "m.bin"]);
    assert!(!ok);
    assert!(out.contains("unknown option --config"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}
