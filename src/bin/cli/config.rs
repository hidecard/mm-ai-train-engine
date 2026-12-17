//! Config-file support for the training commands
//! (`train`, `train-text`, `train-image`, `demo-image`).
//!
//! A config file supplies default option values so a training run is
//! reproducible without a long command line:
//!
//! ```text
//! # mm-ai-train.conf — key = value, one per line
//! epochs = 50
//! lr = 0.005
//! hidden = 16,8
//!
//! [train-text]        # section: only applies to that command
//! epochs = 10
//! d-model = 128
//! ```
//!
//! Rules:
//! - Keys are flag names without `--` (`epochs`, `min-lr-ratio`, ...).
//! - `#` starts a comment (whole line, or after whitespace following
//!   an unquoted value). Blank lines are ignored.
//! - Values may be wrapped in single or double quotes, which are
//!   stripped (useful for paths with spaces or `#`).
//! - Keys before any `[section]` apply to every config-aware command;
//!   a `[command]` section applies only to that command and overrides
//!   the global value for the same key.
//! - Unknown sections and duplicate keys in one section are errors
//!   (with the line number). An unknown key inside the running
//!   command's own `[section]` is also an error — a typo'd default
//!   that does nothing is worse than a loud failure. A global key
//!   that simply does not apply to the running command (e.g.
//!   `hidden` while running `demo-image` from a shared config) is
//!   ignored with a warning naming it, never silently.
//! - Command-line flags always override config values.
//!
//! The file is only read when named explicitly with `--config <path>`
//! or the `MM_AI_TRAIN_CONFIG` environment variable; there is no
//! implicit default path, so a stray file can never change a run.

use std::collections::HashMap;

/// One parsed `key = value` entry, with its 1-based line number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub key: String,
    pub value: String,
    pub line: usize,
}

/// A parsed config file: global entries plus per-command sections,
/// in file order.
#[derive(Debug, Default)]
pub struct Config {
    pub global: Vec<Entry>,
    pub sections: Vec<(String, Vec<Entry>)>,
}

/// Parse config text. `source` names the file in error messages.
/// `known_commands` lists the valid `[section]` names.
pub fn parse_config(text: &str, source: &str, known_commands: &[&str]) -> Result<Config, String> {
    let mut config = Config::default();
    // Index into config.sections for the current section; None = global.
    let mut current: Option<usize> = None;
    for (index, raw_line) in text.lines().enumerate() {
        let line_no = index + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix('[') {
            let Some(name) = rest.strip_suffix(']') else {
                return Err(format!(
                    "{source}:{line_no}: malformed section header {line:?} (expected [command])"
                ));
            };
            let name = name.trim();
            if !known_commands.contains(&name) {
                return Err(format!(
                    "{source}:{line_no}: unknown section [{name}] \
                     (valid sections: {})",
                    known_commands.join(", ")
                ));
            }
            current = Some(match config.sections.iter().position(|(n, _)| n == name) {
                Some(i) => i,
                None => {
                    config.sections.push((name.to_string(), Vec::new()));
                    config.sections.len() - 1
                }
            });
            continue;
        }
        let Some((key, raw_value)) = line.split_once('=') else {
            return Err(format!(
                "{source}:{line_no}: expected `key = value`, got {line:?}"
            ));
        };
        let key = key.trim().trim_start_matches("--").to_string();
        if key.is_empty()
            || !key
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(format!(
                "{source}:{line_no}: invalid key {key:?} \
                 (keys are flag names without --, e.g. epochs, min-lr-ratio)"
            ));
        }
        let value = parse_value(raw_value.trim());
        let entries = match current {
            Some(i) => &mut config.sections[i].1,
            None => &mut config.global,
        };
        if let Some(previous) = entries.iter().find(|e| e.key == key) {
            return Err(format!(
                "{source}:{line_no}: duplicate key {key:?} \
                 (first set on line {}; remove one)",
                previous.line
            ));
        }
        entries.push(Entry {
            key,
            value,
            line: line_no,
        });
    }
    Ok(config)
}

/// Strip optional surrounding quotes and a trailing ` # comment`
/// from an unquoted value.
fn parse_value(raw: &str) -> String {
    if raw.len() >= 2
        && ((raw.starts_with('"') && raw.ends_with('"'))
            || (raw.starts_with('\'') && raw.ends_with('\'')))
    {
        return raw[1..raw.len() - 1].to_string();
    }
    // Inline comment: '#' preceded by whitespace.
    let mut end = raw.len();
    let bytes = raw.as_bytes();
    for i in 1..bytes.len() {
        if bytes[i] == b'#' && bytes[i - 1].is_ascii_whitespace() {
            end = i;
            break;
        }
    }
    raw[..end].trim_end().to_string()
}

impl Config {
    /// Effective values for `command`: global entries overlaid with
    /// the `[command]` section. Returns the values plus the global
    /// keys that do not apply to this command (the caller warns about
    /// them). A key in the command's own section must be in
    /// `allowed` and not in `excluded` (one-off flags like
    /// `--resume` that make no sense as saved defaults); anything
    /// else there is an error naming the file, line and key. Keys in
    /// other commands' sections are not validated here — they are
    /// checked when that command runs.
    pub fn values_for(
        &self,
        command: &str,
        allowed: &[&str],
        excluded: &[&str],
        source: &str,
    ) -> Result<(HashMap<String, String>, Vec<String>), String> {
        let mut values = HashMap::new();
        let mut ignored_global: Vec<String> = Vec::new();
        for entry in &self.global {
            if allowed.contains(&entry.key.as_str()) && !excluded.contains(&entry.key.as_str()) {
                values.insert(entry.key.clone(), entry.value.clone());
            } else {
                ignored_global.push(entry.key.clone());
            }
        }
        let section = self
            .sections
            .iter()
            .find(|(name, _)| name == command)
            .map(|(_, entries)| entries.as_slice())
            .unwrap_or(&[]);
        for entry in section {
            if excluded.contains(&entry.key.as_str()) {
                return Err(format!(
                    "{source}:{}: key {:?} cannot be set in a config file \
                     (pass --{} on the command line instead)",
                    entry.line, entry.key, entry.key
                ));
            }
            if !allowed.contains(&entry.key.as_str()) {
                return Err(format!(
                    "{source}:{}: unknown key {:?} for `mm-ai-train {command}` \
                     (keys are that command's flag names without --; \
                     see `mm-ai-train {command} --help`)",
                    entry.line, entry.key
                ));
            }
            values.insert(entry.key.clone(), entry.value.clone());
        }
        Ok((values, ignored_global))
    }
}

/// Pull `--config <path>` / `--config=<path>` out of an argument list,
/// returning the path (if any) and the remaining arguments for the
/// normal option parser. `--config` may appear at most once.
pub fn extract_config_arg(args: &[String]) -> Result<(Option<String>, Vec<String>), String> {
    let mut path: Option<String> = None;
    let mut rest: Vec<String> = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        let value = if arg == "--config" {
            let value = args
                .get(i + 1)
                .ok_or_else(|| "option --config needs a value".to_string())?;
            i += 1;
            Some(value.clone())
        } else if let Some(value) = arg.strip_prefix("--config=") {
            if value.is_empty() {
                return Err("option --config needs a value".to_string());
            }
            Some(value.to_string())
        } else {
            None
        };
        match value {
            Some(value) => {
                if path.is_some() {
                    return Err("option --config given more than once".to_string());
                }
                path = Some(value);
            }
            None => rest.push(arg.clone()),
        }
        i += 1;
    }
    Ok((path, rest))
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMMANDS: &[&str] = &["train", "train-text", "train-image", "demo-image"];
    const TRAIN_ALLOWED: &[&str] = &["data", "label", "epochs", "lr", "hidden", "out", "resume"];

    fn parse(text: &str) -> Result<Config, String> {
        parse_config(text, "test.conf", COMMANDS)
    }

    #[test]
    fn global_and_section_values_merge_with_section_winning() {
        let config = parse("# defaults\nepochs = 50\nlr=0.005\n\n[train]\nepochs = 10\n").unwrap();
        let (values, ignored) = config
            .values_for("train", TRAIN_ALLOWED, &["resume"], "test.conf")
            .unwrap();
        assert!(ignored.is_empty());
        assert_eq!(values["epochs"], "10");
        assert_eq!(values["lr"], "0.005");
        // A command without its own section still gets the globals.
        let (values, _) = config
            .values_for("train-image", &["epochs", "lr"], &[], "test.conf")
            .unwrap();
        assert_eq!(values["epochs"], "50");
    }

    #[test]
    fn quotes_comments_and_dashes() {
        let config =
            parse("--epochs = 5  # trailing comment\nout = \"my model #1.bin\"\nlabel = 'a b'\n")
                .unwrap();
        let (values, _) = config
            .values_for("train", TRAIN_ALLOWED, &[], "test.conf")
            .unwrap();
        assert_eq!(values["epochs"], "5");
        assert_eq!(values["out"], "my model #1.bin");
        assert_eq!(values["label"], "a b");
    }

    #[test]
    fn unknown_key_in_own_section_is_an_error_with_line_number() {
        let config = parse("[train]\nepochs = 5\nepohcs = 6\n").unwrap();
        let err = config
            .values_for("train", TRAIN_ALLOWED, &[], "test.conf")
            .unwrap_err();
        assert!(err.contains("test.conf:3"), "{err}");
        assert!(err.contains("epohcs"), "{err}");
    }

    #[test]
    fn inapplicable_global_key_is_reported_not_fatal() {
        // Shared config: `hidden` is train-only, so demo-image ignores
        // it but the caller is told, to warn instead of staying silent.
        let config = parse("epochs = 5\nhidden = 16,8\n").unwrap();
        let (values, ignored) = config
            .values_for("demo-image", &["epochs", "seed", "out"], &[], "test.conf")
            .unwrap();
        assert_eq!(values["epochs"], "5");
        assert_eq!(ignored, vec!["hidden".to_string()]);
    }

    #[test]
    fn excluded_key_is_an_error() {
        let config = parse("[train]\nresume = old.bin\n").unwrap();
        let err = config
            .values_for("train", TRAIN_ALLOWED, &["resume"], "test.conf")
            .unwrap_err();
        assert!(err.contains("resume"), "{err}");
        assert!(err.contains("command line"), "{err}");
    }

    #[test]
    fn key_valid_for_other_command_is_unknown_here() {
        // `layers` belongs to train-text; globally it is ignored for
        // train (with a warning via the returned list), and inside
        // [train] it is a hard error.
        let config = parse("layers = 4\n").unwrap();
        let (values, ignored) = config
            .values_for("train", TRAIN_ALLOWED, &[], "test.conf")
            .unwrap();
        assert!(values.is_empty());
        assert_eq!(ignored, vec!["layers".to_string()]);
        let config = parse("[train]\nlayers = 4\n").unwrap();
        assert!(config
            .values_for("train", TRAIN_ALLOWED, &[], "test.conf")
            .is_err());
        // Inside its own section it does not affect train at all.
        let config = parse("[train-text]\nlayers = 4\n").unwrap();
        let (values, ignored) = config
            .values_for("train", TRAIN_ALLOWED, &[], "test.conf")
            .unwrap();
        assert!(values.is_empty() && ignored.is_empty());
    }

    #[test]
    fn malformed_lines_are_errors() {
        assert!(parse("epochs 5\n").unwrap_err().contains("key = value"));
        assert!(parse("[nope]\nepochs = 5\n")
            .unwrap_err()
            .contains("unknown section"));
        assert!(parse("[train\nepochs = 5\n")
            .unwrap_err()
            .contains("malformed section"));
        assert!(parse("epochs = 5\nepochs = 6\n")
            .unwrap_err()
            .contains("duplicate key"));
        assert!(parse("= 5\n").unwrap_err().contains("invalid key"));
    }

    #[test]
    fn extract_config_arg_forms() {
        let args: Vec<String> = ["--data", "x.csv", "--config", "a.conf", "--epochs", "3"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let (path, rest) = extract_config_arg(&args).unwrap();
        assert_eq!(path.as_deref(), Some("a.conf"));
        assert_eq!(rest, vec!["--data", "x.csv", "--epochs", "3"]);

        let args: Vec<String> = vec!["--config=b.conf".to_string()];
        let (path, rest) = extract_config_arg(&args).unwrap();
        assert_eq!(path.as_deref(), Some("b.conf"));
        assert!(rest.is_empty());

        let (path, _) = extract_config_arg(&[]).unwrap();
        assert!(path.is_none());

        let dup: Vec<String> = vec!["--config=a".into(), "--config".into(), "b".into()];
        assert!(extract_config_arg(&dup).is_err());
        let missing: Vec<String> = vec!["--config".into()];
        assert!(extract_config_arg(&missing).is_err());
        let empty: Vec<String> = vec!["--config=".into()];
        assert!(extract_config_arg(&empty).is_err());
    }
}
