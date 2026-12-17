//! Doctor/bench diagnostics: self-checks really pass on this build,
//! and the quick bench returns measured, parseable, positive rates.

use mm_ai_train_engine::diag::{bench, bench_report, doctor, doctor_report};

#[test]
fn doctor_self_checks_all_pass() {
    let report = doctor();
    assert_eq!(report.version, env!("CARGO_PKG_VERSION"));
    assert!(!report.os.is_empty() && !report.arch.is_empty());
    assert!(
        report.checks.len() >= 4,
        "expected at least the 4 core self-checks, got {}",
        report.checks.len()
    );
    for check in &report.checks {
        assert!(
            check.passed,
            "self-check {} failed: {}",
            check.name, check.detail
        );
        assert!(
            check.elapsed_ms.is_finite() && check.elapsed_ms >= 0.0,
            "self-check {} has bogus elapsed {} ms",
            check.name,
            check.elapsed_ms
        );
        assert!(!check.detail.is_empty());
    }
    assert!(report.all_passed());
    assert_eq!(report.passed_count(), report.checks.len());

    // The required core checks are present by name.
    let names: Vec<&str> = report.checks.iter().map(|c| c.name).collect();
    for expected in [
        "mlp_train_loss_decreases",
        "gpt_generate_kv_cache",
        "gguf_write_read_round_trip",
        "tokenizer_myanmar_round_trip",
    ] {
        assert!(
            names.contains(&expected),
            "missing check {expected}: {names:?}"
        );
    }
}

#[test]
fn doctor_report_text_has_version_features_and_pass() {
    let text = doctor_report();
    assert!(text.contains(env!("CARGO_PKG_VERSION")), "{text}");
    assert!(text.contains("PASS"), "{text}");
    assert!(!text.contains("FAIL"), "doctor reported a failure:\n{text}");
    // Feature listing covers models, formats, quantization, serving, FFI.
    for expected in [
        "MLP", "GPT", "CNN", "CSV", "JSONL", "SQLite", "PDF", "PNG", "JPEG", "Q8_0", "Q4_0",
        "serve", "telegram", "FFI",
    ] {
        assert!(
            text.contains(expected),
            "doctor text missing {expected}:\n{text}"
        );
    }
    // Every check line carries a measured millisecond figure.
    for line in text.lines().filter(|l| l.contains("[PASS]")) {
        assert!(line.contains(" ms)"), "check line without ms: {line}");
    }
}

/// Extract the numeric rate preceding `unit` on a bench table line,
/// e.g. `... | 415000 samples/sec | ...` -> 415000.0.
fn parse_rate(text: &str, unit: &str) -> Option<f64> {
    for line in text.lines() {
        if let Some(pos) = line.find(unit) {
            let before = line[..pos].trim_end();
            let number = before.rsplit(' ').next()?;
            if let Ok(rate) = number.parse::<f64>() {
                return Some(rate);
            }
        }
    }
    None
}

#[test]
fn bench_quick_positive_parseable_rates() {
    let report = bench(true);
    assert!(report.quick);
    assert!(
        report.failures.is_empty(),
        "quick bench failures: {:?}",
        report.failures
    );
    assert!(report.all_ok());
    assert!(report.total_ms.is_finite() && report.total_ms > 0.0);

    let names: Vec<&str> = report.rows.iter().map(|r| r.name).collect();
    for expected in [
        "mlp_train_epoch",
        "mlp_predict",
        "gpt_generate",
        "cnn_predict",
        "gguf_export_f32",
        "gguf_export_q8_0",
        "gguf_export_q4_0",
    ] {
        assert!(
            names.contains(&expected),
            "missing bench {expected}: {names:?}"
        );
    }

    for row in &report.rows {
        assert!(row.repeats >= 1, "{}: no repeats", row.name);
        // >= 0, not > 0: on a fast machine with a coarse timer a
        // tiny workload can measure as 0 ms; that is not a failure.
        assert!(
            row.median_ms.is_finite() && row.median_ms >= 0.0,
            "{}: bogus median {} ms",
            row.name,
            row.median_ms
        );
        assert!(
            row.best_ms.is_finite() && row.best_ms >= 0.0 && row.best_ms <= row.median_ms,
            "{}: best {} ms vs median {} ms",
            row.name,
            row.best_ms,
            row.median_ms
        );
        assert!(
            row.rate.is_finite() && row.rate > 0.0,
            "{}: bogus rate {} {}",
            row.name,
            row.rate,
            row.rate_unit
        );
        assert!(!row.config.is_empty() && !row.note.is_empty());
    }

    // The rendered table parses back: one positive rate per unit kind.
    let text = report.to_string();
    for unit in ["samples/sec", "tokens/sec", "images/sec", "MB/sec"] {
        let rate = parse_rate(&text, unit)
            .unwrap_or_else(|| panic!("no parseable {unit} rate in:\n{text}"));
        assert!(rate > 0.0 && rate.is_finite(), "{unit} rate {rate}");
    }
    assert!(
        text.contains("median ms") && text.contains("best ms"),
        "{text}"
    );
    assert!(!text.contains("FAIL"), "bench reported a failure:\n{text}");
}

#[test]
fn bench_report_quick_text() {
    // The string entry point the CLI prints (quick mode only here;
    // full mode is the same workloads with more repeats).
    let text = bench_report(true);
    assert!(text.contains("bench (quick)"), "{text}");
    assert!(text.contains(env!("CARGO_PKG_VERSION")), "{text}");
    assert!(text.contains("tokens/sec"), "{text}");
}
