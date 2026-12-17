//! Diagnostics: `doctor` (environment + actually-run self-checks) and
//! `bench` (measured timings) for the engine.
//!
//! Both reports are plain text so the CLI can print them verbatim, and
//! both also expose structured values ([`DoctorReport`], [`BenchReport`])
//! so callers can set an exit code or render their own view without
//! parsing strings.
//!
//! Honesty rules for this module:
//! - Self-checks really run the engine (train an MLP, generate with the
//!   GPT, round-trip GGUF bytes, round-trip Myanmar text through the
//!   tokenizer, run the CNN). A failure — including a panic inside a
//!   check — is reported as `FAIL` with the reason, never hidden.
//! - Bench numbers are measured with [`std::time::Instant`] on
//!   randomly-initialized tiny models with fixed synthetic data (model
//!   *quality* is irrelevant to speed here; the weights are untrained).
//!   Setup (building models/datasets) and one warmup run are excluded
//!   from the timings; the reported rate is derived from the median
//!   repeat. Nothing is hardcoded.
//! - The GPT bench uses a 256-token byte vocabulary with no `<eos>` in
//!   vocab, so greedy generation always decodes exactly the requested
//!   number of tokens instead of stopping early on `<eos>` and
//!   inflating/deflating the tokens/sec figure.

use std::fmt;
use std::hint::black_box;
use std::time::Instant;

use crate::cnn::{Cnn, CnnConfig};
use crate::data::{DataLoader, Dataset};
use crate::error::Result;
use crate::gguf::{parse_gguf_bytes, write_gguf_bytes_quantized, MetaValue, Quantization};
use crate::gpt::{Gpt, GptConfig};
use crate::nn::{Activation, Mlp};
use crate::optim::AdamW;
use crate::rng::Rng;
use crate::tokenizer::Tokenizer;
use crate::train::train_epoch_classification;

/// Feature summary lines shown by `doctor`. These describe what this
/// build of the crate contains; the self-checks below verify the core
/// model paths actually work, the rest is a capability listing.
const FEATURES: &[&str] = &[
    "models: MLP (tabular), GPT (tiny decoder Transformer, KV-cache generate), CNN (grayscale image)",
    "tokenizer: byte-level BPE (any UTF-8, incl. Myanmar; no unknown tokens)",
    "input formats: CSV, JSONL, SQLite, PDF text, PNG, JPEG (baseline), PGM/PPM, plain text",
    "model formats: binary checkpoint, JSON, GGUF v3 F32/Q8_0/Q4_0 (custom mmte-* architecture)",
    "serving: serve (HTTP web chat), telegram (bot via system curl transport)",
    "embedding: FFI C ABI (mmte_*)",
    "runtime: pure Rust, std only, zero external crates, CPU",
];

fn build_profile() -> &'static str {
    if cfg!(debug_assertions) {
        "debug assertions on (debug-like build; timings will be slower)"
    } else {
        "debug assertions off (release-like build)"
    }
}

fn endian() -> &'static str {
    if cfg!(target_endian = "little") {
        "little-endian"
    } else if cfg!(target_endian = "big") {
        "big-endian"
    } else {
        "unknown-endian"
    }
}

// ---------------------------------------------------------------------
// Doctor
// ---------------------------------------------------------------------

/// One self-check outcome: what ran, whether it passed, how long it
/// took (measured), and a human-readable detail line (measured values
/// on success, the failure reason on failure).
#[derive(Debug, Clone)]
pub struct SelfCheck {
    pub name: &'static str,
    pub passed: bool,
    pub elapsed_ms: f64,
    pub detail: String,
}

/// Structured `doctor` result. Render with [`fmt::Display`] (or use
/// [`doctor_report`]) and use [`DoctorReport::all_passed`] for an exit
/// code.
#[derive(Debug, Clone)]
pub struct DoctorReport {
    pub version: &'static str,
    pub package: &'static str,
    pub os: &'static str,
    pub arch: &'static str,
    pub family: &'static str,
    pub pointer_width_bits: u32,
    pub endian: &'static str,
    pub build_profile: &'static str,
    /// `std::thread::available_parallelism`, if the OS reports it.
    pub available_parallelism: Option<usize>,
    pub features: &'static [&'static str],
    pub checks: Vec<SelfCheck>,
}

impl DoctorReport {
    pub fn passed_count(&self) -> usize {
        self.checks.iter().filter(|c| c.passed).count()
    }

    pub fn all_passed(&self) -> bool {
        !self.checks.is_empty() && self.checks.iter().all(|c| c.passed)
    }
}

impl fmt::Display for DoctorReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Mm AI Train Engine doctor")?;
        writeln!(f, "version: {} ({})", self.version, self.package)?;
        writeln!(
            f,
            "target: {}/{} (family {}, {}-bit, {})",
            self.os, self.arch, self.family, self.pointer_width_bits, self.endian
        )?;
        writeln!(f, "build: {}", self.build_profile)?;
        match self.available_parallelism {
            Some(n) => writeln!(
                f,
                "available_parallelism: {n} (engine compute is single-threaded)"
            )?,
            None => writeln!(
                f,
                "available_parallelism: unknown (engine compute is single-threaded)"
            )?,
        }
        writeln!(f, "features:")?;
        for feature in self.features {
            writeln!(f, "  {feature}")?;
        }
        writeln!(f, "self-checks:")?;
        for check in &self.checks {
            writeln!(
                f,
                "  [{}] {} ({:.2} ms) - {}",
                if check.passed { "PASS" } else { "FAIL" },
                check.name,
                check.elapsed_ms,
                check.detail
            )?;
        }
        if self.all_passed() {
            write!(
                f,
                "result: PASS ({}/{} self-checks passed)",
                self.passed_count(),
                self.checks.len()
            )
        } else {
            write!(
                f,
                "result: FAIL ({}/{} self-checks passed; see FAIL lines above)",
                self.passed_count(),
                self.checks.len()
            )
        }
    }
}

/// Run one check, timing it. Errors and panics become a `FAIL` with the
/// reason instead of aborting the whole doctor report.
fn run_check(name: &'static str, check: impl FnOnce() -> Result<(bool, String)>) -> SelfCheck {
    let start = Instant::now();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(check));
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let (passed, detail) = match outcome {
        Ok(Ok((passed, detail))) => (passed, detail),
        Ok(Err(e)) => (false, format!("error: {e}")),
        Err(payload) => {
            let message = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown panic payload".to_string()
            };
            (false, format!("panicked: {message}"))
        }
    };
    SelfCheck {
        name,
        passed,
        elapsed_ms,
        detail,
    }
}

/// Tiny MLP actually trains: classification loss must drop substantially.
fn check_mlp_train() -> Result<(bool, String)> {
    let mut rng = Rng::new(42);
    let mut inputs = Vec::with_capacity(64);
    let mut labels = Vec::with_capacity(64);
    for _ in 0..64 {
        let row: Vec<f32> = (0..4).map(|_| rng.uniform(-1.0, 1.0)).collect();
        // Quadrant of (x0, x1) -> 4 classes; x2/x3 are noise features.
        let label = usize::from(row[0] > 0.0) * 2 + usize::from(row[1] > 0.0);
        inputs.push(row);
        labels.push(label);
    }
    let dataset = Dataset::classification(inputs, labels)?;
    let mut loader = DataLoader::new(dataset, 16, true, 7)?;
    let mut model = Mlp::new(&[4, 16, 4], Activation::Relu, &mut Rng::new(42))?;
    let mut optimizer = AdamW::new(0.01);
    let epochs = 25;
    let mut first = f64::NAN;
    let mut last = f64::NAN;
    for epoch in 0..epochs {
        let loss = train_epoch_classification(&mut model, &mut loader, &mut optimizer)?;
        if epoch == 0 {
            first = loss;
        }
        last = loss;
    }
    let passed = first.is_finite() && last.is_finite() && last < first * 0.5;
    Ok((
        passed,
        format!("loss {first:.4} -> {last:.4} over {epochs} epochs (64 samples, MLP 4-16-4)"),
    ))
}

/// GPT generation runs, and the KV-cache path agrees token-for-token
/// with the uncached reference path (greedy, same seed).
fn check_gpt_generate() -> Result<(bool, String)> {
    let config = GptConfig {
        vocab_size: 256,
        context: 32,
        d_model: 32,
        n_layer: 2,
        n_head: 4,
    };
    let model = Gpt::new(config, &mut Rng::new(42))?;
    let prompt: Vec<usize> = b"Hello, Myanmar".iter().map(|&b| b as usize).collect();
    let max_tokens = 8;
    let cached = model.generate(&prompt, max_tokens, 0.0, 0, &mut Rng::new(1))?;
    let uncached = model.generate_uncached(&prompt, max_tokens, 0.0, 0, &mut Rng::new(1))?;
    let passed = cached.len() == max_tokens
        && cached == uncached
        && cached.iter().all(|&t| t < config.vocab_size);
    Ok((
        passed,
        format!(
            "{} greedy tokens generated, KV-cache output {} uncached output",
            cached.len(),
            if cached == uncached { "==" } else { "!=" }
        ),
    ))
}

/// GGUF write/read round-trip in memory: F32 must come back exact,
/// Q8_0/Q4_0 must parse back with the same names/shapes, smaller
/// bytes, and values close to the originals.
fn check_gguf_round_trip() -> Result<(bool, String)> {
    let model = Mlp::new(&[16, 32, 4], Activation::Relu, &mut Rng::new(42))?;
    let params = model.params();
    let metadata = vec![
        (
            "general.architecture".to_string(),
            MetaValue::Str("mmte-mlp".to_string()),
        ),
        ("mmte.diag".to_string(), MetaValue::Bool(true)),
    ];
    let max_abs = params
        .iter()
        .flat_map(|p| p.data.iter())
        .fold(0.0f32, |m, v| m.max(v.abs()));

    let mut sizes = Vec::new();
    let mut problems: Vec<String> = Vec::new();
    for quant in [Quantization::F32, Quantization::Q8_0, Quantization::Q4_0] {
        let bytes = write_gguf_bytes_quantized(&metadata, params, quant)?;
        sizes.push(bytes.len());
        let parsed = parse_gguf_bytes(&bytes)?;
        if parsed.tensors.len() != params.len() {
            problems.push(format!(
                "{}: {} tensors back, expected {}",
                quant.name(),
                parsed.tensors.len(),
                params.len()
            ));
            continue;
        }
        let mut max_err = 0.0f32;
        for (want, got) in params.iter().zip(&parsed.tensors) {
            if want.name != got.name || want.shape != got.shape {
                problems.push(format!(
                    "{}: tensor {} {:?} came back as {} {:?}",
                    quant.name(),
                    want.name,
                    want.shape,
                    got.name,
                    got.shape
                ));
            }
            for (&a, &b) in want.data.iter().zip(&got.data) {
                max_err = max_err.max((a - b).abs());
            }
        }
        // F32 is lossless; quantized error is bounded by the block
        // scale step, well under these fractions of the largest weight.
        let tolerance = match quant {
            Quantization::F32 => 0.0,
            Quantization::Q8_0 => max_abs / 50.0,
            Quantization::Q4_0 => max_abs / 4.0,
        };
        if !max_err.is_finite() || max_err > tolerance {
            problems.push(format!(
                "{}: max round-trip error {max_err:.6} exceeds tolerance {tolerance:.6}",
                quant.name()
            ));
        }
        if quant != Quantization::F32 {
            match parsed.metadata.get("mmte.quantization") {
                Some(value) if value.as_str() == Some(quant.name()) => {}
                other => problems.push(format!(
                    "{}: mmte.quantization metadata is {other:?}",
                    quant.name()
                )),
            }
        }
    }
    if !(sizes[1] < sizes[0] && sizes[2] < sizes[1]) {
        problems.push(format!(
            "quantized sizes not smaller than F32: f32={} q8_0={} q4_0={} bytes",
            sizes[0], sizes[1], sizes[2]
        ));
    }
    let passed = problems.is_empty();
    let detail = if passed {
        format!(
            "F32 exact, Q8_0/Q4_0 approximate; sizes f32={} q8_0={} q4_0={} bytes",
            sizes[0], sizes[1], sizes[2]
        )
    } else {
        problems.join("; ")
    };
    Ok((passed, detail))
}

/// Byte-level BPE trained on Myanmar text encodes and decodes a
/// Myanmar sentence losslessly (and so does the merge-free tokenizer).
fn check_tokenizer_myanmar() -> Result<(bool, String)> {
    let sentence = "မင်္ဂလာပါ။ ကျေးဇူးတင်ပါသည်။ မြန်မာဘာသာ AI model";
    let corpus = format!("{sentence} ").repeat(24);
    let tokenizer = Tokenizer::train(&corpus, 320)?;
    let tokens = tokenizer.encode(sentence);
    let decoded = tokenizer.decode(&tokens)?;
    let byte_level = Tokenizer::byte_level();
    let byte_decoded = byte_level.decode(&byte_level.encode(sentence))?;
    let passed = decoded == sentence && byte_decoded == sentence && !tokens.is_empty();
    Ok((
        passed,
        format!(
            "Myanmar sentence {} chars -> {} BPE tokens (vocab {}) -> decode {}",
            sentence.chars().count(),
            tokens.len(),
            tokenizer.vocab_size(),
            if decoded == sentence {
                "exact"
            } else {
                "MISMATCH"
            }
        ),
    ))
}

/// CNN forward produces finite class probabilities summing to 1.
fn check_cnn_forward() -> Result<(bool, String)> {
    let config = CnnConfig {
        input_size: 16,
        channels1: 8,
        channels2: 16,
        num_classes: 4,
    };
    let model = Cnn::new(config, &mut Rng::new(42))?;
    let mut rng = Rng::new(7);
    let image: Vec<f32> = (0..16 * 16).map(|_| rng.next_f32()).collect();
    let proba = model.predict_proba(&image)?;
    let sum: f32 = proba.iter().sum();
    let passed = proba.len() == config.num_classes
        && proba
            .iter()
            .all(|p| p.is_finite() && (0.0..=1.0).contains(p))
        && (sum - 1.0).abs() < 1e-4;
    Ok((
        passed,
        format!(
            "{} class probabilities, sum {sum:.6} (16x16 image, channels 8/16)",
            proba.len()
        ),
    ))
}

/// Run all self-checks and collect the structured doctor report.
pub fn doctor() -> DoctorReport {
    let checks = vec![
        run_check("mlp_train_loss_decreases", check_mlp_train),
        run_check("gpt_generate_kv_cache", check_gpt_generate),
        run_check("gguf_write_read_round_trip", check_gguf_round_trip),
        run_check("tokenizer_myanmar_round_trip", check_tokenizer_myanmar),
        run_check("cnn_forward_probabilities", check_cnn_forward),
    ];
    DoctorReport {
        version: env!("CARGO_PKG_VERSION"),
        package: env!("CARGO_PKG_NAME"),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        family: std::env::consts::FAMILY,
        pointer_width_bits: usize::BITS,
        endian: endian(),
        build_profile: build_profile(),
        available_parallelism: std::thread::available_parallelism().ok().map(|n| n.get()),
        features: FEATURES,
        checks,
    }
}

/// Plain-text doctor report (what the CLI prints for `doctor`).
pub fn doctor_report() -> String {
    doctor().to_string()
}

// ---------------------------------------------------------------------
// Bench
// ---------------------------------------------------------------------

/// One measured bench row. `rate` is `work / median time` in
/// `rate_unit` (e.g. `samples/sec`); `note` carries a measured
/// by-product (final loss, output checksum, file size, ...) proving
/// the work really ran.
#[derive(Debug, Clone)]
pub struct BenchRow {
    pub name: &'static str,
    pub config: String,
    pub repeats: usize,
    pub median_ms: f64,
    pub best_ms: f64,
    pub rate: f64,
    pub rate_unit: &'static str,
    pub note: String,
}

/// Structured `bench` result. `failures` lists benches that errored
/// (reported, not hidden); [`BenchReport::all_ok`] is for exit codes.
#[derive(Debug, Clone)]
pub struct BenchReport {
    pub quick: bool,
    pub version: &'static str,
    pub os: &'static str,
    pub arch: &'static str,
    pub build_profile: &'static str,
    pub rows: Vec<BenchRow>,
    pub failures: Vec<String>,
    /// Wall time of the whole bench, including setup and warmups.
    pub total_ms: f64,
}

impl BenchReport {
    pub fn all_ok(&self) -> bool {
        self.failures.is_empty() && !self.rows.is_empty()
    }
}

/// Rates are printed without thousands separators so lines stay
/// machine-parseable (`415000 samples/sec`, not `415,000 ...`).
fn format_rate(rate: f64) -> String {
    if rate >= 1000.0 {
        format!("{rate:.0}")
    } else if rate >= 10.0 {
        format!("{rate:.1}")
    } else if rate >= 0.01 {
        format!("{rate:.2}")
    } else {
        // Very slow machine: keep enough digits that a positive rate
        // never renders as "0.00" (lines must stay parseable as > 0).
        format!("{rate:.6}")
    }
}

impl fmt::Display for BenchReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Mm AI Train Engine bench ({})",
            if self.quick { "quick" } else { "full" }
        )?;
        writeln!(
            f,
            "version: {}  target: {}/{}  build: {}",
            self.version, self.os, self.arch, self.build_profile
        )?;
        writeln!(
            f,
            "note: randomly-initialized tiny models, fixed synthetic data; \
             setup and 1 warmup run excluded, rate from median repeat"
        )?;
        writeln!(
            f,
            "name | config | repeats | median ms | best ms | rate | note"
        )?;
        for row in &self.rows {
            writeln!(
                f,
                "{} | {} | {} | {:.3} | {:.3} | {} {} | {}",
                row.name,
                row.config,
                row.repeats,
                row.median_ms,
                row.best_ms,
                format_rate(row.rate),
                row.rate_unit,
                row.note
            )?;
        }
        for failure in &self.failures {
            writeln!(f, "{failure} | FAIL")?;
        }
        writeln!(
            f,
            "total: {:.1} ms (including setup and warmups)",
            self.total_ms
        )?;
        if self.all_ok() {
            write!(f, "result: PASS ({} benches completed)", self.rows.len())
        } else {
            write!(
                f,
                "result: FAIL ({} benches completed, {} failed; see FAIL lines above)",
                self.rows.len(),
                self.failures.len()
            )
        }
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) / 2.0
    }
}

/// Time `run` over `repeats` repeats after one warmup run. `setup`
/// runs untimed before every run (warmup included) so each repeat
/// starts from identical state. `run` returns `(work, note)` where
/// `work` is the amount done in the caller's rate unit (samples,
/// tokens, images, MB, ...); the note from the last timed run is kept.
fn time_it<S>(
    repeats: usize,
    mut setup: impl FnMut() -> Result<S>,
    mut run: impl FnMut(&mut S) -> Result<(f64, String)>,
) -> Result<(f64, f64, f64, String)> {
    // Warmup (untimed): page in code/allocations before measuring.
    let mut state = setup()?;
    black_box(run(&mut state)?);

    let mut times_ms = Vec::with_capacity(repeats);
    let mut last = (0.0, String::new());
    for _ in 0..repeats {
        let mut state = setup()?;
        let start = Instant::now();
        let outcome = run(&mut state)?;
        let elapsed = start.elapsed().as_secs_f64();
        black_box(&outcome);
        times_ms.push(elapsed * 1000.0);
        last = outcome;
    }
    let best_ms = times_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let median_ms = median(&mut times_ms);
    // Instant has nanosecond resolution; the floor only guards a
    // theoretical zero-duration measurement dividing into infinity.
    let rate = last.0 / (median_ms / 1000.0).max(1e-9);
    Ok((median_ms, best_ms, rate, last.1))
}

struct BenchParams {
    repeats: usize,
    mlp_predict_calls: usize,
    cnn_predict_calls: usize,
    gguf_export_calls: usize,
}

fn bench_params(quick: bool) -> BenchParams {
    if quick {
        BenchParams {
            repeats: 3,
            mlp_predict_calls: 10,
            cnn_predict_calls: 3,
            gguf_export_calls: 3,
        }
    } else {
        BenchParams {
            repeats: 5,
            mlp_predict_calls: 100,
            cnn_predict_calls: 20,
            gguf_export_calls: 20,
        }
    }
}

/// Fixed synthetic classification data: `n` samples x 16 features,
/// label from the signs of the first two features (4 classes).
fn synthetic_dataset(n: usize) -> Result<Dataset> {
    let mut rng = Rng::new(42);
    let mut inputs = Vec::with_capacity(n);
    let mut labels = Vec::with_capacity(n);
    for _ in 0..n {
        let row: Vec<f32> = (0..16).map(|_| rng.uniform(-1.0, 1.0)).collect();
        labels.push(usize::from(row[0] > 0.0) * 2 + usize::from(row[1] > 0.0));
        inputs.push(row);
    }
    Dataset::classification(inputs, labels)
}

fn bench_mlp_train_epoch(params: &BenchParams) -> Result<BenchRow> {
    let dataset = synthetic_dataset(512)?;
    let (median_ms, best_ms, rate, note) = time_it(
        params.repeats,
        || {
            let loader = DataLoader::new(dataset.clone(), 32, true, 7)?;
            let model = Mlp::new(&[16, 64, 32, 4], Activation::Relu, &mut Rng::new(42))?;
            Ok((model, loader, AdamW::new(0.005)))
        },
        |(model, loader, optimizer)| {
            let loss = train_epoch_classification(model, loader, optimizer)?;
            Ok((512.0, format!("epoch loss {loss:.4}")))
        },
    )?;
    Ok(BenchRow {
        name: "mlp_train_epoch",
        config: "512 samples x 16 features, MLP 16-64-32-4, batch 32, AdamW".to_string(),
        repeats: params.repeats,
        median_ms,
        best_ms,
        rate,
        rate_unit: "samples/sec",
        note,
    })
}

fn bench_mlp_predict(params: &BenchParams) -> Result<BenchRow> {
    let model = Mlp::new(&[16, 64, 32, 4], Activation::Relu, &mut Rng::new(42))?;
    let batch = 256;
    let mut rng = Rng::new(7);
    let inputs: Vec<f32> = (0..batch * 16).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let calls = params.mlp_predict_calls;
    let (median_ms, best_ms, rate, note) = time_it(
        params.repeats,
        || Ok(()),
        |()| {
            let mut checksum = 0.0f32;
            for _ in 0..calls {
                let out = model.predict(black_box(&inputs), batch)?;
                checksum += out.iter().sum::<f32>();
            }
            Ok((
                (batch * calls) as f64,
                format!("output checksum {checksum:.3}"),
            ))
        },
    )?;
    Ok(BenchRow {
        name: "mlp_predict",
        config: format!("MLP 16-64-32-4, batch {batch} x {calls} calls"),
        repeats: params.repeats,
        median_ms,
        best_ms,
        rate,
        rate_unit: "samples/sec",
        note,
    })
}

fn bench_gpt_generate(params: &BenchParams) -> Result<BenchRow> {
    let config = GptConfig {
        vocab_size: 256,
        context: 96,
        d_model: 64,
        n_layer: 2,
        n_head: 4,
    };
    let model = Gpt::new(config, &mut Rng::new(42))?;
    let prompt: Vec<usize> = b"Hello, Myanmar AI".iter().map(|&b| b as usize).collect();
    let max_tokens = 64;
    let (median_ms, best_ms, rate, note) = time_it(
        params.repeats,
        || Ok(()),
        |()| {
            // Greedy + KV cache (Gpt::generate). Vocab has no <eos>,
            // so exactly max_tokens are decoded every run.
            let generated = model.generate(&prompt, max_tokens, 0.0, 0, &mut Rng::new(1))?;
            let checksum: usize = generated.iter().sum();
            Ok((
                generated.len() as f64,
                format!("{} tokens, id checksum {checksum}", generated.len()),
            ))
        },
    )?;
    Ok(BenchRow {
        name: "gpt_generate",
        config: format!(
            "GPT d_model 64, 2 layers, 4 heads, context 96, vocab 256, \
             prompt {} tokens, greedy KV-cache decode {max_tokens} tokens",
            prompt.len()
        ),
        repeats: params.repeats,
        median_ms,
        best_ms,
        rate,
        rate_unit: "tokens/sec",
        note,
    })
}

fn bench_cnn_predict(params: &BenchParams) -> Result<BenchRow> {
    let config = CnnConfig {
        input_size: 16,
        channels1: 8,
        channels2: 16,
        num_classes: 4,
    };
    let model = Cnn::new(config, &mut Rng::new(42))?;
    let batch = 16;
    let mut rng = Rng::new(7);
    let images: Vec<f32> = (0..batch * 16 * 16).map(|_| rng.next_f32()).collect();
    let calls = params.cnn_predict_calls;
    let (median_ms, best_ms, rate, note) = time_it(
        params.repeats,
        || Ok(()),
        |()| {
            let mut checksum = 0.0f32;
            for _ in 0..calls {
                let logits = model.logits(black_box(&images), batch)?;
                checksum += logits.iter().sum::<f32>();
            }
            Ok((
                (batch * calls) as f64,
                format!("logit checksum {checksum:.3}"),
            ))
        },
    )?;
    Ok(BenchRow {
        name: "cnn_predict",
        config: format!("CNN 16x16, channels 8/16, 4 classes, batch {batch} x {calls} calls"),
        repeats: params.repeats,
        median_ms,
        best_ms,
        rate,
        rate_unit: "images/sec",
        note,
    })
}

fn bench_gguf_export(params: &BenchParams, quant: Quantization) -> Result<BenchRow> {
    // ~82k parameters: big enough that quantization size differences
    // are obvious, small enough to export many times.
    let model = Mlp::new(&[64, 256, 256, 10], Activation::Relu, &mut Rng::new(42))?;
    let metadata = vec![(
        "general.architecture".to_string(),
        MetaValue::Str("mmte-mlp".to_string()),
    )];
    let calls = params.gguf_export_calls;
    let (median_ms, best_ms, rate, note) = time_it(
        params.repeats,
        || Ok(()),
        |()| {
            let mut size = 0usize;
            for _ in 0..calls {
                let bytes = write_gguf_bytes_quantized(&metadata, model.params(), quant)?;
                size = black_box(bytes.len());
            }
            Ok((
                size as f64 * calls as f64 / 1_000_000.0,
                format!("size {size} bytes"),
            ))
        },
    )?;
    Ok(BenchRow {
        name: match quant {
            Quantization::F32 => "gguf_export_f32",
            Quantization::Q8_0 => "gguf_export_q8_0",
            Quantization::Q4_0 => "gguf_export_q4_0",
        },
        config: format!(
            "MLP 64-256-256-10 ({} params) to GGUF {} bytes x {calls} calls",
            model.param_count(),
            quant.name()
        ),
        repeats: params.repeats,
        median_ms,
        best_ms,
        rate,
        rate_unit: "MB/sec",
        note,
    })
}

/// Run the bench suite. `quick` uses fewer repeats/inner calls (same
/// workloads, so numbers stay comparable); full mode repeats more for
/// stabler medians. A bench that errors is listed in `failures`
/// instead of aborting the rest.
pub fn bench(quick: bool) -> BenchReport {
    let start = Instant::now();
    let params = bench_params(quick);
    let benches: Vec<(&'static str, Result<BenchRow>)> = vec![
        ("mlp_train_epoch", bench_mlp_train_epoch(&params)),
        ("mlp_predict", bench_mlp_predict(&params)),
        ("gpt_generate", bench_gpt_generate(&params)),
        ("cnn_predict", bench_cnn_predict(&params)),
        (
            "gguf_export_f32",
            bench_gguf_export(&params, Quantization::F32),
        ),
        (
            "gguf_export_q8_0",
            bench_gguf_export(&params, Quantization::Q8_0),
        ),
        (
            "gguf_export_q4_0",
            bench_gguf_export(&params, Quantization::Q4_0),
        ),
    ];
    let mut rows = Vec::new();
    let mut failures = Vec::new();
    for (name, outcome) in benches {
        match outcome {
            Ok(row) => rows.push(row),
            Err(e) => failures.push(format!("{name} | error: {e}")),
        }
    }
    BenchReport {
        quick,
        version: env!("CARGO_PKG_VERSION"),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        build_profile: build_profile(),
        rows,
        failures,
        total_ms: start.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Plain-text bench report (what the CLI prints for `bench`).
pub fn bench_report(quick: bool) -> String {
    bench(quick).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_odd_and_even() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), 2.5);
    }

    #[test]
    fn rate_format_has_no_separators() {
        assert_eq!(format_rate(415_000.4), "415000");
        assert_eq!(format_rate(123.46), "123.5");
        assert_eq!(format_rate(1.234), "1.23");
        assert_eq!(format_rate(0.0012), "0.001200");
    }
}
