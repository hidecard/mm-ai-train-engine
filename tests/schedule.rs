//! Training-quality core: LR schedules, gradient clipping, early
//! stopping, schedule/clip wiring in the MLP + GPT loops, and exact
//! checkpoint resume (weights + AdamW moments + RNG + schedule step).

use mm_ai_train_engine::checkpoint::{
    load_model, load_model_any_with_resume, load_model_with_resume, load_params,
    load_params_with_resume, save_model, save_model_any_with_resume, save_model_with_resume,
    save_params, save_params_with_resume, ModelFile, ResumeState,
};
use mm_ai_train_engine::data::{DataLoader, Dataset};
use mm_ai_train_engine::gpt::{Gpt, GptConfig, GptTrainOptions};
use mm_ai_train_engine::nn::{Activation, Mlp, Param};
use mm_ai_train_engine::optim::{AdamW, Optimizer, Sgd};
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::schedule::{clip_grad_norm, grad_norm, EarlyStopping, LrSchedule};
use mm_ai_train_engine::train::{
    train_epoch_regression_with_options, train_epoch_regression_with_stats, TrainOptions,
};

fn temp_path(tag: &str, ext: &str) -> std::path::PathBuf {
    // Pid + atomic counter: parallel tests (and a reused pid with
    // leftover files) can never collide on the same path.
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "mm-ai-train-engine-schedule-test-{}-{n}-{tag}.{ext}",
        std::process::id()
    ))
}

fn close(actual: f32, expected: f32, what: &str) {
    assert!(
        (actual - expected).abs() < 1e-6,
        "{what}: {actual} != {expected}"
    );
}

#[test]
fn cosine_endpoints_and_monotonic_decay() {
    let schedule = LrSchedule::cosine(100, 0.1).unwrap();
    close(schedule.lr_at(0, 0.05), 0.05, "cosine start = base");
    close(
        schedule.lr_at(100, 0.05),
        0.005,
        "cosine end = base * ratio",
    );
    close(schedule.lr_at(10_000, 0.05), 0.005, "cosine stays at floor");
    // Halfway through a cosine is halfway between base and floor.
    close(schedule.lr_at(50, 0.05), 0.0275, "cosine midpoint");
    let mut previous = f32::INFINITY;
    for step in 0..=100 {
        let lr = schedule.lr_at(step, 0.05);
        assert!(lr <= previous, "step {step}: {lr} > {previous}");
        assert!((0.005..=0.05).contains(&lr), "step {step}: {lr}");
        previous = lr;
    }
    // Ratio 0 decays all the way to zero; constant never moves.
    close(
        LrSchedule::cosine(10, 0.0).unwrap().lr_at(10, 0.05),
        0.0,
        "zero floor",
    );
    close(LrSchedule::Constant.lr_at(999, 0.05), 0.05, "constant");
}

#[test]
fn warmup_ramps_then_cosine_decays() {
    let schedule = LrSchedule::warmup_cosine(10, 110, 0.1).unwrap();
    close(
        schedule.lr_at(0, 0.1),
        0.01,
        "warmup first step is base/warmup",
    );
    close(schedule.lr_at(4, 0.1), 0.05, "warmup halfway");
    close(schedule.lr_at(9, 0.1), 0.1, "warmup reaches base");
    close(schedule.lr_at(10, 0.1), 0.1, "cosine phase starts at base");
    close(schedule.lr_at(110, 0.1), 0.01, "ends at floor");
    close(schedule.lr_at(500, 0.1), 0.01, "stays at floor");
    let mut previous = 0.0;
    for step in 0..10 {
        let lr = schedule.lr_at(step, 0.1);
        assert!(lr > previous, "warmup step {step}: {lr} <= {previous}");
        previous = lr;
    }
    let mut previous = f32::INFINITY;
    for step in 10..=110 {
        let lr = schedule.lr_at(step, 0.1);
        assert!(lr <= previous, "decay step {step}: {lr} > {previous}");
        previous = lr;
    }
}

#[test]
fn step_decay_and_schedule_validation() {
    let schedule = LrSchedule::step_decay(10, 0.5, 0.1).unwrap();
    close(schedule.lr_at(0, 0.08), 0.08, "step 0");
    close(schedule.lr_at(9, 0.08), 0.08, "before first decay");
    close(schedule.lr_at(10, 0.08), 0.04, "first decay");
    close(schedule.lr_at(25, 0.08), 0.02, "second decay");
    close(schedule.lr_at(1_000, 0.08), 0.008, "floored at ratio");

    assert!(LrSchedule::cosine(0, 0.1).is_err());
    assert!(LrSchedule::cosine(10, 1.5).is_err());
    assert!(LrSchedule::warmup_cosine(0, 10, 0.1).is_err());
    assert!(LrSchedule::warmup_cosine(20, 10, 0.1).is_err());
    assert!(LrSchedule::step_decay(0, 0.5, 0.0).is_err());
    assert!(LrSchedule::step_decay(10, 0.0, 0.0).is_err());
    assert!(LrSchedule::step_decay(10, f32::NAN, 0.0).is_err());
    assert_eq!(schedule.name(), "step");
}

fn param_with_grad(grad: Vec<f32>) -> Param {
    let n = grad.len();
    let mut param = Param::new("p", vec![n], vec![0.0; n]).unwrap();
    param.grad = grad;
    param
}

#[test]
fn clipping_scales_to_max_norm_and_leaves_small_grads_alone() {
    // Norm of [3, 4] is 5; clipping to 2.5 halves every gradient.
    let mut params = vec![param_with_grad(vec![3.0, 4.0])];
    let pre = clip_grad_norm(&mut params, 2.5);
    close(pre, 5.0, "pre-clip norm returned");
    close(grad_norm(&params), 2.5, "post-clip norm == max");
    assert_eq!(params[0].grad, vec![1.5, 2.0]);

    // Under the cap: untouched, bit for bit.
    let mut params = vec![param_with_grad(vec![0.3, 0.4]), param_with_grad(vec![0.0])];
    let pre = clip_grad_norm(&mut params, 1.0);
    close(pre, 0.5, "under-cap norm");
    assert_eq!(params[0].grad, vec![0.3, 0.4]);

    // Global across params, not per-param: [3] and [4] together clip.
    let mut params = vec![param_with_grad(vec![3.0]), param_with_grad(vec![4.0])];
    clip_grad_norm(&mut params, 2.5);
    close(grad_norm(&params), 2.5, "global norm clipped");
    assert_eq!(params[0].grad, vec![1.5]);
    assert_eq!(params[1].grad, vec![2.0]);

    // Disabled cap and empty params are no-ops.
    let mut params = vec![param_with_grad(vec![3.0, 4.0])];
    close(
        clip_grad_norm(&mut params, 0.0),
        5.0,
        "disabled still reports norm",
    );
    assert_eq!(params[0].grad, vec![3.0, 4.0]);
    close(clip_grad_norm(&mut [], 1.0), 0.0, "no params");
}

#[test]
fn early_stopping_triggers_after_patience_and_resets_on_improvement() {
    let mut stopper = EarlyStopping::new(3, 0.01).unwrap();
    assert!(!stopper.update(1.0));
    assert!(stopper.is_best());
    assert!(!stopper.update(0.9));
    assert!(stopper.is_best());
    // Improvement smaller than min_delta does not reset the wait.
    assert!(!stopper.update(0.895));
    assert!(!stopper.is_best());
    assert_eq!(stopper.wait(), 1);
    assert!(!stopper.update(0.92));
    assert_eq!(stopper.wait(), 2);
    // Real improvement resets.
    assert!(!stopper.update(0.85));
    assert!(stopper.is_best());
    assert_eq!(stopper.wait(), 0);
    close(stopper.best() as f32, 0.85, "best tracked");
    // Three non-improvements in a row stop, exactly at patience.
    assert!(!stopper.update(0.86));
    assert!(!stopper.update(f64::NAN)); // NaN never improves
    assert!(stopper.update(0.88));
    assert_eq!(stopper.wait(), 3);

    assert!(EarlyStopping::new(0, 0.0).is_err());
    assert!(EarlyStopping::new(3, -0.1).is_err());
    stopper.reset();
    assert_eq!(stopper.wait(), 0);
    assert!(stopper.best().is_infinite());
    assert!(!stopper.update(5.0));
    assert!(stopper.is_best());
}

#[test]
fn optimizers_accept_scheduled_lr() {
    let mut sgd = Sgd::new(0.1, 0.0);
    sgd.set_lr(0.01);
    close(sgd.lr(), 0.01, "sgd lr set");
    sgd.set_lr(-1.0);
    close(sgd.lr(), 0.01, "negative lr ignored");
    let mut adam = AdamW::new(0.1);
    adam.set_lr(0.001);
    close(adam.lr(), 0.001, "adamw lr set");
    adam.set_lr(f32::NAN);
    close(adam.lr(), 0.001, "NaN lr ignored");
}

fn regression_dataset() -> Dataset {
    let inputs: Vec<Vec<f32>> = (0..24)
        .map(|i| vec![(i % 6) as f32 / 5.0, (i / 6) as f32 / 3.0])
        .collect();
    let targets: Vec<Vec<f32>> = inputs
        .iter()
        .map(|row| vec![0.5 * row[0] + row[1] * row[1]])
        .collect();
    Dataset::regression(inputs, targets).unwrap()
}

#[test]
fn train_options_apply_schedule_clip_and_count_steps() {
    // 24 samples / batch 6 = 4 steps per epoch.
    let mut loader = DataLoader::new(regression_dataset(), 6, true, 7).unwrap();
    let mut model = Mlp::new(&[2, 8, 1], Activation::Tanh, &mut Rng::new(42)).unwrap();
    let mut optimizer = AdamW::new(0.05);
    let schedule = LrSchedule::warmup_cosine(2, 8, 0.1).unwrap();
    // base_lr None: captured from the optimizer and remembered, so the
    // second epoch does not re-base on the decayed rate.
    let mut options = TrainOptions {
        schedule,
        base_lr: None,
        grad_clip: Some(0.001), // tiny cap: clipping must engage
        step: 0,
    };
    let first =
        train_epoch_regression_with_stats(&mut model, &mut loader, &mut optimizer, &mut options)
            .unwrap();
    assert_eq!(first.steps, 4);
    assert_eq!(options.step, 4);
    assert_eq!(options.base_lr, Some(0.05));
    assert!(
        first.max_grad_norm > 0.001,
        "clip saw norm {}",
        first.max_grad_norm
    );
    close(first.last_lr, schedule.lr_at(3, 0.05), "epoch 1 last lr");
    close(
        optimizer.lr(),
        first.last_lr,
        "optimizer left at scheduled lr",
    );

    let second =
        train_epoch_regression_with_stats(&mut model, &mut loader, &mut optimizer, &mut options)
            .unwrap();
    assert_eq!(options.step, 8);
    close(
        second.last_lr,
        schedule.lr_at(7, 0.05),
        "epoch 2 last lr from original base",
    );

    // Invalid options are errors before any training happens.
    let mut bad = TrainOptions::new(schedule, 0.05).with_grad_clip(0.0);
    assert!(
        train_epoch_regression_with_options(&mut model, &mut loader, &mut optimizer, &mut bad)
            .is_err()
    );
}

#[test]
fn gpt_training_honours_schedule_and_clip_options() {
    let config = GptConfig {
        vocab_size: 32,
        context: 16,
        d_model: 16,
        n_layer: 1,
        n_head: 2,
    };
    let sequences: Vec<Vec<usize>> = vec![
        (0..14).map(|i| (i * 3) % 32).collect(),
        (0..14).map(|i| (i * 5 + 1) % 32).collect(),
    ];
    let mut model = Gpt::new(config, &mut Rng::new(3)).unwrap();
    // 2 sequences = 2 steps/epoch, 3 epochs = 6 steps total.
    let mut options = GptTrainOptions::new(0.01)
        .with_schedule(LrSchedule::warmup_cosine(2, 6, 0.1).unwrap())
        .with_grad_clip(0.5);
    let mut losses = Vec::new();
    let final_loss = model
        .train_on_sequences_with_options(&sequences, 3, &mut options, 9, |_, loss| {
            losses.push(loss)
        })
        .unwrap();
    assert_eq!(options.step, 6);
    assert!(
        final_loss.is_finite() && final_loss < losses[0],
        "{losses:?}"
    );

    let mut bad = GptTrainOptions::new(-1.0);
    assert!(model
        .train_on_sequences_with_options(&sequences, 1, &mut bad, 9, |_, _| {})
        .is_err());
}

#[test]
fn resume_continues_exactly_like_uninterrupted_training() {
    // 4 batches/epoch; 6 epochs + 5 resumed = 11 uninterrupted.
    let (first_epochs, second_epochs) = (6u64, 5u64);
    let total_steps = (first_epochs + second_epochs) * 4;
    let schedule = LrSchedule::warmup_cosine(5, total_steps, 0.1).unwrap();
    let make_options = || TrainOptions::new(schedule, 0.03).with_grad_clip(1.0);

    // Uninterrupted reference run.
    let mut loader = DataLoader::new(regression_dataset(), 6, true, 123).unwrap();
    let mut model = Mlp::new(&[2, 8, 1], Activation::Tanh, &mut Rng::new(42)).unwrap();
    let mut optimizer = AdamW::new(0.03).with_weight_decay(0.01);
    let mut options = make_options();
    let mut reference_loss = f64::NAN;
    for _ in 0..first_epochs + second_epochs {
        reference_loss = train_epoch_regression_with_options(
            &mut model,
            &mut loader,
            &mut optimizer,
            &mut options,
        )
        .unwrap();
    }
    let reference_params: Vec<Vec<f32>> = model.params().iter().map(|p| p.data.clone()).collect();
    assert_eq!(options.step, total_steps);
    assert_eq!(optimizer.step_count(), total_steps);

    // Split run: train, checkpoint with resume state, restore into
    // fresh objects built from different seeds, continue.
    let mut loader = DataLoader::new(regression_dataset(), 6, true, 123).unwrap();
    let mut model = Mlp::new(&[2, 8, 1], Activation::Tanh, &mut Rng::new(42)).unwrap();
    let mut optimizer = AdamW::new(0.03).with_weight_decay(0.01);
    let mut options = make_options();
    let mut early = EarlyStopping::new(4, 0.001).unwrap();
    let mut split_loss = f64::NAN;
    for _ in 0..first_epochs {
        split_loss = train_epoch_regression_with_options(
            &mut model,
            &mut loader,
            &mut optimizer,
            &mut options,
        )
        .unwrap();
        early.update(split_loss);
    }
    let resume = ResumeState {
        epoch: first_epochs,
        step: options.step,
        base_lr: options.base_lr,
        schedule: Some(options.schedule),
        grad_clip: options.grad_clip,
        rng_state: Some(loader.rng_state()),
        adamw: Some(optimizer.state()),
        early_stopping: Some(early),
    };
    let path = temp_path("resume", "ckpt");
    save_params_with_resume(&path, model.params(), &resume).unwrap();

    // Plain loader still reads the file (ignoring the section).
    let mut plain = Mlp::new(&[2, 8, 1], Activation::Tanh, &mut Rng::new(999)).unwrap();
    load_params(&path, plain.params_mut()).unwrap();
    for (a, b) in model.params().iter().zip(plain.params()) {
        assert_eq!(a.data, b.data);
    }

    let mut restored = Mlp::new(&[2, 8, 1], Activation::Tanh, &mut Rng::new(999)).unwrap();
    let loaded = load_params_with_resume(&path, restored.params_mut())
        .unwrap()
        .expect("resume section present");
    assert_eq!(loaded, resume);
    assert_eq!(loaded.epoch, first_epochs);
    assert_eq!(loaded.adamw.as_ref().unwrap().t, first_epochs * 4);

    let mut loader = DataLoader::new(regression_dataset(), 6, true, 999).unwrap();
    loader.set_rng_state(loaded.rng_state.unwrap());
    let mut optimizer = AdamW::new(9.9); // wrong on purpose; state overwrites
    optimizer
        .restore_state(loaded.adamw.clone().unwrap(), restored.params())
        .unwrap();
    let mut options = TrainOptions::new(loaded.schedule.unwrap(), loaded.base_lr.unwrap())
        .with_grad_clip(loaded.grad_clip.unwrap())
        .with_start_step(loaded.step);
    for _ in 0..second_epochs {
        split_loss = train_epoch_regression_with_options(
            &mut restored,
            &mut loader,
            &mut optimizer,
            &mut options,
        )
        .unwrap();
    }

    // Bit-exact: same weights, same final loss, same counters.
    assert_eq!(options.step, total_steps);
    assert_eq!(optimizer.step_count(), total_steps);
    assert_eq!(split_loss, reference_loss);
    for (param, reference) in restored.params().iter().zip(&reference_params) {
        assert_eq!(&param.data, reference, "param {}", param.name);
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn old_checkpoints_without_resume_section_still_load() {
    let model = Mlp::new(&[2, 8, 1], Activation::Tanh, &mut Rng::new(42)).unwrap();
    // Plain params checkpoint (the pre-resume format).
    let path = temp_path("old-params", "ckpt");
    save_params(&path, model.params()).unwrap();
    let mut restored = Mlp::new(&[2, 8, 1], Activation::Tanh, &mut Rng::new(1)).unwrap();
    let resume = load_params_with_resume(&path, restored.params_mut()).unwrap();
    assert!(resume.is_none());
    for (a, b) in model.params().iter().zip(restored.params()) {
        assert_eq!(a.data, b.data);
    }
    // Trailing garbage is still rejected.
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.extend_from_slice(b"junk");
    std::fs::write(&path, &bytes).unwrap();
    assert!(load_params(&path, restored.params_mut()).is_err());
    let _ = std::fs::remove_file(&path);

    // Plain model file, binary and JSON.
    let file = sample_model_file(&model);
    for ext in ["bin", "json"] {
        let path = temp_path("old-model", ext);
        mm_ai_train_engine::checkpoint::save_model_any(&path, &file).unwrap();
        let (loaded, resume) = load_model_any_with_resume(&path).unwrap();
        assert!(resume.is_none(), "{ext}");
        assert_eq!(loaded.sizes, file.sizes);
        let _ = std::fs::remove_file(&path);
    }
}

fn sample_model_file(model: &Mlp) -> ModelFile {
    ModelFile {
        sizes: model.sizes(),
        activation: model.activation(),
        classification: false,
        feature_names: vec!["a".to_string(), "b".to_string()],
        label_name: "y".to_string(),
        class_names: Vec::new(),
        output_names: vec!["y".to_string()],
        mean: vec![0.0, 0.0],
        std: vec![1.0, 1.0],
        target_mean: vec![0.0],
        target_std: vec![1.0],
        final_loss: 0.25,
        final_accuracy: None,
        params: model.params().to_vec(),
    }
}

#[test]
fn model_files_carry_resume_state_binary_and_json() {
    let mut loader = DataLoader::new(regression_dataset(), 6, true, 5).unwrap();
    let mut model = Mlp::new(&[2, 8, 1], Activation::Tanh, &mut Rng::new(42)).unwrap();
    let mut optimizer = AdamW::new(0.03);
    let mut options = TrainOptions::new(LrSchedule::cosine(40, 0.1).unwrap(), 0.03);
    for _ in 0..2 {
        train_epoch_regression_with_options(&mut model, &mut loader, &mut optimizer, &mut options)
            .unwrap();
    }
    let mut early = EarlyStopping::new(3, 0.0).unwrap();
    early.update(0.5);
    early.update(0.6);
    let resume = ResumeState {
        epoch: 2,
        step: options.step,
        base_lr: Some(0.03),
        schedule: Some(options.schedule),
        grad_clip: Some(1.0),
        // A state above 2^53 proves JSON does not lose u64 precision.
        rng_state: Some(mm_ai_train_engine::rng::RngState {
            state: 0xDEAD_BEEF_CAFE_F00D,
            spare_normal: Some(0.25),
        }),
        adamw: Some(optimizer.state()),
        early_stopping: Some(early),
    };
    let file = sample_model_file(&model);

    for ext in ["bin", "json"] {
        let path = temp_path("model-resume", ext);
        save_model_any_with_resume(&path, &file, &resume).unwrap();
        let (loaded, loaded_resume) = load_model_any_with_resume(&path).unwrap();
        assert_eq!(loaded_resume.as_ref(), Some(&resume), "{ext}");
        for (a, b) in file.params.iter().zip(&loaded.params) {
            assert_eq!(a.data, b.data, "{ext}");
        }
        // The plain loaders ignore the section.
        let plain = mm_ai_train_engine::checkpoint::load_model_any(&path).unwrap();
        assert_eq!(plain.sizes, file.sizes);
        let _ = std::fs::remove_file(&path);
    }

    // Binary-specific entry points agree.
    let path = temp_path("model-resume-direct", "bin");
    save_model_with_resume(&path, &file, &resume).unwrap();
    assert_eq!(load_model(&path).unwrap().sizes, file.sizes);
    let (_, loaded_resume) = load_model_with_resume(&path).unwrap();
    assert_eq!(loaded_resume.as_ref(), Some(&resume));
    let _ = std::fs::remove_file(&path);
    save_model(&path, &file).unwrap();
    assert!(load_model_with_resume(&path).unwrap().1.is_none());
    let _ = std::fs::remove_file(&path);

    // GGUF cannot carry resume state: a clear error, not a silent drop.
    let path = temp_path("model-resume", "gguf");
    let _ = std::fs::remove_file(&path);
    assert!(save_model_any_with_resume(&path, &file, &resume).is_err());
    assert!(!path.exists());
}

#[test]
fn adamw_state_restore_rejects_wrong_architecture() {
    let model = Mlp::new(&[2, 8, 1], Activation::Tanh, &mut Rng::new(42)).unwrap();
    let mut optimizer = AdamW::new(0.03);
    let mut params = model.params().to_vec();
    for param in &mut params {
        param.grad.iter_mut().for_each(|g| *g = 0.1);
    }
    optimizer.step(&mut params);
    let state = optimizer.state();
    assert_eq!(state.t, 1);

    let other = Mlp::new(&[2, 4, 1], Activation::Tanh, &mut Rng::new(42)).unwrap();
    let mut fresh = AdamW::new(0.03);
    assert!(fresh.restore_state(state.clone(), other.params()).is_err());
    assert_eq!(
        fresh.step_count(),
        0,
        "failed restore leaves optimizer untouched"
    );
    fresh.restore_state(state, model.params()).unwrap();
    assert_eq!(fresh.step_count(), 1);
}
