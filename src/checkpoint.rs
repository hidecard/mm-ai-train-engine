//! Checkpoint save/load in this engine's own binary format.
//!
//! Format v1 (all integers little-endian):
//!
//! ```text
//! magic        4 bytes   "MMP1"
//! version      u32       = 1
//! num_params   u32
//! per parameter:
//!   name_len   u32
//!   name       name_len bytes (UTF-8)
//!   ndim       u32
//!   dims       ndim * u32
//!   numel      u32       (must equal product of dims)
//!   data       numel * f32 (little-endian)
//! ```
//!
//! Loading validates the magic, version, every parameter name and shape
//! against the destination model, and rejects trailing bytes — a checkpoint
//! for a different architecture fails loudly instead of silently corrupting
//! weights.
//!
//! ## Resume state (optional trailing section)
//!
//! MLP checkpoints (both the MMP1 params format above and the MMT1/JSON
//! model files below) may carry an optional, versioned **resume section**
//! after the parameters: epoch + step counters, base learning rate,
//! schedule, gradient-clip cap, shuffle-RNG state, AdamW moments and
//! early-stopping state ([`ResumeState`]). Files without the section are
//! exactly the old format and load as before; files with it still load
//! through the plain loaders (which ignore the section), and the
//! `*_with_resume` loaders return it. GGUF export does not carry resume
//! state. See [`save_model_with_resume`]. GPT/llama text training
//! resumes from a separate MMTC checkpoint file instead
//! ([`save_gpt_train_checkpoint`] / [`save_llama_train_checkpoint`] /
//! [`load_text_train_checkpoint`]).

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use crate::error::{Error, Result};
use crate::nn::{Activation, Mlp, Param};
use crate::optim::AdamWState;
use crate::rng::{Rng, RngState};
use crate::schedule::{EarlyStopping, LrSchedule};

const MAGIC: &[u8; 4] = b"MMP1";
const VERSION: u32 = 1;

/// Save all parameters to `path`.
pub fn save_params(path: impl AsRef<Path>, params: &[Param]) -> Result<()> {
    let buf = params_buf(params);
    create_parent_dirs(path.as_ref())?;
    let mut file = File::create(path)?;
    file.write_all(&buf)?;
    Ok(())
}

/// Save all parameters plus a [`ResumeState`] section to `path`, so MLP
/// training can later continue exactly where it stopped. The file still
/// loads through plain [`load_params`] (which ignores the section).
pub fn save_params_with_resume(
    path: impl AsRef<Path>,
    params: &[Param],
    resume: &ResumeState,
) -> Result<()> {
    validate_resume(resume, params)?;
    let mut buf = params_buf(params);
    write_resume_section(&mut buf, resume, params);
    create_parent_dirs(path.as_ref())?;
    let mut file = File::create(path)?;
    file.write_all(&buf)?;
    Ok(())
}

fn params_buf(params: &[Param]) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&VERSION.to_le_bytes());
    buf.extend_from_slice(&(params.len() as u32).to_le_bytes());
    for param in params {
        let name = param.name.as_bytes();
        buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
        buf.extend_from_slice(name);
        buf.extend_from_slice(&(param.shape.len() as u32).to_le_bytes());
        for &dim in &param.shape {
            buf.extend_from_slice(&(dim as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(param.data.len() as u32).to_le_bytes());
        for &v in &param.data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    buf
}

pub(crate) fn create_parent_dirs(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

/// Load parameters from `path` into `params`, which must already have the
/// same names and shapes (e.g. a freshly built model of the same
/// architecture). Gradients are zeroed on load. A resume section, if
/// present, is validated and ignored; use [`load_params_with_resume`] to
/// get it back.
pub fn load_params(path: impl AsRef<Path>, params: &mut [Param]) -> Result<()> {
    load_params_inner(path, params).map(|_| ())
}

/// [`load_params`], also returning the checkpoint's [`ResumeState`]
/// (`None` for a plain/old checkpoint without a resume section).
pub fn load_params_with_resume(
    path: impl AsRef<Path>,
    params: &mut [Param],
) -> Result<Option<ResumeState>> {
    load_params_inner(path, params)
}

fn load_params_inner(path: impl AsRef<Path>, params: &mut [Param]) -> Result<Option<ResumeState>> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    let mut cursor = Cursor {
        bytes: &bytes,
        pos: 0,
    };

    let magic = cursor.take(4)?;
    if magic != MAGIC {
        return Err(Error::Checkpoint(format!(
            "bad magic {magic:?}, expected MMP1"
        )));
    }
    let version = cursor.u32()?;
    if version != VERSION {
        return Err(Error::Checkpoint(format!(
            "unsupported checkpoint version {version}"
        )));
    }
    let num_params = cursor.u32()? as usize;
    if num_params != params.len() {
        return Err(Error::Checkpoint(format!(
            "checkpoint has {num_params} params, model has {}",
            params.len()
        )));
    }
    for param in params.iter_mut() {
        let name_len = cursor.u32()? as usize;
        let name_bytes = cursor.take(name_len)?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| Error::Checkpoint("param name is not valid UTF-8".into()))?
            .to_owned();
        if name != param.name {
            return Err(Error::Checkpoint(format!(
                "param name mismatch: checkpoint has {name:?}, model expects {:?}",
                param.name
            )));
        }
        let ndim = cursor.u32()? as usize;
        let mut shape = Vec::with_capacity(cursor.capped_capacity(ndim, 4));
        for _ in 0..ndim {
            shape.push(cursor.u32()? as usize);
        }
        if shape != param.shape {
            return Err(Error::Checkpoint(format!(
                "param {name} shape mismatch: checkpoint {shape:?}, model {:?}",
                param.shape
            )));
        }
        let numel = cursor.u32()? as usize;
        if numel != param.data.len() {
            return Err(Error::Checkpoint(format!(
                "param {name} numel mismatch: checkpoint {numel}, model {}",
                param.data.len()
            )));
        }
        for slot in param.data.iter_mut() {
            *slot = cursor.f32()?;
        }
        param.zero_grad();
    }
    read_resume_section(&mut cursor, params)
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| Error::Checkpoint("checkpoint length overflow".into()))?;
        if end > self.bytes.len() {
            return Err(Error::Checkpoint(
                "unexpected end of checkpoint file".into(),
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    /// Capacity to reserve for a declared element `count` where each
    /// element occupies at least `min_bytes_each` bytes in the file.
    /// Declared counts come from the file: reserving `count` blindly
    /// lets a 20-byte file demand tens of gigabytes (allocation
    /// failure aborts the process). The read loop still errors on
    /// EOF for a count the file cannot back.
    fn capped_capacity(&self, count: usize, min_bytes_each: usize) -> usize {
        let remaining = self.bytes.len() - self.pos;
        count.min(remaining / min_bytes_each.max(1) + 1)
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn flag(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(Error::Checkpoint(format!(
                "invalid boolean byte {other} in checkpoint"
            ))),
        }
    }

    fn f64(&mut self) -> Result<f64> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_owned())
            .map_err(|_| Error::Checkpoint("invalid UTF-8 string in model file".into()))
    }

    fn string_list(&mut self) -> Result<Vec<String>> {
        let count = self.u32()? as usize;
        let mut out = Vec::with_capacity(self.capped_capacity(count, 4));
        for _ in 0..count {
            out.push(self.string()?);
        }
        Ok(out)
    }

    fn f32_list(&mut self) -> Result<Vec<f32>> {
        let count = self.u32()? as usize;
        let mut out = Vec::with_capacity(self.capped_capacity(count, 4));
        for _ in 0..count {
            out.push(self.f32()?);
        }
        Ok(out)
    }

    fn f32(&mut self) -> Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

// ---------------------------------------------------------- resume state
//
// Optional trailing section ("MMR1", version 1) appended after the
// parameters of an MMP1 params checkpoint or an MMT1 model file, and an
// optional "resume" object in the JSON model format. Layout (LE):
//   magic "MMR1", version u32, section_len u32 (bytes after this field),
//   epoch u64, step u64,
//   has_base_lr u8 [, base_lr f32],
//   has_schedule u8 [, tag u8 (0 constant, 1 cosine, 2 warmup-cosine,
//                      3 step) + that variant's fields],
//   has_grad_clip u8 [, grad_clip f32],
//   has_rng u8 [, state u64, has_spare u8 [, spare f32]],
//   has_early_stopping u8 [, patience u64, min_delta f64, best f64,
//                            wait u64, last_was_best u8],
//   has_adamw u8 [, lr/beta1/beta2/eps/weight_decay f32, t u64,
//                   num_params u32, per param: name string, numel u32,
//                   m numel*f32, v numel*f32].
// The section must end exactly at EOF; anything else is trailing garbage
// and rejected, as before. Old files simply have no section.

const RESUME_MAGIC: &[u8; 4] = b"MMR1";
const RESUME_VERSION: u32 = 1;

/// Everything needed to resume MLP training exactly where it stopped,
/// beyond the weights themselves.
///
/// Save it with [`save_params_with_resume`] / [`save_model_with_resume`]
/// (or the `*_any_with_resume` variants) and read it back with the
/// matching `load_*_with_resume`. To resume: rebuild the model and load
/// the weights, restore `adamw` into a fresh
/// [`AdamW`](crate::optim::AdamW) via `restore_state`, restore
/// `rng_state` into the [`DataLoader`](crate::data::DataLoader) via
/// `set_rng_state`, and continue with a
/// [`TrainOptions`](crate::train::TrainOptions) whose `schedule`,
/// `base_lr`, `grad_clip` and `step` come from here, starting at epoch
/// `epoch` (epochs already completed). With the same data order and
/// batch size, the resumed run then produces bit-identical updates to
/// an uninterrupted run.
///
/// Every field except the counters is optional: a checkpoint may carry
/// only what the saving code knew (e.g. epoch + optimizer, no schedule).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ResumeState {
    /// Epochs already completed when the checkpoint was saved.
    pub epoch: u64,
    /// Optimizer updates already taken (the schedule index of the next
    /// update). Normally equals `adamw.t` when AdamW state is present.
    pub step: u64,
    /// The run's base (peak) learning rate, before scheduling.
    pub base_lr: Option<f32>,
    /// The run's learning-rate schedule.
    pub schedule: Option<LrSchedule>,
    /// The run's gradient-clipping cap, if clipping was enabled.
    pub grad_clip: Option<f32>,
    /// Shuffle-RNG state of the training data loader.
    pub rng_state: Option<RngState>,
    /// AdamW hyper-parameters, step count and moment buffers.
    pub adamw: Option<AdamWState>,
    /// Early-stopping state (best validation loss, wait counter).
    pub early_stopping: Option<EarlyStopping>,
}

impl ResumeState {
    /// Resume state with only the counters set; fill in the rest as
    /// available.
    pub fn new(epoch: u64, step: u64) -> Self {
        Self {
            epoch,
            step,
            ..Self::default()
        }
    }
}

fn validate_resume(resume: &ResumeState, params: &[Param]) -> Result<()> {
    if let Some(schedule) = &resume.schedule {
        schedule.validate()?;
    }
    if let Some(base_lr) = resume.base_lr {
        if !base_lr.is_finite() || base_lr < 0.0 {
            return Err(Error::Checkpoint(format!(
                "resume base_lr must be finite and >= 0, got {base_lr}"
            )));
        }
    }
    if let Some(grad_clip) = resume.grad_clip {
        if !grad_clip.is_finite() || grad_clip <= 0.0 {
            return Err(Error::Checkpoint(format!(
                "resume grad_clip must be finite and > 0, got {grad_clip}"
            )));
        }
    }
    if let Some(rng) = &resume.rng_state {
        if let Some(spare) = rng.spare_normal {
            if !spare.is_finite() {
                return Err(Error::Checkpoint(
                    "resume rng spare_normal is not finite".into(),
                ));
            }
        }
    }
    if let Some(adamw) = &resume.adamw {
        // Reuse the optimizer's own validation against a scratch instance.
        let mut scratch = crate::optim::AdamW::new(0.0);
        scratch.restore_state(adamw.clone(), params)?;
    }
    Ok(())
}

fn write_resume_section(buf: &mut Vec<u8>, resume: &ResumeState, params: &[Param]) {
    let mut body: Vec<u8> = Vec::new();
    body.extend_from_slice(&resume.epoch.to_le_bytes());
    body.extend_from_slice(&resume.step.to_le_bytes());
    body.push(resume.base_lr.is_some() as u8);
    if let Some(base_lr) = resume.base_lr {
        body.extend_from_slice(&base_lr.to_le_bytes());
    }
    body.push(resume.schedule.is_some() as u8);
    if let Some(schedule) = &resume.schedule {
        write_schedule(&mut body, schedule);
    }
    body.push(resume.grad_clip.is_some() as u8);
    if let Some(grad_clip) = resume.grad_clip {
        body.extend_from_slice(&grad_clip.to_le_bytes());
    }
    body.push(resume.rng_state.is_some() as u8);
    if let Some(rng) = &resume.rng_state {
        body.extend_from_slice(&rng.state.to_le_bytes());
        body.push(rng.spare_normal.is_some() as u8);
        if let Some(spare) = rng.spare_normal {
            body.extend_from_slice(&spare.to_le_bytes());
        }
    }
    body.push(resume.early_stopping.is_some() as u8);
    if let Some(early) = &resume.early_stopping {
        body.extend_from_slice(&(early.patience() as u64).to_le_bytes());
        body.extend_from_slice(&early.min_delta().to_le_bytes());
        body.extend_from_slice(&early.best().to_le_bytes());
        body.extend_from_slice(&(early.wait() as u64).to_le_bytes());
        body.push(early.is_best() as u8);
    }
    body.push(resume.adamw.is_some() as u8);
    if let Some(adamw) = &resume.adamw {
        write_adamw(&mut body, adamw, params);
    }
    buf.extend_from_slice(RESUME_MAGIC);
    buf.extend_from_slice(&RESUME_VERSION.to_le_bytes());
    buf.extend_from_slice(&(body.len() as u32).to_le_bytes());
    buf.extend_from_slice(&body);
}

/// Schedule encoding shared by the MLP resume section and the text
/// training checkpoint: tag u8 (0 constant, 1 cosine,
/// 2 warmup-cosine, 3 step) + that variant's fields.
fn write_schedule(buf: &mut Vec<u8>, schedule: &LrSchedule) {
    match *schedule {
        LrSchedule::Constant => buf.push(0),
        LrSchedule::Cosine {
            total_steps,
            min_lr_ratio,
        } => {
            buf.push(1);
            buf.extend_from_slice(&total_steps.to_le_bytes());
            buf.extend_from_slice(&min_lr_ratio.to_le_bytes());
        }
        LrSchedule::WarmupCosine {
            warmup_steps,
            total_steps,
            min_lr_ratio,
        } => {
            buf.push(2);
            buf.extend_from_slice(&warmup_steps.to_le_bytes());
            buf.extend_from_slice(&total_steps.to_le_bytes());
            buf.extend_from_slice(&min_lr_ratio.to_le_bytes());
        }
        LrSchedule::Step {
            step_size,
            gamma,
            min_lr_ratio,
        } => {
            buf.push(3);
            buf.extend_from_slice(&step_size.to_le_bytes());
            buf.extend_from_slice(&gamma.to_le_bytes());
            buf.extend_from_slice(&min_lr_ratio.to_le_bytes());
        }
    }
}

fn read_schedule(cursor: &mut Cursor) -> Result<LrSchedule> {
    Ok(match cursor.u8()? {
        0 => LrSchedule::Constant,
        1 => LrSchedule::Cosine {
            total_steps: cursor.u64()?,
            min_lr_ratio: cursor.f32()?,
        },
        2 => LrSchedule::WarmupCosine {
            warmup_steps: cursor.u64()?,
            total_steps: cursor.u64()?,
            min_lr_ratio: cursor.f32()?,
        },
        3 => LrSchedule::Step {
            step_size: cursor.u64()?,
            gamma: cursor.f32()?,
            min_lr_ratio: cursor.f32()?,
        },
        other => {
            return Err(Error::Checkpoint(format!(
                "unknown schedule tag {other} in checkpoint"
            )))
        }
    })
}

/// AdamW encoding shared by the MLP resume section and the text
/// training checkpoint: lr/beta1/beta2/eps/weight_decay f32, t u64,
/// num_params u32 (0 for a never-stepped optimizer), then per param
/// name string, numel u32, m numel*f32, v numel*f32. Moment buffers
/// are stored with parameter names so a checkpoint can never be
/// silently applied to a different model.
fn write_adamw(buf: &mut Vec<u8>, adamw: &AdamWState, params: &[Param]) {
    for value in [
        adamw.lr,
        adamw.beta1,
        adamw.beta2,
        adamw.eps,
        adamw.weight_decay,
    ] {
        buf.extend_from_slice(&value.to_le_bytes());
    }
    buf.extend_from_slice(&adamw.t.to_le_bytes());
    if adamw.m.is_empty() {
        buf.extend_from_slice(&0u32.to_le_bytes());
    } else {
        buf.extend_from_slice(&(params.len() as u32).to_le_bytes());
        for (i, param) in params.iter().enumerate() {
            write_string(buf, &param.name);
            buf.extend_from_slice(&(param.numel() as u32).to_le_bytes());
            for &v in &adamw.m[i] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &adamw.v[i] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
}

fn read_adamw(cursor: &mut Cursor, params: &[Param]) -> Result<AdamWState> {
    let lr = cursor.f32()?;
    let beta1 = cursor.f32()?;
    let beta2 = cursor.f32()?;
    let eps = cursor.f32()?;
    let weight_decay = cursor.f32()?;
    let t = cursor.u64()?;
    let num_params = cursor.u32()? as usize;
    let (m, v) = if num_params == 0 {
        (Vec::new(), Vec::new())
    } else {
        if num_params != params.len() {
            return Err(Error::Checkpoint(format!(
                "checkpoint adamw state has {num_params} params, model has {}",
                params.len()
            )));
        }
        let mut m = Vec::with_capacity(num_params);
        let mut v = Vec::with_capacity(num_params);
        for param in params {
            let name = cursor.string()?;
            if name != param.name {
                return Err(Error::Checkpoint(format!(
                    "checkpoint adamw param name mismatch: checkpoint has {name:?}, \
                     model expects {:?}",
                    param.name
                )));
            }
            let numel = cursor.u32()? as usize;
            if numel != param.numel() {
                return Err(Error::Checkpoint(format!(
                    "checkpoint adamw param {name} numel mismatch: checkpoint {numel}, \
                     model {}",
                    param.numel()
                )));
            }
            let mut m_buf = Vec::with_capacity(numel);
            for _ in 0..numel {
                m_buf.push(cursor.f32()?);
            }
            let mut v_buf = Vec::with_capacity(numel);
            for _ in 0..numel {
                v_buf.push(cursor.f32()?);
            }
            m.push(m_buf);
            v.push(v_buf);
        }
        (m, v)
    };
    Ok(AdamWState {
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        t,
        m,
        v,
    })
}

/// Read the optional resume section at the cursor. `Ok(None)` at clean
/// EOF (an old/plain checkpoint); an error on any trailing garbage.
fn read_resume_section(cursor: &mut Cursor, params: &[Param]) -> Result<Option<ResumeState>> {
    if cursor.pos == cursor.bytes.len() {
        return Ok(None);
    }
    let magic = cursor.take(4)?;
    if magic != RESUME_MAGIC {
        return Err(Error::Checkpoint(format!(
            "{} trailing bytes after checkpoint (expected end of file or an MMR1 resume section)",
            cursor.bytes.len() - cursor.pos + 4
        )));
    }
    let version = cursor.u32()?;
    if version != RESUME_VERSION {
        return Err(Error::Checkpoint(format!(
            "unsupported resume section version {version}"
        )));
    }
    let section_len = cursor.u32()? as usize;
    let section_end = cursor
        .pos
        .checked_add(section_len)
        .ok_or_else(|| Error::Checkpoint("resume section length overflow".into()))?;
    if section_end != cursor.bytes.len() {
        return Err(Error::Checkpoint(format!(
            "resume section length {section_len} does not end at end of file"
        )));
    }
    let mut resume = ResumeState {
        epoch: cursor.u64()?,
        step: cursor.u64()?,
        ..ResumeState::default()
    };
    if cursor.flag()? {
        resume.base_lr = Some(cursor.f32()?);
    }
    if cursor.flag()? {
        resume.schedule = Some(read_schedule(cursor)?);
    }
    if cursor.flag()? {
        resume.grad_clip = Some(cursor.f32()?);
    }
    if cursor.flag()? {
        let state = cursor.u64()?;
        let spare_normal = if cursor.flag()? {
            Some(cursor.f32()?)
        } else {
            None
        };
        resume.rng_state = Some(RngState {
            state,
            spare_normal,
        });
    }
    if cursor.flag()? {
        let patience = cursor.u64()? as usize;
        let min_delta = cursor.f64()?;
        let best = cursor.f64()?;
        let wait = cursor.u64()? as usize;
        let last_was_best = cursor.flag()?;
        resume.early_stopping = Some(EarlyStopping::from_state(
            patience,
            min_delta,
            best,
            wait,
            last_was_best,
        )?);
    }
    if cursor.flag()? {
        resume.adamw = Some(read_adamw(cursor, params)?);
    }
    if cursor.pos != section_end {
        return Err(Error::Checkpoint(format!(
            "resume section has {} unparsed bytes",
            section_end - cursor.pos
        )));
    }
    validate_resume(&resume, params)?;
    Ok(Some(resume))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::{Activation, Mlp};
    use crate::rng::Rng;

    fn temp_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "mm-ai-train-engine-test-{}-{tag}.ckpt",
            std::process::id()
        ))
    }

    #[test]
    fn checkpoint_round_trip_restores_weights_exactly() {
        let path = temp_path("roundtrip");
        let original = Mlp::new(&[3, 8, 2], Activation::Relu, &mut Rng::new(17)).unwrap();
        save_params(&path, original.params()).unwrap();

        // Different seed => different weights, then load overwrites them.
        let mut restored = Mlp::new(&[3, 8, 2], Activation::Relu, &mut Rng::new(999)).unwrap();
        assert_ne!(original.params()[0].data, restored.params()[0].data);
        load_params(&path, restored.params_mut()).unwrap();
        for (a, b) in original.params().iter().zip(restored.params()) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.shape, b.shape);
            assert_eq!(a.data, b.data);
        }
        let inputs = [0.1, -0.2, 0.3, 1.0, 0.0, -1.0];
        assert_eq!(
            original.predict(&inputs, 2).unwrap(),
            restored.predict(&inputs, 2).unwrap()
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn checkpoint_rejects_wrong_architecture_and_garbage() {
        let path = temp_path("mismatch");
        let model = Mlp::new(&[3, 8, 2], Activation::Relu, &mut Rng::new(17)).unwrap();
        save_params(&path, model.params()).unwrap();
        let mut other = Mlp::new(&[3, 4, 2], Activation::Relu, &mut Rng::new(17)).unwrap();
        assert!(load_params(&path, other.params_mut()).is_err());
        let _ = std::fs::remove_file(&path);

        let garbage = temp_path("garbage");
        std::fs::write(&garbage, b"not a checkpoint").unwrap();
        let mut model2 = Mlp::new(&[3, 8, 2], Activation::Relu, &mut Rng::new(17)).unwrap();
        assert!(load_params(&garbage, model2.params_mut()).is_err());
        let _ = std::fs::remove_file(&garbage);
    }
}

// ---------------------------------------------------------- model file (CLI)
//
// The `mm-ai-train` tool saves a richer "model file" (magic "MMT1") that wraps
// the parameters with everything predict/inspect need: architecture,
// activation, task, feature names, label name, class names, feature
// standardization (mean/std), and final training metrics. Layout (LE):
//   magic "MMT1", version u32, classification u8, activation u8 (0/1/2),
//   sizes: u32 count + u32 each, feature_names: string list,
//   label_name: string, class_names: string list, output_names: string list,
//   mean: f32 list, std: f32 list, final_loss f64,
//   has_accuracy u8, final_accuracy f64 (0 if absent),
//   params: u32 count, then per param as in the MMP1 format above.

const MODEL_MAGIC: &[u8; 4] = b"MMT1";
const MODEL_VERSION: u32 = 1;

/// A trained model plus its metadata, as saved by the `mm-ai-train` CLI.
#[derive(Debug, Clone)]
pub struct ModelFile {
    pub sizes: Vec<usize>,
    pub activation: Activation,
    pub classification: bool,
    pub feature_names: Vec<String>,
    pub label_name: String,
    pub class_names: Vec<String>,
    /// User-defined regression output names (e.g. ["price"]); empty for
    /// classification, where `class_names` is the output specification.
    pub output_names: Vec<String>,
    /// Per-feature standardization mean (applied before the network).
    pub mean: Vec<f32>,
    /// Per-feature standardization std (never zero; 1.0 for constant features).
    pub std: Vec<f32>,
    /// Regression target standardization (empty for classification);
    /// predictions are un-standardized with these before display.
    pub target_mean: Vec<f32>,
    pub target_std: Vec<f32>,
    pub final_loss: f64,
    pub final_accuracy: Option<f64>,
    pub params: Vec<Param>,
}

impl ModelFile {
    pub fn param_count(&self) -> usize {
        self.params.iter().map(|p| p.numel()).sum()
    }

    /// Rebuild the MLP with these weights.
    pub fn to_mlp(&self) -> Result<Mlp> {
        let mut model = Mlp::new(&self.sizes, self.activation, &mut Rng::new(0))?;
        if model.params().len() != self.params.len() {
            return Err(Error::Checkpoint(format!(
                "model file has {} params, architecture {:?} needs {}",
                self.params.len(),
                self.sizes,
                model.params().len()
            )));
        }
        for (dst, src) in model.params_mut().iter_mut().zip(&self.params) {
            if dst.name != src.name || dst.shape != src.shape {
                return Err(Error::Checkpoint(format!(
                    "param mismatch: file has {} {:?}, architecture expects {} {:?}",
                    src.name, src.shape, dst.name, dst.shape
                )));
            }
            dst.data.copy_from_slice(&src.data);
            dst.zero_grad();
        }
        Ok(model)
    }

    /// Convert raw network outputs to display values: for regression,
    /// undo target standardization; classification logits pass through.
    pub fn display_outputs(&self, outputs: &[f32]) -> Vec<f32> {
        if self.classification || self.target_mean.len() != outputs.len() {
            return outputs.to_vec();
        }
        outputs
            .iter()
            .zip(&self.target_mean)
            .zip(&self.target_std)
            .map(|((v, m), s)| v * s + m)
            .collect()
    }

    /// Standardize one raw feature row with the stored mean/std.
    pub fn standardize(&self, row: &[f32]) -> Result<Vec<f32>> {
        if row.len() != self.mean.len() {
            return Err(Error::ShapeMismatch(format!(
                "expected {} features {:?}, got {} values",
                self.mean.len(),
                self.feature_names,
                row.len()
            )));
        }
        Ok(row
            .iter()
            .zip(&self.mean)
            .zip(&self.std)
            .map(|((x, m), s)| (x - m) / s)
            .collect())
    }
}

fn write_string(buf: &mut Vec<u8>, value: &str) {
    buf.extend_from_slice(&(value.len() as u32).to_le_bytes());
    buf.extend_from_slice(value.as_bytes());
}

fn write_string_list(buf: &mut Vec<u8>, values: &[String]) {
    buf.extend_from_slice(&(values.len() as u32).to_le_bytes());
    for value in values {
        write_string(buf, value);
    }
}

fn write_f32_list(buf: &mut Vec<u8>, values: &[f32]) {
    buf.extend_from_slice(&(values.len() as u32).to_le_bytes());
    for value in values {
        buf.extend_from_slice(&value.to_le_bytes());
    }
}

/// Save a [`ModelFile`] to `path`.
pub fn save_model(path: impl AsRef<Path>, model: &ModelFile) -> Result<()> {
    let buf = model_buf(model, None)?;
    create_parent_dirs(path.as_ref())?;
    let mut file = File::create(path)?;
    file.write_all(&buf)?;
    Ok(())
}

/// Save a [`ModelFile`] plus a [`ResumeState`] section to `path`. The
/// file still loads through plain [`load_model`] / [`load_model_any`]
/// (which ignore the section); [`load_model_with_resume`] returns it.
pub fn save_model_with_resume(
    path: impl AsRef<Path>,
    model: &ModelFile,
    resume: &ResumeState,
) -> Result<()> {
    let buf = model_buf(model, Some(resume))?;
    create_parent_dirs(path.as_ref())?;
    let mut file = File::create(path)?;
    file.write_all(&buf)?;
    Ok(())
}

fn model_buf(model: &ModelFile, resume: Option<&ResumeState>) -> Result<Vec<u8>> {
    if let Some(resume) = resume {
        validate_resume(resume, &model.params)?;
    }
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(MODEL_MAGIC);
    buf.extend_from_slice(&MODEL_VERSION.to_le_bytes());
    buf.push(model.classification as u8);
    buf.push(match model.activation {
        Activation::Relu => 0,
        Activation::Tanh => 1,
        Activation::Sigmoid => 2,
    });
    buf.extend_from_slice(&(model.sizes.len() as u32).to_le_bytes());
    for &size in &model.sizes {
        buf.extend_from_slice(&(size as u32).to_le_bytes());
    }
    write_string_list(&mut buf, &model.feature_names);
    write_string(&mut buf, &model.label_name);
    write_string_list(&mut buf, &model.class_names);
    write_string_list(&mut buf, &model.output_names);
    write_f32_list(&mut buf, &model.mean);
    write_f32_list(&mut buf, &model.std);
    write_f32_list(&mut buf, &model.target_mean);
    write_f32_list(&mut buf, &model.target_std);
    buf.extend_from_slice(&model.final_loss.to_le_bytes());
    buf.push(model.final_accuracy.is_some() as u8);
    buf.extend_from_slice(&model.final_accuracy.unwrap_or(0.0).to_le_bytes());
    buf.extend_from_slice(&(model.params.len() as u32).to_le_bytes());
    for param in &model.params {
        write_string(&mut buf, &param.name);
        buf.extend_from_slice(&(param.shape.len() as u32).to_le_bytes());
        for &dim in &param.shape {
            buf.extend_from_slice(&(dim as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(param.data.len() as u32).to_le_bytes());
        for &v in &param.data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    if let Some(resume) = resume {
        write_resume_section(&mut buf, resume, &model.params);
    }
    Ok(buf)
}

/// Load a [`ModelFile`] saved by [`save_model`]. A resume section, if
/// present, is validated and ignored.
pub fn load_model(path: impl AsRef<Path>) -> Result<ModelFile> {
    load_model_inner(path).map(|(model, _)| model)
}

/// [`load_model`], also returning the file's [`ResumeState`] (`None`
/// for a plain/old model file without a resume section).
pub fn load_model_with_resume(path: impl AsRef<Path>) -> Result<(ModelFile, Option<ResumeState>)> {
    load_model_inner(path)
}

fn load_model_inner(path: impl AsRef<Path>) -> Result<(ModelFile, Option<ResumeState>)> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    let mut cursor = Cursor {
        bytes: &bytes,
        pos: 0,
    };
    let magic = cursor.take(4)?;
    if magic != MODEL_MAGIC {
        return Err(Error::Checkpoint(format!(
            "bad magic {magic:?}, expected MMT1 model file"
        )));
    }
    let version = cursor.u32()?;
    if version != MODEL_VERSION {
        return Err(Error::Checkpoint(format!(
            "unsupported model file version {version}"
        )));
    }
    let classification = cursor.u8()? != 0;
    let activation = match cursor.u8()? {
        0 => Activation::Relu,
        1 => Activation::Tanh,
        2 => Activation::Sigmoid,
        other => {
            return Err(Error::Checkpoint(format!(
                "unknown activation code {other}"
            )))
        }
    };
    let num_sizes = cursor.u32()? as usize;
    let mut sizes = Vec::with_capacity(cursor.capped_capacity(num_sizes, 4));
    for _ in 0..num_sizes {
        sizes.push(cursor.u32()? as usize);
    }
    let feature_names = cursor.string_list()?;
    let label_name = cursor.string()?;
    let class_names = cursor.string_list()?;
    let output_names = cursor.string_list()?;
    let mean = cursor.f32_list()?;
    let std = cursor.f32_list()?;
    let target_mean = cursor.f32_list()?;
    let target_std = cursor.f32_list()?;
    let final_loss = cursor.f64()?;
    let has_accuracy = cursor.u8()? != 0;
    let accuracy_value = cursor.f64()?;
    let final_accuracy = if has_accuracy {
        Some(accuracy_value)
    } else {
        None
    };
    let num_params = cursor.u32()? as usize;
    let mut params = Vec::with_capacity(cursor.capped_capacity(num_params, 12));
    for _ in 0..num_params {
        let name = cursor.string()?;
        let ndim = cursor.u32()? as usize;
        let mut shape = Vec::with_capacity(cursor.capped_capacity(ndim, 4));
        for _ in 0..ndim {
            shape.push(cursor.u32()? as usize);
        }
        let numel = cursor.u32()? as usize;
        let mut data = Vec::with_capacity(cursor.capped_capacity(numel, 4));
        for _ in 0..numel {
            data.push(cursor.f32()?);
        }
        params.push(Param::new(name, shape, data)?);
    }
    let resume = read_resume_section(&mut cursor, &params)?;
    if mean.len() != feature_names.len() || std.len() != feature_names.len() {
        return Err(Error::Checkpoint(
            "standardization stats do not match feature names".into(),
        ));
    }
    Ok((
        ModelFile {
            sizes,
            activation,
            classification,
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
            params,
        },
        resume,
    ))
}

// ------------------------------------------------------- JSON model format
//
// The same ModelFile as human-readable JSON (weights + metadata), so a
// trained model can be inspected/edited/shared as text. `save_model_any` /
// `load_model_any` pick binary vs JSON by file extension (`.json` = JSON,
// anything else = binary MMT1); loading also sniffs a leading `{`.

use crate::formats::{object_field, parse_json_document, Json};

fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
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

fn json_string_list(values: &[String]) -> String {
    let items: Vec<String> = values.iter().map(|v| json_escape(v)).collect();
    format!("[{}]", items.join(", "))
}

fn json_f32_list(values: &[f32]) -> String {
    let items: Vec<String> = values.iter().map(|v| format!("{v:?}")).collect();
    format!("[{}]", items.join(", "))
}

/// Save a [`ModelFile`] as human-readable JSON.
pub fn save_model_json(path: impl AsRef<Path>, model: &ModelFile) -> Result<()> {
    let out = model_json_string(model, None)?;
    create_parent_dirs(path.as_ref())?;
    std::fs::write(path, out)?;
    Ok(())
}

/// Save a [`ModelFile`] as JSON with an embedded `"resume"` object
/// (see [`ResumeState`]). Plain JSON loaders ignore the object.
pub fn save_model_json_with_resume(
    path: impl AsRef<Path>,
    model: &ModelFile,
    resume: &ResumeState,
) -> Result<()> {
    let out = model_json_string(model, Some(resume))?;
    create_parent_dirs(path.as_ref())?;
    std::fs::write(path, out)?;
    Ok(())
}

/// Serialize a [`ModelFile`] to the human-readable model JSON string
/// (the same document [`save_model_json`] writes), for callers that
/// need the JSON in memory — e.g. the FFI tune reply's `model_json`.
pub fn model_to_json_string(model: &ModelFile) -> Result<String> {
    model_json_string(model, None)
}

fn model_json_string(model: &ModelFile, resume: Option<&ResumeState>) -> Result<String> {
    if let Some(resume) = resume {
        validate_resume(resume, &model.params)?;
    }
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"format\": \"mm-ai-train-engine-model\",\n");
    out.push_str("  \"version\": 1,\n");
    out.push_str(&format!(
        "  \"task\": {},\n",
        json_escape(if model.classification {
            "classification"
        } else {
            "regression"
        })
    ));
    out.push_str(&format!(
        "  \"activation\": {},\n",
        json_escape(model.activation.name())
    ));
    out.push_str(&format!(
        "  \"sizes\": [{}],\n",
        model
            .sizes
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    out.push_str(&format!(
        "  \"feature_names\": {},\n",
        json_string_list(&model.feature_names)
    ));
    out.push_str(&format!(
        "  \"label_name\": {},\n",
        json_escape(&model.label_name)
    ));
    out.push_str(&format!(
        "  \"class_names\": {},\n",
        json_string_list(&model.class_names)
    ));
    out.push_str(&format!(
        "  \"output_names\": {},\n",
        json_string_list(&model.output_names)
    ));
    out.push_str(&format!(
        "  \"standardization\": {{\"mean\": {}, \"std\": {}}},\n",
        json_f32_list(&model.mean),
        json_f32_list(&model.std)
    ));
    out.push_str(&format!(
        "  \"target_standardization\": {{\"mean\": {}, \"std\": {}}},\n",
        json_f32_list(&model.target_mean),
        json_f32_list(&model.target_std)
    ));
    out.push_str(&format!("  \"final_loss\": {:?},\n", model.final_loss));
    match model.final_accuracy {
        Some(acc) => out.push_str(&format!("  \"final_accuracy\": {acc:?},\n")),
        None => out.push_str("  \"final_accuracy\": null,\n"),
    }
    if let Some(resume) = resume {
        out.push_str(&format!(
            "  \"resume\": {},\n",
            resume_json_string(resume, &model.params)
        ));
    }
    out.push_str("  \"params\": [\n");
    for (i, param) in model.params.iter().enumerate() {
        out.push_str(&format!(
            "    {{\"name\": {}, \"shape\": [{}], \"data\": {}}}{}\n",
            json_escape(&param.name),
            param
                .shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", "),
            json_f32_list(&param.data),
            if i + 1 < model.params.len() { "," } else { "" }
        ));
    }
    out.push_str("  ]\n}\n");
    Ok(out)
}

fn json_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Checkpoint(msg.into()))
}

fn json_get<'a>(obj: &'a [(String, Json)], name: &str) -> Result<&'a Json> {
    object_field(obj, name)
        .ok_or_else(|| Error::Checkpoint(format!("model json: missing field {name:?}")))
}

fn json_as_str(value: &Json, field: &str) -> Result<String> {
    match value {
        Json::Str(s) => Ok(s.clone()),
        _ => json_err(format!("model json: field {field:?} must be a string")),
    }
}

fn json_as_string_list(value: &Json, field: &str) -> Result<Vec<String>> {
    match value {
        Json::Arr(items) => items.iter().map(|v| json_as_str(v, field)).collect(),
        _ => json_err(format!(
            "model json: field {field:?} must be an array of strings"
        )),
    }
}

fn json_as_f32_list(value: &Json, field: &str) -> Result<Vec<f32>> {
    match value {
        Json::Arr(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Json::Num(n) => out.push(*n as f32),
                    _ => {
                        return json_err(format!(
                            "model json: field {field:?} must contain only numbers"
                        ))
                    }
                }
            }
            Ok(out)
        }
        _ => json_err(format!(
            "model json: field {field:?} must be an array of numbers"
        )),
    }
}

fn json_as_usize_list(value: &Json, field: &str) -> Result<Vec<usize>> {
    match value {
        Json::Arr(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Json::Num(n) if *n >= 0.0 && n.fract() == 0.0 && *n <= u32::MAX as f64 => {
                        out.push(*n as usize)
                    }
                    _ => {
                        return json_err(format!(
                            "model json: field {field:?} must contain non-negative integers"
                        ))
                    }
                }
            }
            Ok(out)
        }
        _ => json_err(format!(
            "model json: field {field:?} must be an array of integers"
        )),
    }
}

/// Load a [`ModelFile`] from JSON written by [`save_model_json`].
/// An embedded `"resume"` object, if present, is validated and ignored.
pub fn load_model_json(path: impl AsRef<Path>) -> Result<ModelFile> {
    let text = std::fs::read_to_string(path)?;
    parse_model_json(&text)
}

/// [`load_model_json`], also returning the embedded [`ResumeState`]
/// (`None` when the JSON has no `"resume"` object).
pub fn load_model_json_with_resume(
    path: impl AsRef<Path>,
) -> Result<(ModelFile, Option<ResumeState>)> {
    let text = std::fs::read_to_string(path)?;
    parse_model_json_with_resume(&text)
}

/// Parse a [`ModelFile`] from a JSON string (same format as
/// [`save_model_json`]). Used by the FFI layer, where the model arrives
/// as a string rather than a file.
pub fn parse_model_json(text: &str) -> Result<ModelFile> {
    parse_model_json_with_resume(text).map(|(model, _)| model)
}

/// [`parse_model_json`], also returning the embedded [`ResumeState`].
pub fn parse_model_json_with_resume(text: &str) -> Result<(ModelFile, Option<ResumeState>)> {
    let value = parse_json_document(text)?;
    let obj = match &value {
        Json::Obj(entries) => entries,
        _ => return json_err("model json: top level must be an object"),
    };
    let format = json_as_str(json_get(obj, "format")?, "format")?;
    if format != "mm-ai-train-engine-model" {
        return json_err(format!("model json: unknown format {format:?}"));
    }
    let task = json_as_str(json_get(obj, "task")?, "task")?;
    let classification = match task.as_str() {
        "classification" => true,
        "regression" => false,
        other => return json_err(format!("model json: unknown task {other:?}")),
    };
    let activation_name = json_as_str(json_get(obj, "activation")?, "activation")?;
    let activation = Activation::from_name(&activation_name).ok_or_else(|| {
        Error::Checkpoint(format!(
            "model json: unknown activation {activation_name:?}"
        ))
    })?;
    let sizes = json_as_usize_list(json_get(obj, "sizes")?, "sizes")?;
    let feature_names = json_as_string_list(json_get(obj, "feature_names")?, "feature_names")?;
    let label_name = json_as_str(json_get(obj, "label_name")?, "label_name")?;
    let class_names = json_as_string_list(json_get(obj, "class_names")?, "class_names")?;
    let output_names = json_as_string_list(json_get(obj, "output_names")?, "output_names")?;
    let standardization = match json_get(obj, "standardization")? {
        Json::Obj(entries) => entries,
        _ => return json_err("model json: standardization must be an object"),
    };
    let mean = json_as_f32_list(json_get(standardization, "mean")?, "mean")?;
    let std = json_as_f32_list(json_get(standardization, "std")?, "std")?;
    let target_standardization = match json_get(obj, "target_standardization")? {
        Json::Obj(entries) => entries,
        _ => return json_err("model json: target_standardization must be an object"),
    };
    let target_mean = json_as_f32_list(json_get(target_standardization, "mean")?, "mean")?;
    let target_std = json_as_f32_list(json_get(target_standardization, "std")?, "std")?;
    let final_loss = match json_get(obj, "final_loss")? {
        Json::Num(n) => *n,
        _ => return json_err("model json: final_loss must be a number"),
    };
    let final_accuracy = match json_get(obj, "final_accuracy")? {
        Json::Num(n) => Some(*n),
        Json::Null => None,
        _ => return json_err("model json: final_accuracy must be a number or null"),
    };
    let param_items = match json_get(obj, "params")? {
        Json::Arr(items) => items,
        _ => return json_err("model json: params must be an array"),
    };
    let mut params = Vec::with_capacity(param_items.len());
    for item in param_items {
        let entry = match item {
            Json::Obj(entries) => entries,
            _ => return json_err("model json: each param must be an object"),
        };
        let name = json_as_str(json_get(entry, "name")?, "name")?;
        let shape = json_as_usize_list(json_get(entry, "shape")?, "shape")?;
        let data = json_as_f32_list(json_get(entry, "data")?, "data")?;
        params.push(Param::new(name, shape, data)?);
    }
    if mean.len() != feature_names.len() || std.len() != feature_names.len() {
        return json_err("model json: standardization stats do not match feature names");
    }
    let resume = match object_field(obj, "resume") {
        Some(value) => Some(parse_resume_json(value, &params)?),
        None => None,
    };
    Ok((
        ModelFile {
            sizes,
            activation,
            classification,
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
            params,
        },
        resume,
    ))
}

// Resume state as a JSON object. u64 counters are stored as strings:
// JSON numbers here parse as f64, which cannot represent every u64
// (an RNG state especially) exactly.

fn resume_json_string(resume: &ResumeState, params: &[Param]) -> String {
    let mut fields: Vec<String> = vec![
        format!("\"epoch\": \"{}\"", resume.epoch),
        format!("\"step\": \"{}\"", resume.step),
    ];
    if let Some(base_lr) = resume.base_lr {
        fields.push(format!("\"base_lr\": {base_lr:?}"));
    }
    if let Some(schedule) = &resume.schedule {
        let schedule = match *schedule {
            LrSchedule::Constant => "{\"kind\": \"constant\"}".to_string(),
            LrSchedule::Cosine {
                total_steps,
                min_lr_ratio,
            } => format!(
                "{{\"kind\": \"cosine\", \"total_steps\": \"{total_steps}\", \
                 \"min_lr_ratio\": {min_lr_ratio:?}}}"
            ),
            LrSchedule::WarmupCosine {
                warmup_steps,
                total_steps,
                min_lr_ratio,
            } => format!(
                "{{\"kind\": \"warmup-cosine\", \"warmup_steps\": \"{warmup_steps}\", \
                 \"total_steps\": \"{total_steps}\", \"min_lr_ratio\": {min_lr_ratio:?}}}"
            ),
            LrSchedule::Step {
                step_size,
                gamma,
                min_lr_ratio,
            } => format!(
                "{{\"kind\": \"step\", \"step_size\": \"{step_size}\", \
                 \"gamma\": {gamma:?}, \"min_lr_ratio\": {min_lr_ratio:?}}}"
            ),
        };
        fields.push(format!("\"schedule\": {schedule}"));
    }
    if let Some(grad_clip) = resume.grad_clip {
        fields.push(format!("\"grad_clip\": {grad_clip:?}"));
    }
    if let Some(rng) = &resume.rng_state {
        let spare = match rng.spare_normal {
            Some(spare) => format!("{spare:?}"),
            None => "null".to_string(),
        };
        fields.push(format!(
            "\"rng_state\": {{\"state\": \"{}\", \"spare_normal\": {spare}}}",
            rng.state
        ));
    }
    if let Some(early) = &resume.early_stopping {
        // best is +inf before the first evaluation; JSON has no infinity.
        let best = if early.best().is_finite() {
            format!("{:?}", early.best())
        } else {
            "null".to_string()
        };
        fields.push(format!(
            "\"early_stopping\": {{\"patience\": \"{}\", \"min_delta\": {:?}, \
             \"best\": {best}, \"wait\": \"{}\", \"last_was_best\": {}}}",
            early.patience(),
            early.min_delta(),
            early.wait(),
            early.is_best()
        ));
    }
    if let Some(adamw) = &resume.adamw {
        let mut adamw_fields = vec![
            format!("\"lr\": {:?}", adamw.lr),
            format!("\"beta1\": {:?}", adamw.beta1),
            format!("\"beta2\": {:?}", adamw.beta2),
            format!("\"eps\": {:?}", adamw.eps),
            format!("\"weight_decay\": {:?}", adamw.weight_decay),
            format!("\"t\": \"{}\"", adamw.t),
        ];
        if !adamw.m.is_empty() {
            let buffers: Vec<String> = params
                .iter()
                .enumerate()
                .map(|(i, param)| {
                    format!(
                        "{{\"name\": {}, \"m\": {}, \"v\": {}}}",
                        json_escape(&param.name),
                        json_f32_list(&adamw.m[i]),
                        json_f32_list(&adamw.v[i])
                    )
                })
                .collect();
            adamw_fields.push(format!("\"params\": [{}]", buffers.join(", ")));
        }
        fields.push(format!("\"adamw\": {{{}}}", adamw_fields.join(", ")));
    }
    format!("{{{}}}", fields.join(", "))
}

fn json_as_u64(value: &Json, field: &str) -> Result<u64> {
    match value {
        // Written as a string (see above); a plain non-negative integer
        // is also accepted for hand-written files.
        Json::Str(s) => s
            .parse::<u64>()
            .map_err(|_| Error::Checkpoint(format!("model json: field {field:?} is not a u64"))),
        Json::Num(n) if *n >= 0.0 && n.fract() == 0.0 && *n <= u64::MAX as f64 => Ok(*n as u64),
        _ => json_err(format!("model json: field {field:?} must be a u64 string")),
    }
}

fn json_as_f32(value: &Json, field: &str) -> Result<f32> {
    match value {
        Json::Num(n) => Ok(*n as f32),
        _ => json_err(format!("model json: field {field:?} must be a number")),
    }
}

fn json_as_obj<'a>(value: &'a Json, field: &str) -> Result<&'a [(String, Json)]> {
    match value {
        Json::Obj(entries) => Ok(entries),
        _ => json_err(format!("model json: field {field:?} must be an object")),
    }
}

fn parse_resume_json(value: &Json, params: &[Param]) -> Result<ResumeState> {
    let obj = json_as_obj(value, "resume")?;
    let mut resume = ResumeState {
        epoch: json_as_u64(json_get(obj, "epoch")?, "epoch")?,
        step: json_as_u64(json_get(obj, "step")?, "step")?,
        ..ResumeState::default()
    };
    if let Some(value) = object_field(obj, "base_lr") {
        resume.base_lr = Some(json_as_f32(value, "base_lr")?);
    }
    if let Some(value) = object_field(obj, "schedule") {
        let schedule = json_as_obj(value, "schedule")?;
        let kind = json_as_str(json_get(schedule, "kind")?, "kind")?;
        resume.schedule = Some(match kind.as_str() {
            "constant" => LrSchedule::Constant,
            "cosine" => LrSchedule::Cosine {
                total_steps: json_as_u64(json_get(schedule, "total_steps")?, "total_steps")?,
                min_lr_ratio: json_as_f32(json_get(schedule, "min_lr_ratio")?, "min_lr_ratio")?,
            },
            "warmup-cosine" => LrSchedule::WarmupCosine {
                warmup_steps: json_as_u64(json_get(schedule, "warmup_steps")?, "warmup_steps")?,
                total_steps: json_as_u64(json_get(schedule, "total_steps")?, "total_steps")?,
                min_lr_ratio: json_as_f32(json_get(schedule, "min_lr_ratio")?, "min_lr_ratio")?,
            },
            "step" => LrSchedule::Step {
                step_size: json_as_u64(json_get(schedule, "step_size")?, "step_size")?,
                gamma: json_as_f32(json_get(schedule, "gamma")?, "gamma")?,
                min_lr_ratio: json_as_f32(json_get(schedule, "min_lr_ratio")?, "min_lr_ratio")?,
            },
            other => {
                return json_err(format!(
                    "model json: unknown schedule kind {other:?} in resume state"
                ))
            }
        });
    }
    if let Some(value) = object_field(obj, "grad_clip") {
        resume.grad_clip = Some(json_as_f32(value, "grad_clip")?);
    }
    if let Some(value) = object_field(obj, "rng_state") {
        let rng = json_as_obj(value, "rng_state")?;
        let spare_normal = match json_get(rng, "spare_normal")? {
            Json::Null => None,
            value => Some(json_as_f32(value, "spare_normal")?),
        };
        resume.rng_state = Some(RngState {
            state: json_as_u64(json_get(rng, "state")?, "state")?,
            spare_normal,
        });
    }
    if let Some(value) = object_field(obj, "early_stopping") {
        let early = json_as_obj(value, "early_stopping")?;
        let best = match json_get(early, "best")? {
            Json::Null => f64::INFINITY,
            Json::Num(n) => *n,
            _ => return json_err("model json: field \"best\" must be a number or null"),
        };
        let last_was_best = match json_get(early, "last_was_best")? {
            Json::Bool(b) => *b,
            _ => return json_err("model json: field \"last_was_best\" must be a boolean"),
        };
        resume.early_stopping = Some(EarlyStopping::from_state(
            json_as_u64(json_get(early, "patience")?, "patience")? as usize,
            match json_get(early, "min_delta")? {
                Json::Num(n) => *n,
                _ => return json_err("model json: field \"min_delta\" must be a number"),
            },
            best,
            json_as_u64(json_get(early, "wait")?, "wait")? as usize,
            last_was_best,
        )?);
    }
    if let Some(value) = object_field(obj, "adamw") {
        let adamw = json_as_obj(value, "adamw")?;
        let (m, v) = match object_field(adamw, "params") {
            None => (Vec::new(), Vec::new()),
            Some(Json::Arr(items)) => {
                if items.len() != params.len() {
                    return json_err(format!(
                        "model json: resume adamw state has {} params, model has {}",
                        items.len(),
                        params.len()
                    ));
                }
                let mut m = Vec::with_capacity(items.len());
                let mut v = Vec::with_capacity(items.len());
                for (item, param) in items.iter().zip(params) {
                    let entry = json_as_obj(item, "adamw.params")?;
                    let name = json_as_str(json_get(entry, "name")?, "name")?;
                    if name != param.name {
                        return json_err(format!(
                            "model json: resume adamw param name mismatch: file has \
                             {name:?}, model expects {:?}",
                            param.name
                        ));
                    }
                    let m_buf = json_as_f32_list(json_get(entry, "m")?, "m")?;
                    let v_buf = json_as_f32_list(json_get(entry, "v")?, "v")?;
                    if m_buf.len() != param.numel() || v_buf.len() != param.numel() {
                        return json_err(format!(
                            "model json: resume adamw param {name} buffer length does \
                             not match model numel {}",
                            param.numel()
                        ));
                    }
                    m.push(m_buf);
                    v.push(v_buf);
                }
                (m, v)
            }
            Some(_) => return json_err("model json: field \"params\" must be an array"),
        };
        resume.adamw = Some(AdamWState {
            lr: json_as_f32(json_get(adamw, "lr")?, "lr")?,
            beta1: json_as_f32(json_get(adamw, "beta1")?, "beta1")?,
            beta2: json_as_f32(json_get(adamw, "beta2")?, "beta2")?,
            eps: json_as_f32(json_get(adamw, "eps")?, "eps")?,
            weight_decay: json_as_f32(json_get(adamw, "weight_decay")?, "weight_decay")?,
            t: json_as_u64(json_get(adamw, "t")?, "t")?,
            m,
            v,
        });
    }
    validate_resume(&resume, params)?;
    Ok(resume)
}

fn has_extension(path: &Path, ext: &str) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

/// Save a model choosing format by extension: `.json` writes human-readable
/// JSON, `.gguf` writes a GGUF v3 container, anything else writes the
/// binary MMT1 format. Parent directories are created if needed.
pub fn save_model_any(path: impl AsRef<Path>, model: &ModelFile) -> Result<()> {
    let path = path.as_ref();
    if has_extension(path, "gguf") {
        crate::gguf::save_mlp_gguf(path, model)
    } else if has_extension(path, "json") {
        save_model_json(path, model)
    } else {
        save_model(path, model)
    }
}

/// [`save_model_any`] with a [`ResumeState`]: binary and JSON model
/// files embed it; GGUF cannot carry it and is an error (save the
/// resume checkpoint as `.bin`/`.json`, export GGUF separately).
pub fn save_model_any_with_resume(
    path: impl AsRef<Path>,
    model: &ModelFile,
    resume: &ResumeState,
) -> Result<()> {
    let path = path.as_ref();
    if has_extension(path, "gguf") {
        return Err(Error::Checkpoint(
            "resume state cannot be stored in a GGUF file; save the resume              checkpoint as binary or JSON and export GGUF separately"
                .into(),
        ));
    }
    if has_extension(path, "json") {
        save_model_json_with_resume(path, model, resume)
    } else {
        save_model_with_resume(path, model, resume)
    }
}

/// Load a model saved by [`save_model_any`]: JSON if the extension is
/// `.json` or the content starts with `{`, binary otherwise.
pub fn load_model_any(path: impl AsRef<Path>) -> Result<ModelFile> {
    load_model_any_with_resume(path).map(|(model, _)| model)
}

/// [`load_model_any`], also returning the file's [`ResumeState`]
/// (`None` for plain/old files and for GGUF, which never carries one).
pub fn load_model_any_with_resume(
    path: impl AsRef<Path>,
) -> Result<(ModelFile, Option<ResumeState>)> {
    let path = path.as_ref();
    let is_json_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if is_json_ext {
        return load_model_json_with_resume(path);
    }
    let bytes = std::fs::read(path)?;
    if crate::gguf::is_gguf(&bytes) {
        return Ok((
            crate::gguf::mlp_from_gguf(&crate::gguf::parse_gguf_bytes(&bytes)?)?,
            None,
        ));
    }
    if bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        return load_model_json_with_resume(path);
    }
    load_model_with_resume(path)
}

// ------------------------------------------------------- text model file
//
// Tiny GPT + its byte-BPE tokenizer in one self-contained file.
// Binary magic "MMG1", version 1 (little-endian):
//   config: vocab_size, context, d_model, n_layer, n_head (u32 each)
//   merges: u32 count, then (u32, u32) pairs in rank order
//   final_loss f64, train_tokens u32
//   params: u32 count, then per param as in the MMT1 format above.
// JSON twin: {"format": "mm-ai-train-engine-text-model", ...} with the
// same fields; `.json` extension selects JSON, anything else binary.

use crate::gpt::{validate_order, Gpt, GptConfig, GptTrainOptions, TextTrainState};
use crate::tokenizer::Tokenizer;

const TEXT_MODEL_MAGIC: &[u8; 4] = b"MMG1";
const TEXT_MODEL_VERSION: u32 = 1;

/// A trained tiny GPT plus its tokenizer and training metadata.
#[derive(Debug, Clone)]
pub struct TextModelFile {
    pub config: GptConfig,
    /// Byte-BPE merges in rank order (the whole tokenizer).
    pub merges: Vec<(usize, usize)>,
    pub final_loss: f64,
    /// Number of training tokens the model was trained on.
    pub train_tokens: usize,
    pub params: Vec<Param>,
}

impl TextModelFile {
    pub fn param_count(&self) -> usize {
        self.params.iter().map(|p| p.numel()).sum()
    }

    pub fn tokenizer(&self) -> Result<Tokenizer> {
        let tok = Tokenizer::from_merges(self.merges.clone())?;
        if tok.vocab_size() != self.config.vocab_size {
            return Err(Error::Checkpoint(format!(
                "tokenizer vocab {} does not match model vocab {}",
                tok.vocab_size(),
                self.config.vocab_size
            )));
        }
        Ok(tok)
    }

    /// Whether this is a tied-embedding model (no `head.weight`
    /// param; the output head reuses `tok_emb`). The param list is
    /// the record, so binary/JSON/GGUF round-trips preserve it
    /// without a format change.
    pub fn tied_embeddings(&self) -> bool {
        !self.params.iter().any(|p| p.name == "head.weight")
    }

    pub fn to_gpt(&self) -> Result<Gpt> {
        Gpt::from_params_with_tied_embeddings(
            self.config,
            self.params.clone(),
            self.tied_embeddings(),
        )
    }
}

fn write_params(buf: &mut Vec<u8>, params: &[Param]) {
    buf.extend_from_slice(&(params.len() as u32).to_le_bytes());
    for param in params {
        write_string(buf, &param.name);
        buf.extend_from_slice(&(param.shape.len() as u32).to_le_bytes());
        for &dim in &param.shape {
            buf.extend_from_slice(&(dim as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(param.data.len() as u32).to_le_bytes());
        for &v in &param.data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
}

fn read_params(cursor: &mut Cursor) -> Result<Vec<Param>> {
    let num_params = cursor.u32()? as usize;
    let mut params = Vec::with_capacity(cursor.capped_capacity(num_params, 12));
    for _ in 0..num_params {
        let name = cursor.string()?;
        let ndim = cursor.u32()? as usize;
        let mut shape = Vec::with_capacity(cursor.capped_capacity(ndim, 4));
        for _ in 0..ndim {
            shape.push(cursor.u32()? as usize);
        }
        let numel = cursor.u32()? as usize;
        let mut data = Vec::with_capacity(cursor.capped_capacity(numel, 4));
        for _ in 0..numel {
            data.push(cursor.f32()?);
        }
        params.push(Param::new(name, shape, data)?);
    }
    Ok(params)
}

/// Save a [`TextModelFile`] in the binary MMG1 format.
pub fn save_text_model(path: impl AsRef<Path>, model: &TextModelFile) -> Result<()> {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(TEXT_MODEL_MAGIC);
    buf.extend_from_slice(&TEXT_MODEL_VERSION.to_le_bytes());
    for value in [
        model.config.vocab_size,
        model.config.context,
        model.config.d_model,
        model.config.n_layer,
        model.config.n_head,
    ] {
        buf.extend_from_slice(&(value as u32).to_le_bytes());
    }
    buf.extend_from_slice(&(model.merges.len() as u32).to_le_bytes());
    for &(a, b) in &model.merges {
        buf.extend_from_slice(&(a as u32).to_le_bytes());
        buf.extend_from_slice(&(b as u32).to_le_bytes());
    }
    buf.extend_from_slice(&model.final_loss.to_le_bytes());
    buf.extend_from_slice(&(model.train_tokens as u32).to_le_bytes());
    write_params(&mut buf, &model.params);
    create_parent_dirs(path.as_ref())?;
    let mut file = File::create(path)?;
    file.write_all(&buf)?;
    Ok(())
}

/// Load a [`TextModelFile`] saved by [`save_text_model`].
pub fn load_text_model(path: impl AsRef<Path>) -> Result<TextModelFile> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    let mut cursor = Cursor {
        bytes: &bytes,
        pos: 0,
    };
    let magic = cursor.take(4)?;
    if magic != TEXT_MODEL_MAGIC {
        return Err(Error::Checkpoint(format!(
            "bad magic {magic:?}, expected MMG1 text model file"
        )));
    }
    let version = cursor.u32()?;
    if version != TEXT_MODEL_VERSION {
        return Err(Error::Checkpoint(format!(
            "unsupported text model file version {version}"
        )));
    }
    let config = GptConfig {
        vocab_size: cursor.u32()? as usize,
        context: cursor.u32()? as usize,
        d_model: cursor.u32()? as usize,
        n_layer: cursor.u32()? as usize,
        n_head: cursor.u32()? as usize,
    };
    config.validate()?;
    let num_merges = cursor.u32()? as usize;
    let mut merges = Vec::with_capacity(cursor.capped_capacity(num_merges, 8));
    for _ in 0..num_merges {
        merges.push((cursor.u32()? as usize, cursor.u32()? as usize));
    }
    let final_loss = cursor.f64()?;
    let train_tokens = cursor.u32()? as usize;
    let params = read_params(&mut cursor)?;
    if cursor.pos != bytes.len() {
        return Err(Error::Checkpoint(format!(
            "{} trailing bytes after text model file",
            bytes.len() - cursor.pos
        )));
    }
    let model = TextModelFile {
        config,
        merges,
        final_loss,
        train_tokens,
        params,
    };
    // Validate tokenizer + architecture agree with the stored params.
    model.tokenizer()?;
    model.to_gpt()?;
    Ok(model)
}

/// Save a [`TextModelFile`] as human-readable JSON.
pub fn save_text_model_json(path: impl AsRef<Path>, model: &TextModelFile) -> Result<()> {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"format\": \"mm-ai-train-engine-text-model\",\n");
    out.push_str("  \"version\": 1,\n");
    out.push_str("  \"task\": \"text-generation\",\n");
    out.push_str(&format!(
        "  \"config\": {{\"vocab_size\": {}, \"context\": {}, \"d_model\": {}, \"n_layer\": {}, \"n_head\": {}}},\n",
        model.config.vocab_size,
        model.config.context,
        model.config.d_model,
        model.config.n_layer,
        model.config.n_head
    ));
    let merges: Vec<String> = model
        .merges
        .iter()
        .map(|(a, b)| format!("[{a}, {b}]"))
        .collect();
    out.push_str(&format!("  \"merges\": [{}],\n", merges.join(", ")));
    out.push_str(&format!("  \"final_loss\": {:?},\n", model.final_loss));
    out.push_str(&format!("  \"train_tokens\": {},\n", model.train_tokens));
    out.push_str("  \"params\": [\n");
    for (i, param) in model.params.iter().enumerate() {
        out.push_str(&format!(
            "    {{\"name\": {}, \"shape\": [{}], \"data\": {}}}{}\n",
            json_escape(&param.name),
            param
                .shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", "),
            json_f32_list(&param.data),
            if i + 1 < model.params.len() { "," } else { "" }
        ));
    }
    out.push_str("  ]\n}\n");
    create_parent_dirs(path.as_ref())?;
    std::fs::write(path, out)?;
    Ok(())
}

fn json_as_usize(value: &Json, field: &str) -> Result<usize> {
    match value {
        Json::Num(n) if *n >= 0.0 && n.fract() == 0.0 && *n <= u32::MAX as f64 => Ok(*n as usize),
        _ => json_err(format!(
            "text model json: field {field:?} must be a non-negative integer"
        )),
    }
}

/// Load a [`TextModelFile`] from JSON written by [`save_text_model_json`].
pub fn load_text_model_json(path: impl AsRef<Path>) -> Result<TextModelFile> {
    let text = std::fs::read_to_string(path)?;
    let value = parse_json_document(&text)?;
    let obj = match &value {
        Json::Obj(entries) => entries,
        _ => return json_err("text model json: top level must be an object"),
    };
    let format = json_as_str(json_get(obj, "format")?, "format")?;
    if format != "mm-ai-train-engine-text-model" {
        return json_err(format!("text model json: unknown format {format:?}"));
    }
    let config_obj = match json_get(obj, "config")? {
        Json::Obj(entries) => entries,
        _ => return json_err("text model json: config must be an object"),
    };
    let config = GptConfig {
        vocab_size: json_as_usize(json_get(config_obj, "vocab_size")?, "vocab_size")?,
        context: json_as_usize(json_get(config_obj, "context")?, "context")?,
        d_model: json_as_usize(json_get(config_obj, "d_model")?, "d_model")?,
        n_layer: json_as_usize(json_get(config_obj, "n_layer")?, "n_layer")?,
        n_head: json_as_usize(json_get(config_obj, "n_head")?, "n_head")?,
    };
    config.validate()?;
    let merges = match json_get(obj, "merges")? {
        Json::Arr(items) => {
            let mut merges = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Json::Arr(pair) if pair.len() == 2 => merges.push((
                        json_as_usize(&pair[0], "merges")?,
                        json_as_usize(&pair[1], "merges")?,
                    )),
                    _ => return json_err("text model json: each merge must be [a, b]"),
                }
            }
            merges
        }
        _ => return json_err("text model json: merges must be an array"),
    };
    let final_loss = match json_get(obj, "final_loss")? {
        Json::Num(n) => *n,
        _ => return json_err("text model json: final_loss must be a number"),
    };
    let train_tokens = json_as_usize(json_get(obj, "train_tokens")?, "train_tokens")?;
    let param_items = match json_get(obj, "params")? {
        Json::Arr(items) => items,
        _ => return json_err("text model json: params must be an array"),
    };
    let mut params = Vec::with_capacity(param_items.len());
    for item in param_items {
        let entry = match item {
            Json::Obj(entries) => entries,
            _ => return json_err("text model json: each param must be an object"),
        };
        let name = json_as_str(json_get(entry, "name")?, "name")?;
        let shape = json_as_usize_list(json_get(entry, "shape")?, "shape")?;
        let data = json_as_f32_list(json_get(entry, "data")?, "data")?;
        params.push(Param::new(name, shape, data)?);
    }
    let model = TextModelFile {
        config,
        merges,
        final_loss,
        train_tokens,
        params,
    };
    model.tokenizer()?;
    model.to_gpt()?;
    Ok(model)
}

/// Save a text model choosing format by extension (`.json` = JSON,
/// `.gguf` = GGUF v3 container, otherwise binary MMG1).
pub fn save_text_model_any(path: impl AsRef<Path>, model: &TextModelFile) -> Result<()> {
    let path = path.as_ref();
    if has_extension(path, "gguf") {
        crate::gguf::save_text_gguf(path, model)
    } else if has_extension(path, "json") {
        save_text_model_json(path, model)
    } else {
        save_text_model(path, model)
    }
}

/// Load a text model saved by [`save_text_model_any`].
pub fn load_text_model_any(path: impl AsRef<Path>) -> Result<TextModelFile> {
    let path = path.as_ref();
    let is_json_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if is_json_ext {
        return load_text_model_json(path);
    }
    let bytes = std::fs::read(path)?;
    if crate::gguf::is_gguf(&bytes) {
        return crate::gguf::text_from_gguf(&crate::gguf::parse_gguf_bytes(&bytes)?);
    }
    if bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        return load_text_model_json(path);
    }
    load_text_model(path)
}

// ------------------------------------------------------ llama model file
//
// A llama-architecture text model has no private binary/JSON twin:
// the checkpoint *is* the `general.architecture = "llama"` GGUF file
// (see `crate::gguf_llama`). This struct is the in-memory form of
// that file: config + byte-BPE merges + params, plus the optional
// `mmte.final_loss` / `mmte.train_tokens` training metadata (absent
// when another tool wrote or requantized the file).

use crate::gguf::Quantization;
use crate::gguf_llama::{
    llama_from_gguf, llama_gguf_bytes, save_llama_gguf, LlamaExportOptions, LlamaGgufConfig,
};
use crate::llama::{Llama, LlamaConfig};

/// Tiny-model caps for loading `llama`-architecture GGUFs (decision
/// D4 of the llama mode): this engine only runs llama models shaped
/// like the ones it trains. A real Llama download (SentencePiece /
/// llama-bpe tokenizer, vocab >= 32000) is refused with a pointer at
/// llama.cpp instead of an OOM or a silent tokenizer misread.
pub const LLAMA_MAX_VOCAB: usize = 8192;
pub const LLAMA_MAX_CONTEXT: usize = 4096;
pub const LLAMA_MAX_D_MODEL: usize = 1024;
pub const LLAMA_MAX_LAYERS: usize = 32;

/// A trained tiny llama-architecture model plus its tokenizer and
/// optional training metadata. Saved/loaded only as GGUF.
#[derive(Debug, Clone)]
pub struct LlamaModelFile {
    pub config: LlamaConfig,
    /// Byte-BPE merges in rank order (the whole tokenizer).
    pub merges: Vec<(usize, usize)>,
    pub final_loss: Option<f64>,
    /// Number of training tokens, when the file recorded it.
    pub train_tokens: Option<usize>,
    pub params: Vec<Param>,
}

impl LlamaModelFile {
    pub fn param_count(&self) -> usize {
        self.params.iter().map(|p| p.numel()).sum()
    }

    pub fn tokenizer(&self) -> Result<Tokenizer> {
        let tok = Tokenizer::from_merges(self.merges.clone())?;
        if tok.vocab_size() != self.config.vocab_size {
            return Err(Error::Checkpoint(format!(
                "tokenizer vocab {} does not match model vocab {}",
                tok.vocab_size(),
                self.config.vocab_size
            )));
        }
        Ok(tok)
    }

    pub fn to_llama(&self) -> Result<Llama> {
        Llama::from_params(self.config, self.params.clone())
    }

    /// The GGUF-layer view of this model's config.
    pub fn gguf_config(&self) -> LlamaGgufConfig {
        LlamaGgufConfig {
            vocab_size: self.config.vocab_size,
            d_model: self.config.d_model,
            n_layer: self.config.n_layer,
            n_head: self.config.n_head,
            n_kv_head: self.config.n_kv_head,
            context_length: self.config.context,
            ffn_dim: self.config.ffn_dim,
            rope_theta: self.config.rope_theta,
            rms_eps: self.config.rms_eps,
        }
    }

    fn export_options(&self, quantization: Quantization) -> LlamaExportOptions {
        LlamaExportOptions {
            quantization,
            final_loss: self.final_loss,
            train_tokens: self.train_tokens,
            ..Default::default()
        }
    }

    /// Serialize as llama-architecture GGUF bytes (the FFI transport).
    pub fn gguf_bytes(&self, quantization: Quantization) -> Result<Vec<u8>> {
        llama_gguf_bytes(
            &self.gguf_config(),
            &self.params,
            &self.tokenizer()?,
            &self.export_options(quantization),
        )
    }

    /// Save as a llama-architecture GGUF file. There is deliberately
    /// no `.bin`/`.json` form; callers check the extension first so
    /// the error can name the fix.
    pub fn save_gguf(&self, path: impl AsRef<Path>, quantization: Quantization) -> Result<()> {
        save_llama_gguf(
            path,
            &self.gguf_config(),
            &self.params,
            &self.tokenizer()?,
            &self.export_options(quantization),
        )
    }
}

fn foreign_llama(detail: String) -> Error {
    Error::Checkpoint(format!(
        "gguf: {detail}; only tiny llama models trained by this engine          load here (byte-BPE tokenizer, vocab <= {LLAMA_MAX_VOCAB},          context <= {LLAMA_MAX_CONTEXT}, d_model <= {LLAMA_MAX_D_MODEL},          layers <= {LLAMA_MAX_LAYERS}) — use llama.cpp for other GGUFs"
    ))
}

/// Parse a `llama`-architecture GGUF into a [`LlamaModelFile`],
/// enforcing the tiny-model caps ([`LLAMA_MAX_VOCAB`] etc.) and the
/// byte-BPE tokenizer layout. This is the single load seam used by
/// [`load_any_model`] and the FFI bytes path, so foreign llama files
/// are refused identically everywhere.
pub fn llama_model_from_gguf(file: &crate::gguf::GgufFile) -> Result<LlamaModelFile> {
    // Cheap metadata checks first, so a foreign file is refused with
    // the llama.cpp pointer even if its tensors would also fail the
    // detailed validation below.
    let meta_u32 = |key: &str| {
        file.metadata
            .get(key)
            .and_then(|v| v.as_u32())
            .map(|v| v as usize)
    };
    match file
        .metadata
        .get("tokenizer.ggml.model")
        .and_then(|v| v.as_str())
    {
        Some("gpt2") => {}
        Some(other) => {
            return Err(foreign_llama(format!(
                "tokenizer.ggml.model is {other:?}, not \"gpt2\" byte-level BPE"
            )))
        }
        None => {
            return Err(foreign_llama(
                "missing tokenizer.ggml.model metadata".into(),
            ))
        }
    }
    if !file.metadata.contains_key("tokenizer.ggml.merges") {
        return Err(foreign_llama(
            "missing tokenizer.ggml.merges metadata".into(),
        ));
    }
    for (key, cap) in [
        ("llama.embedding_length", LLAMA_MAX_D_MODEL),
        ("llama.block_count", LLAMA_MAX_LAYERS),
        ("llama.context_length", LLAMA_MAX_CONTEXT),
        ("llama.vocab_size", LLAMA_MAX_VOCAB),
    ] {
        if let Some(value) = meta_u32(key) {
            if value > cap {
                return Err(foreign_llama(format!(
                    "{key} is {value}, over the {cap} cap"
                )));
            }
        }
    }
    if let Some(tokens) = file
        .metadata
        .get("tokenizer.ggml.tokens")
        .and_then(|v| v.as_str_array())
    {
        if tokens.len() > LLAMA_MAX_VOCAB {
            return Err(foreign_llama(format!(
                "tokenizer vocab is {}, over the {LLAMA_MAX_VOCAB} cap",
                tokens.len()
            )));
        }
    }

    let parsed = llama_from_gguf(file)?;
    let cfg = parsed.config;
    // Post-parse caps (vocab comes from the embedding table, so this
    // also covers files without llama.vocab_size / token metadata
    // agreeing with it — llama_from_gguf cross-checks those).
    for (name, value, cap) in [
        ("vocab_size", cfg.vocab_size, LLAMA_MAX_VOCAB),
        ("context_length", cfg.context_length, LLAMA_MAX_CONTEXT),
        ("d_model", cfg.d_model, LLAMA_MAX_D_MODEL),
        ("n_layer", cfg.n_layer, LLAMA_MAX_LAYERS),
    ] {
        if value > cap {
            return Err(foreign_llama(format!(
                "{name} is {value}, over the {cap} cap"
            )));
        }
    }
    // Exactly our byte-BPE layout, or a clear error: silently
    // reinterpreting a foreign vocab would tokenize differently
    // from what the weights were trained with.
    let tokenizer = parsed
        .tokenizer
        .to_tokenizer()
        .map_err(|e| foreign_llama(e.to_string()))?;
    let model = LlamaModelFile {
        config: LlamaConfig {
            vocab_size: cfg.vocab_size,
            context: cfg.context_length,
            d_model: cfg.d_model,
            n_layer: cfg.n_layer,
            n_head: cfg.n_head,
            n_kv_head: cfg.n_kv_head,
            ffn_dim: cfg.ffn_dim,
            rope_theta: cfg.rope_theta,
            rms_eps: cfg.rms_eps,
            tied_embeddings: parsed.tied_output,
        },
        merges: tokenizer.merges().to_vec(),
        final_loss: parsed.final_loss,
        train_tokens: parsed.train_tokens,
        params: parsed.tensors,
    };
    model.tokenizer()?;
    model.to_llama()?;
    Ok(model)
}

// ------------------------------------------- text training checkpoint
//
// Resume state for GPT/llama text training. GGUF cannot carry it
// (and the MMG1 text model file is a finished-model format), so a
// resumable run saves this separate binary checkpoint alongside the
// model: `--checkpoint-out` writes it, `--resume` reads it.
// Magic "MMTC", version 1 (little-endian):
//   arch u8 (0 = gpt, 1 = llama)
//   config: gpt   vocab_size, context, d_model, n_layer, n_head (u32
//                 each), tied_embeddings u8
//           llama vocab_size, context, d_model, n_layer, n_head,
//                 n_kv_head, ffn_dim (u32 each), rope_theta f32,
//                 rms_eps f32, tied_embeddings u8
//   merges: u32 count, then (u32, u32) pairs (the tokenizer)
//   params: as in write_params (names/shapes/data)
//   epoch u64 (epochs completed)
//   options: schedule (see write_schedule), base_lr f32,
//            grad_clip f32, weight_decay f32, step u64
//   rng: state u64, has_spare u8 [, spare_normal f32]
//   order: u32 count, then count * u32 (sequence permutation of the
//          last epoch; empty before the first)
//   adamw: as in write_adamw (hyper-parameters, t, m/v per param)
// The file must end exactly there; trailing bytes are rejected.
// Loading validates the config, that the tokenizer vocab and the
// params agree with the config (including tied-ness), the order
// permutation, and the optimizer buffers against the params — a
// corrupt or mismatched checkpoint is a clear error, never a
// silently half-restored run.

const TEXT_CKPT_MAGIC: &[u8; 4] = b"MMTC";
const TEXT_CKPT_VERSION: u32 = 1;

/// A resumable GPT training run: model + tokenizer + full
/// [`TextTrainState`]. Rebuild with [`GptTrainCheckpoint::to_gpt`],
/// then continue with
/// [`Gpt::train_on_masked_sequences_with_state`] on the same
/// sequences for a bit-identical continuation.
#[derive(Debug, Clone)]
pub struct GptTrainCheckpoint {
    pub config: GptConfig,
    pub tied_embeddings: bool,
    /// Byte-BPE merges in rank order (the whole tokenizer).
    pub merges: Vec<(usize, usize)>,
    pub params: Vec<Param>,
    pub state: TextTrainState,
}

impl GptTrainCheckpoint {
    pub fn tokenizer(&self) -> Result<Tokenizer> {
        check_tokenizer_vocab(&self.merges, self.config.vocab_size)
    }

    pub fn to_gpt(&self) -> Result<Gpt> {
        Gpt::from_params_with_tied_embeddings(
            self.config,
            self.params.clone(),
            self.tied_embeddings,
        )
    }
}

/// A resumable llama training run; the llama twin of
/// [`GptTrainCheckpoint`]. Continue with
/// [`Llama::train_on_masked_sequences_with_state`].
#[derive(Debug, Clone)]
pub struct LlamaTrainCheckpoint {
    pub config: LlamaConfig,
    /// Byte-BPE merges in rank order (the whole tokenizer).
    pub merges: Vec<(usize, usize)>,
    pub params: Vec<Param>,
    pub state: TextTrainState,
}

impl LlamaTrainCheckpoint {
    pub fn tokenizer(&self) -> Result<Tokenizer> {
        check_tokenizer_vocab(&self.merges, self.config.vocab_size)
    }

    pub fn to_llama(&self) -> Result<Llama> {
        Llama::from_params(self.config, self.params.clone())
    }
}

/// A text training checkpoint of either architecture, as loaded by
/// [`load_text_train_checkpoint`].
#[derive(Debug, Clone)]
pub enum TextTrainCheckpoint {
    Gpt(GptTrainCheckpoint),
    Llama(LlamaTrainCheckpoint),
}

impl TextTrainCheckpoint {
    /// `"mmte"` for GPT, `"llama"` for llama (the `--arch` names).
    pub fn arch(&self) -> &'static str {
        match self {
            TextTrainCheckpoint::Gpt(_) => "mmte",
            TextTrainCheckpoint::Llama(_) => "llama",
        }
    }

    pub fn tied_embeddings(&self) -> bool {
        match self {
            TextTrainCheckpoint::Gpt(ckpt) => ckpt.tied_embeddings,
            TextTrainCheckpoint::Llama(ckpt) => ckpt.config.tied_embeddings,
        }
    }

    pub fn merges(&self) -> &[(usize, usize)] {
        match self {
            TextTrainCheckpoint::Gpt(ckpt) => &ckpt.merges,
            TextTrainCheckpoint::Llama(ckpt) => &ckpt.merges,
        }
    }

    pub fn state(&self) -> &TextTrainState {
        match self {
            TextTrainCheckpoint::Gpt(ckpt) => &ckpt.state,
            TextTrainCheckpoint::Llama(ckpt) => &ckpt.state,
        }
    }
}

fn check_tokenizer_vocab(merges: &[(usize, usize)], vocab_size: usize) -> Result<Tokenizer> {
    let tok = Tokenizer::from_merges(merges.to_vec())?;
    if tok.vocab_size() != vocab_size {
        return Err(Error::Checkpoint(format!(
            "tokenizer vocab {} does not match model vocab {vocab_size}",
            tok.vocab_size()
        )));
    }
    Ok(tok)
}

/// Validate a state against the params it will resume with, before
/// writing (so a checkpoint this engine writes always loads).
fn validate_text_state(state: &TextTrainState, params: &[Param]) -> Result<()> {
    state.options.validate()?;
    if !state.order.is_empty() {
        validate_order(&state.order, state.order.len())?;
    }
    if let Some(spare) = state.rng.state().spare_normal {
        if !spare.is_finite() {
            return Err(Error::Checkpoint(
                "train checkpoint rng spare_normal is not finite".into(),
            ));
        }
    }
    let mut scratch = crate::optim::AdamW::new(0.0);
    scratch.restore_state(state.optimizer.state(), params)?;
    Ok(())
}

fn write_text_state(buf: &mut Vec<u8>, state: &TextTrainState, params: &[Param]) {
    buf.extend_from_slice(&state.epoch.to_le_bytes());
    write_schedule(buf, &state.options.schedule);
    buf.extend_from_slice(&state.options.base_lr.to_le_bytes());
    buf.extend_from_slice(&state.options.grad_clip.to_le_bytes());
    buf.extend_from_slice(&state.options.weight_decay.to_le_bytes());
    buf.extend_from_slice(&state.options.step.to_le_bytes());
    let rng = state.rng.state();
    buf.extend_from_slice(&rng.state.to_le_bytes());
    buf.push(rng.spare_normal.is_some() as u8);
    if let Some(spare) = rng.spare_normal {
        buf.extend_from_slice(&spare.to_le_bytes());
    }
    buf.extend_from_slice(&(state.order.len() as u32).to_le_bytes());
    for &index in &state.order {
        buf.extend_from_slice(&(index as u32).to_le_bytes());
    }
    write_adamw(buf, &state.optimizer.state(), params);
}

fn read_text_state(cursor: &mut Cursor, params: &[Param]) -> Result<TextTrainState> {
    let epoch = cursor.u64()?;
    let options = GptTrainOptions {
        schedule: read_schedule(cursor)?,
        base_lr: cursor.f32()?,
        grad_clip: cursor.f32()?,
        weight_decay: cursor.f32()?,
        step: cursor.u64()?,
    };
    let rng_state = RngState {
        state: cursor.u64()?,
        spare_normal: if cursor.flag()? {
            Some(cursor.f32()?)
        } else {
            None
        },
    };
    let order_len = cursor.u32()? as usize;
    let mut order = Vec::with_capacity(cursor.capped_capacity(order_len, 4));
    for _ in 0..order_len {
        order.push(cursor.u32()? as usize);
    }
    let adamw = read_adamw(cursor, params)?;
    let mut optimizer = crate::optim::AdamW::new(0.0);
    optimizer.restore_state(adamw, params)?;
    let state = TextTrainState {
        options,
        optimizer,
        rng: Rng::from_state(rng_state),
        epoch,
        order,
    };
    validate_text_state(&state, params)?;
    Ok(state)
}

fn write_merges(buf: &mut Vec<u8>, merges: &[(usize, usize)]) {
    buf.extend_from_slice(&(merges.len() as u32).to_le_bytes());
    for &(a, b) in merges {
        buf.extend_from_slice(&(a as u32).to_le_bytes());
        buf.extend_from_slice(&(b as u32).to_le_bytes());
    }
}

fn read_merges(cursor: &mut Cursor) -> Result<Vec<(usize, usize)>> {
    let count = cursor.u32()? as usize;
    let mut merges = Vec::with_capacity(cursor.capped_capacity(count, 8));
    for _ in 0..count {
        merges.push((cursor.u32()? as usize, cursor.u32()? as usize));
    }
    Ok(merges)
}

fn write_ckpt_file(path: &Path, buf: &[u8]) -> Result<()> {
    create_parent_dirs(path)?;
    let mut file = File::create(path)?;
    file.write_all(buf)?;
    Ok(())
}

/// Save a resumable GPT training checkpoint (weights + tokenizer +
/// optimizer/RNG/schedule/order state) to `path`. This is a
/// separate file from the finished model: GGUF and the MMG1/JSON
/// model files do not carry resume state.
pub fn save_gpt_train_checkpoint(
    path: impl AsRef<Path>,
    model: &Gpt,
    merges: &[(usize, usize)],
    state: &TextTrainState,
) -> Result<()> {
    let config = model.config();
    check_tokenizer_vocab(merges, config.vocab_size)?;
    validate_text_state(state, model.params())?;
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(TEXT_CKPT_MAGIC);
    buf.extend_from_slice(&TEXT_CKPT_VERSION.to_le_bytes());
    buf.push(0); // arch: gpt
    for value in [
        config.vocab_size,
        config.context,
        config.d_model,
        config.n_layer,
        config.n_head,
    ] {
        buf.extend_from_slice(&(value as u32).to_le_bytes());
    }
    buf.push(model.tied_embeddings() as u8);
    write_merges(&mut buf, merges);
    write_params(&mut buf, model.params());
    write_text_state(&mut buf, state, model.params());
    write_ckpt_file(path.as_ref(), &buf)
}

/// Save a resumable llama training checkpoint; the llama twin of
/// [`save_gpt_train_checkpoint`]. The finished llama model itself
/// is GGUF (which cannot carry resume state), so this checkpoint
/// is what `--resume` reads.
pub fn save_llama_train_checkpoint(
    path: impl AsRef<Path>,
    model: &Llama,
    merges: &[(usize, usize)],
    state: &TextTrainState,
) -> Result<()> {
    let config = model.config();
    check_tokenizer_vocab(merges, config.vocab_size)?;
    validate_text_state(state, model.params())?;
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(TEXT_CKPT_MAGIC);
    buf.extend_from_slice(&TEXT_CKPT_VERSION.to_le_bytes());
    buf.push(1); // arch: llama
    for value in [
        config.vocab_size,
        config.context,
        config.d_model,
        config.n_layer,
        config.n_head,
        config.n_kv_head,
        config.ffn_dim,
    ] {
        buf.extend_from_slice(&(value as u32).to_le_bytes());
    }
    buf.extend_from_slice(&config.rope_theta.to_le_bytes());
    buf.extend_from_slice(&config.rms_eps.to_le_bytes());
    buf.push(config.tied_embeddings as u8);
    write_merges(&mut buf, merges);
    write_params(&mut buf, model.params());
    write_text_state(&mut buf, state, model.params());
    write_ckpt_file(path.as_ref(), &buf)
}

/// Load a text training checkpoint saved by
/// [`save_gpt_train_checkpoint`] / [`save_llama_train_checkpoint`].
/// A model file (MMG1/JSON/GGUF) is refused with a pointer at
/// `--checkpoint-out`: finished models carry no resume state.
pub fn load_text_train_checkpoint(path: impl AsRef<Path>) -> Result<TextTrainCheckpoint> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)?;
    let mut cursor = Cursor {
        bytes: &bytes,
        pos: 0,
    };
    let magic = cursor.take(4).map_err(|_| {
        Error::Checkpoint(format!(
            "{} is not a text training checkpoint (too short); \
             save one with train-text --checkpoint-out",
            path.display()
        ))
    })?;
    if magic != TEXT_CKPT_MAGIC {
        return Err(Error::Checkpoint(format!(
            "{} is not a text training checkpoint (bad magic); finished \
             model files (bin/json/gguf) carry no resume state — save one \
             with train-text --checkpoint-out",
            path.display()
        )));
    }
    let version = cursor.u32()?;
    if version != TEXT_CKPT_VERSION {
        return Err(Error::Checkpoint(format!(
            "unsupported text training checkpoint version {version}"
        )));
    }
    let checkpoint = match cursor.u8()? {
        0 => {
            let config = GptConfig {
                vocab_size: cursor.u32()? as usize,
                context: cursor.u32()? as usize,
                d_model: cursor.u32()? as usize,
                n_layer: cursor.u32()? as usize,
                n_head: cursor.u32()? as usize,
            };
            config.validate()?;
            let tied_embeddings = cursor.flag()?;
            let merges = read_merges(&mut cursor)?;
            let params = read_params(&mut cursor)?;
            let state = read_text_state(&mut cursor, &params)?;
            let ckpt = GptTrainCheckpoint {
                config,
                tied_embeddings,
                merges,
                params,
                state,
            };
            ckpt.tokenizer()?;
            ckpt.to_gpt()?;
            TextTrainCheckpoint::Gpt(ckpt)
        }
        1 => {
            let config = LlamaConfig {
                vocab_size: cursor.u32()? as usize,
                context: cursor.u32()? as usize,
                d_model: cursor.u32()? as usize,
                n_layer: cursor.u32()? as usize,
                n_head: cursor.u32()? as usize,
                n_kv_head: cursor.u32()? as usize,
                ffn_dim: cursor.u32()? as usize,
                rope_theta: cursor.f32()?,
                rms_eps: cursor.f32()?,
                tied_embeddings: cursor.flag()?,
            };
            config.validate()?;
            let merges = read_merges(&mut cursor)?;
            let params = read_params(&mut cursor)?;
            let state = read_text_state(&mut cursor, &params)?;
            let ckpt = LlamaTrainCheckpoint {
                config,
                merges,
                params,
                state,
            };
            ckpt.tokenizer()?;
            ckpt.to_llama()?;
            TextTrainCheckpoint::Llama(ckpt)
        }
        other => {
            return Err(Error::Checkpoint(format!(
                "text training checkpoint has unknown arch tag {other}"
            )))
        }
    };
    if cursor.pos != bytes.len() {
        return Err(Error::Checkpoint(format!(
            "{} trailing bytes after text training checkpoint",
            bytes.len() - cursor.pos
        )));
    }
    Ok(checkpoint)
}

/// Either kind of model file this engine saves.
#[derive(Debug, Clone)]
pub enum AnyModelFile {
    /// Tabular MLP model (classification / regression).
    Mlp(ModelFile),
    /// Tiny GPT text model.
    Text(TextModelFile),
    /// Small CNN image-classification model.
    Image(ImageModelFile),
    /// Tiny llama-architecture text model (GGUF-native).
    Llama(LlamaModelFile),
    /// Log-mel MLP audio-classification model (GGUF `mmte-audio`).
    Audio(AudioModelFile),
    /// Window-MLP time-series forecast model (GGUF `mmte-forecast`).
    Forecast(ForecastModelFile),
}

/// A trained audio classifier plus training metadata (GGUF only;
/// architecture `mmte-audio`).
#[derive(Debug, Clone)]
pub struct AudioModelFile {
    pub classifier: crate::audio::AudioClassifier,
    pub final_loss: f64,
    pub final_accuracy: Option<f64>,
    pub train_files: usize,
}

/// A trained forecast model plus validation metrics (GGUF only;
/// architecture `mmte-forecast`).
#[derive(Debug, Clone)]
pub struct ForecastModelFile {
    pub model: crate::forecast::ForecastModel,
    pub val_mae: f64,
    pub val_rmse: f64,
    pub naive_val_mae: f64,
    pub naive_val_rmse: f64,
    pub train_points: usize,
}

/// Load a model file of either kind, sniffing magic bytes / JSON format.
pub fn load_any_model(path: impl AsRef<Path>) -> Result<AnyModelFile> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)?;
    if crate::gguf::is_gguf(&bytes) {
        let file = crate::gguf::parse_gguf_bytes(&bytes)?;
        return match crate::gguf::architecture(&file) {
            Some("mmte-mlp") => Ok(AnyModelFile::Mlp(crate::gguf::mlp_from_gguf(&file)?)),
            Some("mmte-gpt") => Ok(AnyModelFile::Text(crate::gguf::text_from_gguf(&file)?)),
            Some("mmte-cnn") => Ok(AnyModelFile::Image(crate::gguf::image_from_gguf(&file)?)),
            Some("llama") => Ok(AnyModelFile::Llama(llama_model_from_gguf(&file)?)),
            Some("mmte-audio") => Ok(AnyModelFile::Audio(crate::gguf::audio_from_gguf(&file)?)),
            Some("mmte-forecast") => {
                Ok(AnyModelFile::Forecast(crate::gguf::forecast_from_gguf(&file)?))
            }
            Some(other) => Err(Error::Checkpoint(format!(
                "gguf: architecture {other:?} is not an Mm AI Train Engine model                  (expected mmte-mlp/mmte-gpt/mmte-cnn/mmte-audio/mmte-forecast/llama); other GGUF runners' models                  cannot be loaded by this engine"
            ))),
            None => Err(Error::Checkpoint(
                "gguf: missing general.architecture metadata".into(),
            )),
        };
    }
    if bytes.starts_with(IMAGE_MODEL_MAGIC) {
        return Ok(AnyModelFile::Image(load_image_model(path)?));
    }
    if bytes.starts_with(TEXT_MODEL_MAGIC) {
        return Ok(AnyModelFile::Text(load_text_model(path)?));
    }
    if bytes.starts_with(MODEL_MAGIC) {
        return Ok(AnyModelFile::Mlp(load_model(path)?));
    }
    if bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        let text = String::from_utf8_lossy(&bytes);
        if text.contains("\"mm-ai-train-engine-image-model\"") {
            return Ok(AnyModelFile::Image(load_image_model_json(path)?));
        }
        if text.contains("\"mm-ai-train-engine-text-model\"") {
            return Ok(AnyModelFile::Text(load_text_model_json(path)?));
        }
        return Ok(AnyModelFile::Mlp(load_model_json(path)?));
    }
    Err(Error::Checkpoint(format!(
        "{} is not a model file saved by mm-ai-train (bad magic)",
        path.display()
    )))
}

// ------------------------------------------------------- image model file
//
// Small CNN + class names in one self-contained file.
// Binary magic "MMI1", version 1 (little-endian):
//   config: input_size, channels1, channels2, num_classes (u32 each)
//   class_names: string list
//   final_loss f64, has_accuracy u8, final_accuracy f64, train_images u32
//   params: u32 count, then per param as in the MMT1 format above.
// JSON twin: {"format": "mm-ai-train-engine-image-model", ...}.

use crate::cnn::{Cnn, CnnConfig};

const IMAGE_MODEL_MAGIC: &[u8; 4] = b"MMI1";
const IMAGE_MODEL_VERSION: u32 = 1;

/// A trained CNN plus its class names and training metadata.
#[derive(Debug, Clone)]
pub struct ImageModelFile {
    pub config: CnnConfig,
    pub class_names: Vec<String>,
    pub final_loss: f64,
    /// Held-out (or train, if no split) accuracy at end of training.
    pub final_accuracy: Option<f64>,
    /// Number of training images.
    pub train_images: usize,
    pub params: Vec<Param>,
}

impl ImageModelFile {
    pub fn param_count(&self) -> usize {
        self.params.iter().map(|p| p.numel()).sum()
    }

    pub fn to_cnn(&self) -> Result<Cnn> {
        if self.class_names.len() != self.config.num_classes {
            return Err(Error::Checkpoint(format!(
                "image model has {} class names for {} classes",
                self.class_names.len(),
                self.config.num_classes
            )));
        }
        Cnn::from_params(self.config, self.params.clone())
    }
}

fn write_params_json(out: &mut String, params: &[Param]) {
    out.push_str("  \"params\": [\n");
    for (i, param) in params.iter().enumerate() {
        out.push_str(&format!(
            "    {{\"name\": {}, \"shape\": [{}], \"data\": {}}}{}\n",
            json_escape(&param.name),
            param
                .shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", "),
            json_f32_list(&param.data),
            if i + 1 < params.len() { "," } else { "" }
        ));
    }
    out.push_str("  ]\n}\n");
}

fn read_params_json(obj: &[(String, Json)]) -> Result<Vec<Param>> {
    let param_items = match json_get(obj, "params")? {
        Json::Arr(items) => items,
        _ => return json_err("model json: params must be an array"),
    };
    let mut params = Vec::with_capacity(param_items.len());
    for item in param_items {
        let entry = match item {
            Json::Obj(entries) => entries,
            _ => return json_err("model json: each param must be an object"),
        };
        let name = json_as_str(json_get(entry, "name")?, "name")?;
        let shape = json_as_usize_list(json_get(entry, "shape")?, "shape")?;
        let data = json_as_f32_list(json_get(entry, "data")?, "data")?;
        params.push(Param::new(name, shape, data)?);
    }
    Ok(params)
}

/// Save an [`ImageModelFile`] in the binary MMI1 format.
pub fn save_image_model(path: impl AsRef<Path>, model: &ImageModelFile) -> Result<()> {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(IMAGE_MODEL_MAGIC);
    buf.extend_from_slice(&IMAGE_MODEL_VERSION.to_le_bytes());
    for value in [
        model.config.input_size,
        model.config.channels1,
        model.config.channels2,
        model.config.num_classes,
    ] {
        buf.extend_from_slice(&(value as u32).to_le_bytes());
    }
    write_string_list(&mut buf, &model.class_names);
    buf.extend_from_slice(&model.final_loss.to_le_bytes());
    buf.push(model.final_accuracy.is_some() as u8);
    buf.extend_from_slice(&model.final_accuracy.unwrap_or(0.0).to_le_bytes());
    buf.extend_from_slice(&(model.train_images as u32).to_le_bytes());
    write_params(&mut buf, &model.params);
    create_parent_dirs(path.as_ref())?;
    let mut file = File::create(path)?;
    file.write_all(&buf)?;
    Ok(())
}

/// Load an [`ImageModelFile`] saved by [`save_image_model`].
pub fn load_image_model(path: impl AsRef<Path>) -> Result<ImageModelFile> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    let mut cursor = Cursor {
        bytes: &bytes,
        pos: 0,
    };
    let magic = cursor.take(4)?;
    if magic != IMAGE_MODEL_MAGIC {
        return Err(Error::Checkpoint(format!(
            "bad magic {magic:?}, expected MMI1 image model file"
        )));
    }
    let version = cursor.u32()?;
    if version != IMAGE_MODEL_VERSION {
        return Err(Error::Checkpoint(format!(
            "unsupported image model file version {version}"
        )));
    }
    let config = CnnConfig {
        input_size: cursor.u32()? as usize,
        channels1: cursor.u32()? as usize,
        channels2: cursor.u32()? as usize,
        num_classes: cursor.u32()? as usize,
    };
    config.validate()?;
    let class_names = cursor.string_list()?;
    let final_loss = cursor.f64()?;
    let has_accuracy = cursor.u8()? != 0;
    let accuracy_value = cursor.f64()?;
    let final_accuracy = if has_accuracy {
        Some(accuracy_value)
    } else {
        None
    };
    let train_images = cursor.u32()? as usize;
    let params = read_params(&mut cursor)?;
    if cursor.pos != bytes.len() {
        return Err(Error::Checkpoint(format!(
            "{} trailing bytes after image model file",
            bytes.len() - cursor.pos
        )));
    }
    let model = ImageModelFile {
        config,
        class_names,
        final_loss,
        final_accuracy,
        train_images,
        params,
    };
    model.to_cnn()?;
    Ok(model)
}

/// Save an [`ImageModelFile`] as human-readable JSON.
pub fn save_image_model_json(path: impl AsRef<Path>, model: &ImageModelFile) -> Result<()> {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"format\": \"mm-ai-train-engine-image-model\",\n");
    out.push_str("  \"version\": 1,\n");
    out.push_str("  \"task\": \"image-classification\",\n");
    out.push_str(&format!(
        "  \"config\": {{\"input_size\": {}, \"channels1\": {}, \"channels2\": {}, \"num_classes\": {}}},\n",
        model.config.input_size,
        model.config.channels1,
        model.config.channels2,
        model.config.num_classes
    ));
    out.push_str(&format!(
        "  \"class_names\": {},\n",
        json_string_list(&model.class_names)
    ));
    out.push_str(&format!("  \"final_loss\": {:?},\n", model.final_loss));
    match model.final_accuracy {
        Some(acc) => out.push_str(&format!("  \"final_accuracy\": {acc:?},\n")),
        None => out.push_str("  \"final_accuracy\": null,\n"),
    }
    out.push_str(&format!("  \"train_images\": {},\n", model.train_images));
    write_params_json(&mut out, &model.params);
    create_parent_dirs(path.as_ref())?;
    std::fs::write(path, out)?;
    Ok(())
}

/// Load an [`ImageModelFile`] from JSON written by [`save_image_model_json`].
pub fn load_image_model_json(path: impl AsRef<Path>) -> Result<ImageModelFile> {
    let text = std::fs::read_to_string(path)?;
    let value = parse_json_document(&text)?;
    let obj = match &value {
        Json::Obj(entries) => entries,
        _ => return json_err("image model json: top level must be an object"),
    };
    let format = json_as_str(json_get(obj, "format")?, "format")?;
    if format != "mm-ai-train-engine-image-model" {
        return json_err(format!("image model json: unknown format {format:?}"));
    }
    let config_obj = match json_get(obj, "config")? {
        Json::Obj(entries) => entries,
        _ => return json_err("image model json: config must be an object"),
    };
    let config = CnnConfig {
        input_size: json_as_usize(json_get(config_obj, "input_size")?, "input_size")?,
        channels1: json_as_usize(json_get(config_obj, "channels1")?, "channels1")?,
        channels2: json_as_usize(json_get(config_obj, "channels2")?, "channels2")?,
        num_classes: json_as_usize(json_get(config_obj, "num_classes")?, "num_classes")?,
    };
    config.validate()?;
    let class_names = json_as_string_list(json_get(obj, "class_names")?, "class_names")?;
    let final_loss = match json_get(obj, "final_loss")? {
        Json::Num(n) => *n,
        _ => return json_err("image model json: final_loss must be a number"),
    };
    let final_accuracy = match json_get(obj, "final_accuracy")? {
        Json::Num(n) => Some(*n),
        Json::Null => None,
        _ => return json_err("image model json: final_accuracy must be a number or null"),
    };
    let train_images = json_as_usize(json_get(obj, "train_images")?, "train_images")?;
    let params = read_params_json(obj)?;
    let model = ImageModelFile {
        config,
        class_names,
        final_loss,
        final_accuracy,
        train_images,
        params,
    };
    model.to_cnn()?;
    Ok(model)
}

/// Save an image model choosing format by extension (`.json` = JSON).
pub fn save_image_model_any(path: impl AsRef<Path>, model: &ImageModelFile) -> Result<()> {
    let path = path.as_ref();
    if has_extension(path, "gguf") {
        crate::gguf::save_image_gguf(path, model)
    } else if has_extension(path, "json") {
        save_image_model_json(path, model)
    } else {
        save_image_model(path, model)
    }
}

/// Load an image model saved by [`save_image_model_any`].
pub fn load_image_model_any(path: impl AsRef<Path>) -> Result<ImageModelFile> {
    let path = path.as_ref();
    let is_json_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if is_json_ext {
        return load_image_model_json(path);
    }
    let bytes = std::fs::read(path)?;
    if crate::gguf::is_gguf(&bytes) {
        return crate::gguf::image_from_gguf(&crate::gguf::parse_gguf_bytes(&bytes)?);
    }
    if bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        return load_image_model_json(path);
    }
    load_image_model(path)
}
