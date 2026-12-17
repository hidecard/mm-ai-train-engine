//! Deterministic seeded RNG (xorshift64*), implemented from scratch.
//!
//! Used for weight initialisation, dataset shuffling and synthetic data.
//! Same seed => same sequence, on every platform.

/// Serializable snapshot of an [`Rng`] (checkpoint resume). Restoring it
/// continues the exact same sequence — including a cached Box-Muller
/// spare — so a resumed run shuffles batches identically to an
/// uninterrupted one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RngState {
    pub state: u64,
    pub spare_normal: Option<f32>,
}

/// xorshift64* pseudo-random generator.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
    /// Cached second value from Box-Muller.
    spare_normal: Option<f32>,
}

impl Rng {
    /// Create a generator from `seed`. Seed 0 is remapped (xorshift state
    /// must be non-zero).
    pub fn new(seed: u64) -> Self {
        let state = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Self {
            state,
            spare_normal: None,
        }
    }

    /// Snapshot the generator state for a checkpoint.
    pub fn state(&self) -> RngState {
        RngState {
            state: self.state,
            spare_normal: self.spare_normal,
        }
    }

    /// Rebuild a generator from a snapshot taken by [`Rng::state`].
    /// A zero state is remapped exactly as in [`Rng::new`].
    pub fn from_state(state: RngState) -> Self {
        let mut rng = Self::new(state.state);
        rng.spare_normal = state.spare_normal;
        rng
    }

    /// Replace this generator's state with a snapshot (checkpoint resume).
    pub fn set_state(&mut self, state: RngState) {
        *self = Self::from_state(state);
    }

    pub fn next_u64(&mut self) -> u64 {
        // xorshift64* (Marsaglia / Vigna).
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        // Top 24 bits -> f32 mantissa precision.
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in `[low, high)`.
    pub fn uniform(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next_f32()
    }

    /// Standard normal via Box-Muller.
    pub fn normal(&mut self) -> f32 {
        if let Some(v) = self.spare_normal.take() {
            return v;
        }
        let u1 = self.next_f32().max(1e-12);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Normal with given mean / standard deviation.
    pub fn normal_with(&mut self, mean: f32, std: f32) -> f32 {
        mean + std * self.normal()
    }

    /// Uniform integer in `[0, n)`. Panics if `n == 0` (caller bug).
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0, "Rng::below(0)");
        (self.next_u64() % n as u64) as usize
    }

    /// In-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.below(i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_for_same_seed() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn different_seeds_differ() {
        let mut a = Rng::new(1);
        let mut b = Rng::new(2);
        assert_ne!(a.next_u64(), b.next_u64());
    }

    #[test]
    fn f32_in_unit_interval() {
        let mut rng = Rng::new(7);
        for _ in 0..10_000 {
            let v = rng.next_f32();
            assert!((0.0..1.0).contains(&v), "{v}");
        }
    }

    #[test]
    fn normal_roughly_standard() {
        let mut rng = Rng::new(123);
        let n = 20_000;
        let mut mean = 0.0f32;
        let mut var = 0.0f32;
        for _ in 0..n {
            let v = rng.normal();
            mean += v;
            var += v * v;
        }
        mean /= n as f32;
        var = var / n as f32 - mean * mean;
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!((var - 1.0).abs() < 0.1, "var {var}");
    }

    #[test]
    fn shuffle_is_permutation_and_deterministic() {
        let mut a: Vec<usize> = (0..50).collect();
        let mut b: Vec<usize> = (0..50).collect();
        Rng::new(9).shuffle(&mut a);
        Rng::new(9).shuffle(&mut b);
        assert_eq!(a, b);
        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..50).collect::<Vec<_>>());
    }
}
