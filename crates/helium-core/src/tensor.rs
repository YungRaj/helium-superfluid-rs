//! Lightweight, cache-aligned Tensor and deterministic PRNG utilities.

/// Deterministic xorshift64* pseudo-random number generator.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Seed a new PRNG (zero seeds are remapped to the golden-ratio constant).
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9e3779b97f4a7c15 } else { seed },
        }
    }

    /// Advance the generator and return the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Uniform float in [0, 1)
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    /// Standard normal N(0, 1) via Box-Muller
    #[inline]
    pub fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

/// Row-major contiguous FP32 tensor with dynamic shape metadata.
#[derive(Clone, Debug)]
pub struct Tensor {
    /// Flat row-major FP32 storage buffer.
    pub data: Vec<f32>,
    /// Dimension sizes (e.g. `[out_dim, in_dim]`).
    pub shape: Vec<usize>,
}

impl Tensor {
    /// Allocate a zero-initialized tensor with the given `shape`.
    pub fn zeros(shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        Self {
            data: vec![0.0; n],
            shape: shape.to_vec(),
        }
    }

    /// Allocate a one-initialized tensor with the given `shape`.
    pub fn ones(shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        Self {
            data: vec![1.0; n],
            shape: shape.to_vec(),
        }
    }

    /// Sample a tensor from `N(0, std^2)` using Box-Muller.
    pub fn randn(shape: &[usize], std: f32, rng: &mut Rng) -> Self {
        let n: usize = shape.iter().product();
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(rng.next_normal() * std);
        }
        Self {
            data,
            shape: shape.to_vec(),
        }
    }

    /// Total number of scalar elements in the tensor.
    pub fn numel(&self) -> usize {
        self.data.len()
    }

    /// Fill all elements of the tensor buffer with `0.0`.
    pub fn zero_grad(&mut self) {
        self.data.fill(0.0);
    }

    /// C = self @ other where self is [M, K], other is [K, N]
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape.len(), 2);
        assert_eq!(other.shape.len(), 2);
        let m = self.shape[0];
        let k = self.shape[1];
        assert_eq!(other.shape[0], k);
        let n = other.shape[1];
        let mut out = Tensor::zeros(&[m, n]);
        helium_kernels::sgemm(false, false, m, n, k, 1.0, &self.data, &other.data, 0.0, &mut out.data);
        out
    }
}
