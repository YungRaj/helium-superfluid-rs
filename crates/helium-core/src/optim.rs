//! AdamW and Hybrid Muon + AdamW optimizers with Cosine & Warmup-Stable-Decay (WSD) schedules,
//! linear warmup, and global gradient clipping.

use crate::model::Transformer;
use crate::tensor::Tensor;

/// Optimizer algorithm selection for dense pretraining.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizerKind {
    /// Standard decoupled AdamW across all parameters.
    AdamW,
    /// Hybrid Muon + AdamW: Newton-Schulz 5-step orthogonalized Nesterov momentum for 2D
    /// Transformer hidden projection matrices (`wq, wk, wv, wo, w_gate, w_up, w_down`),
    /// and standard AdamW for embeddings, `lm_head`, biases, and 1D RMSNorm weights.
    Muon,
}

/// Learning rate schedule for optimization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LrSchedule {
    /// Standard linear warmup followed by cosine decay to `min_lr`.
    Cosine,
    /// Warmup-Stable-Decay (WSD) for pretraining and Continual Pre-Training / Mid-Training:
    /// holds peak `lr` constant after warmup, then anneals to `min_lr` with the "1-sqrt" shape
    /// (`lr = min + (peak - min) * (1 - sqrt(progress))`, Hägele et al. 2024, which matches or beats
    /// cosine) during the final `decay_fraction` (e.g. `0.20`) of `total_steps`.
    Wsd {
        /// Fraction of `total_steps` reserved for final cosine annealing (e.g. `0.20`).
        decay_fraction: f32,
    },
}

/// Hyperparameters for the `AdamW` / `MuonAdamW` optimizer.
#[derive(Clone, Debug)]
pub struct AdamWConfig {
    /// Peak learning rate (for AdamW parameters).
    pub lr: f32,
    /// Minimum learning rate at the end of decay.
    pub min_lr: f32,
    /// Exponential decay rate for first moments.
    pub beta1: f32,
    /// Exponential decay rate for second moments.
    pub beta2: f32,
    /// Numerical stability epsilon.
    pub eps: f32,
    /// Decoupled weight decay coefficient.
    pub weight_decay: f32,
    /// Global gradient norm clipping threshold.
    pub grad_clip: f32,
    /// Linear warmup step count.
    pub warmup_steps: usize,
    /// Total planned optimization steps.
    pub total_steps: usize,
    /// Learning rate schedule (`Cosine` or `Wsd`).
    pub schedule: LrSchedule,
    /// Optimizer algorithm (`AdamW` or hybrid `Muon`).
    pub optimizer: OptimizerKind,
    /// Peak learning rate for 2D hidden projections when `optimizer == OptimizerKind::Muon`.
    pub muon_lr: f32,
    /// Nesterov momentum coefficient for Muon (default `0.95`).
    pub muon_momentum: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            min_lr: 3e-5,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.1,
            grad_clip: 1.0,
            warmup_steps: 100,
            total_steps: 10_000,
            schedule: LrSchedule::Cosine,
            optimizer: OptimizerKind::AdamW,
            muon_lr: 0.02,
            muon_momentum: 0.95,
        }
    }
}

/// 5-step quintic Newton–Schulz orthogonalization used by the Muon optimizer.
///
/// Maps a 2D matrix `G` of shape `[rows, cols]` (row-major) to an approximate semi-orthogonal
/// matrix `X` (`X X^T ≈ I` when `rows <= cols`, or `X^T X ≈ I` when `rows > cols`) using the
/// standard Muon quintic polynomial (`a = 3.4445, b = -4.7750, c = 2.0315`).
pub fn newton_schulz_5(g: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    assert_eq!(
        g.len(),
        rows * cols,
        "newton_schulz_5: expected {} elements ({rows}x{cols}), got {}",
        rows * cols,
        g.len()
    );

    const A: f32 = 3.4445;
    const B: f32 = -4.7750;
    const C: f32 = 2.0315;

    let mut sq_sum = 0.0f64;
    for &v in g {
        sq_sum += (v as f64) * (v as f64);
    }
    let inv_norm = 1.0 / ((sq_sum.sqrt() as f32) + 1e-7);

    let transposed = rows > cols;
    let (m, n) = if transposed { (cols, rows) } else { (rows, cols) };

    let mut x = vec![0.0f32; m * n];
    if transposed {
        for r in 0..rows {
            for c in 0..cols {
                x[c * rows + r] = g[r * cols + c] * inv_norm;
            }
        }
    } else {
        for i in 0..g.len() {
            x[i] = g[i] * inv_norm;
        }
    }

    let mut a_mat = vec![0.0f32; m * m];
    let mut a2_mat = vec![0.0f32; m * m];
    let mut b_mat = vec![0.0f32; m * m];
    let mut bx = vec![0.0f32; m * n];

    for _ in 0..5 {
        // A = X @ X^T  ([m, m])
        helium_kernels::sgemm(false, true, m, m, n, 1.0, &x, &x, 0.0, &mut a_mat);
        // A^2 = A @ A  ([m, m])
        helium_kernels::sgemm(false, false, m, m, m, 1.0, &a_mat, &a_mat, 0.0, &mut a2_mat);
        // B = b*A + c*A^2
        for i in 0..m * m {
            b_mat[i] = B * a_mat[i] + C * a2_mat[i];
        }
        // X = a*X + B @ X
        helium_kernels::sgemm(false, false, m, n, m, 1.0, &b_mat, &x, 0.0, &mut bx);
        for i in 0..m * n {
            x[i] = A * x[i] + bx[i];
        }
    }

    if transposed {
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = x[c * rows + r];
            }
        }
        out
    } else {
        x
    }
}

/// Decoupled AdamW (and optional Hybrid Muon + AdamW) optimizer state holding moment buffers.
pub struct AdamW {
    /// Optimizer configuration.
    pub config: AdamWConfig,
    /// Completed optimizer step count.
    pub step: usize,
    /// First-moment buffers aligned with `Transformer::params()` (also stores Muon momentum).
    pub m: Vec<Vec<f32>>,
    /// Second-moment buffers aligned with `Transformer::params()`.
    pub v: Vec<Vec<f32>>,
}

impl AdamW {
    /// Allocate zero-initialized moment buffers matching `model`'s parameters.
    pub fn new(model: &Transformer, config: AdamWConfig) -> Self {
        let params = model.params();
        let m = params.iter().map(|p| vec![0.0; p.numel()]).collect();
        let v = params.iter().map(|p| vec![0.0; p.numel()]).collect();
        Self {
            config,
            step: 0,
            m,
            v,
        }
    }

    /// Compute the scheduled AdamW learning rate for the current step.
    pub fn current_lr(&self) -> f32 {
        let s = self.step as f32;
        let warmup = self.config.warmup_steps as f32;
        if self.config.warmup_steps > 0 && s < warmup {
            return self.config.lr * ((s + 1.0) / warmup);
        }
        let total = self.config.total_steps.max(self.config.warmup_steps + 1) as f32;
        match self.config.schedule {
            LrSchedule::Cosine => {
                let progress = ((s - warmup) / (total - warmup)).clamp(0.0, 1.0);
                let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
                self.config.min_lr + (self.config.lr - self.config.min_lr) * cosine
            }
            LrSchedule::Wsd { decay_fraction } => {
                let df = decay_fraction.clamp(0.01, 0.95);
                let decay_steps = ((total - warmup) * df).max(1.0);
                let decay_start = (total - decay_steps).max(warmup);
                if s < decay_start {
                    self.config.lr
                } else {
                    let progress = ((s - decay_start) / decay_steps).clamp(0.0, 1.0);
                    self.config.min_lr + (self.config.lr - self.config.min_lr) * (1.0 - progress.sqrt())
                }
            }
        }
    }

    /// Compute the scheduled Muon learning rate for the current step, tracking the same
    /// warmup and decay multiplier as [`AdamW::current_lr`].
    pub fn current_muon_lr(&self) -> f32 {
        if self.config.lr <= 0.0 {
            return 0.0;
        }
        self.config.muon_lr * (self.current_lr() / self.config.lr)
    }

    /// Apply one clipped AdamW (or Hybrid Muon + AdamW) update step across all parameters and
    /// return `(grad_norm, lr)`.
    pub fn step(&mut self, model: &mut Transformer, grads: &[Tensor]) -> (f32, f32) {
        self.step += 1;
        let lr = self.current_lr();
        let muon_lr = self.current_muon_lr();
        let bc1 = 1.0 - self.config.beta1.powi(self.step as i32);
        let bc2 = 1.0 - self.config.beta2.powi(self.step as i32);

        // Compute global L2 norm of gradients
        let mut sq_sum = 0.0f64;
        for g in grads {
            for &val in &g.data {
                sq_sum += (val as f64) * (val as f64);
            }
        }
        let grad_norm = sq_sum.sqrt() as f32;
        let grad_scale = if self.config.grad_clip > 0.0 && grad_norm > self.config.grad_clip {
            self.config.grad_clip / (grad_norm + 1e-6)
        } else {
            1.0
        };

        let has_untied_lm_head = model.lm_head.is_some();
        let use_muon = self.config.optimizer == OptimizerKind::Muon;
        let muon_beta = self.config.muon_momentum;

        let mut params = model.params_mut();
        let n_params = params.len();
        for (i, param) in params.iter_mut().enumerate() {
            // 2D Transformer hidden projection matrices (excludes index 0 = tok_embeddings,
            // final untied lm_head, and all 1D norms/biases).
            let is_hidden_2d = param.shape.len() == 2
                && i > 0
                && (!has_untied_lm_head || i + 1 < n_params);

            if use_muon && is_hidden_2d {
                let rows = param.shape[0];
                let cols = param.shape[1];
                let buf = &mut self.m[i];
                let g_data = &grads[i].data;
                let mut nesterov = vec![0.0f32; g_data.len()];
                for j in 0..g_data.len() {
                    let gj = g_data[j] * grad_scale;
                    buf[j] = muon_beta * buf[j] + gj;
                    nesterov[j] = gj + muon_beta * buf[j];
                }
                let ortho = newton_schulz_5(&nesterov, rows, cols);
                let aspect = ((rows as f32) / (cols as f32)).max(1.0).sqrt();
                let step_lr = muon_lr * aspect;
                let decay = 1.0 - muon_lr * self.config.weight_decay;
                for j in 0..param.data.len() {
                    param.data[j] = param.data[j] * decay - step_lr * ortho[j];
                }
            } else {
                // Do not apply weight decay to 1D norm/bias weights
                let wd = if param.shape.len() <= 1 {
                    0.0
                } else {
                    self.config.weight_decay
                };
                helium_kernels::adamw_step(
                    &mut param.data,
                    &grads[i].data,
                    &mut self.m[i],
                    &mut self.v[i],
                    lr,
                    self.config.beta1,
                    self.config.beta2,
                    self.config.eps,
                    wd,
                    bc1,
                    bc2,
                    grad_scale,
                );
            }
        }

        helium_kernels::invalidate_weights();
        (grad_norm, lr)
    }
}

/// Convenience wrapper for the Hybrid Muon + AdamW optimizer.
pub struct MuonAdamW {
    /// Underlying optimizer state (with `config.optimizer == OptimizerKind::Muon`).
    pub inner: AdamW,
}

impl MuonAdamW {
    /// Create a new Hybrid Muon + AdamW optimizer for `model`.
    pub fn new(model: &Transformer, mut config: AdamWConfig) -> Self {
        config.optimizer = OptimizerKind::Muon;
        Self {
            inner: AdamW::new(model, config),
        }
    }

    /// Return the current scheduled AdamW learning rate.
    pub fn current_lr(&self) -> f32 {
        self.inner.current_lr()
    }

    /// Return the current scheduled Muon learning rate.
    pub fn current_muon_lr(&self) -> f32 {
        self.inner.current_muon_lr()
    }

    /// Perform one Hybrid Muon + AdamW step, returning `(grad_norm, lr)`.
    pub fn step(&mut self, model: &mut Transformer, grads: &[Tensor]) -> (f32, f32) {
        self.inner.step(model, grads)
    }
}
