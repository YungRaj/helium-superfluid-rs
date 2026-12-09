//! AdamW optimizer with Cosine & Warmup-Stable-Decay (WSD) schedules, linear warmup, and global gradient clipping.

use crate::model::Transformer;
use crate::tensor::Tensor;

/// Learning rate schedule for AdamW optimization.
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

/// Hyperparameters for the `AdamW` optimizer.
#[derive(Clone, Debug)]
pub struct AdamWConfig {
    /// Peak learning rate.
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
        }
    }
}

/// Decoupled AdamW optimizer state holding first (`m`) and second (`v`) moment buffers.
pub struct AdamW {
    /// Optimizer configuration.
    pub config: AdamWConfig,
    /// Completed optimizer step count.
    pub step: usize,
    /// First-moment buffers aligned with `Transformer::params()`.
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

    /// Compute the scheduled learning rate for the current step.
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

    /// Perform one AdamW update step, returning `(grad_norm, lr)`.
    /// Apply one clipped AdamW update step across all parameters and return `(grad_norm, lr)`.
    pub fn step(&mut self, model: &mut Transformer, grads: &[Tensor]) -> (f32, f32) {
        self.step += 1;
        let lr = self.current_lr();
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

        let mut params = model.params_mut();
        for (i, param) in params.iter_mut().enumerate() {
            // Do not apply weight decay to 1D norm weights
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

        helium_kernels::invalidate_weights();
        (grad_norm, lr)
    }
}
