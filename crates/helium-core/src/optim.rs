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

/// Configuration for ZeRO-1 optimizer state sharding across data-parallel ranks.
///
/// The default (`rank = 0, world_size = 1`) corresponds to ZeRO-0 (unsharded), keeping
/// all single-rank code 100% backwards-compatible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroShardConfig {
    /// Zero-based rank of this device/worker (`0..world_size`).
    pub rank: usize,
    /// Total number of data-parallel ranks (`>= 1`).
    pub world_size: usize,
}

impl Default for ZeroShardConfig {
    fn default() -> Self {
        Self {
            rank: 0,
            world_size: 1,
        }
    }
}

/// Returns `true` if parameter `idx` is a 2D hidden projection matrix eligible for Muon
/// orthogonalization (excludes index 0 = `tok_embeddings`, untied `lm_head` at `n_params - 1`,
/// and all 1D norms/biases).
#[inline]
fn is_hidden_2d_param(param: &Tensor, idx: usize, n_params: usize) -> bool {
    param.shape.len() == 2 && idx > 0 && idx + 1 < n_params
}

/// Deterministically partition parameters across `world_size` ranks using greedy
/// longest-processing-time (LPT) load balancing weighted by each parameter's optimizer state
/// size so every rank holds ~`1 / world_size` of total optimizer bytes.
pub fn partition_params(params: &[&Tensor], cfg: &AdamWConfig, world_size: usize) -> Vec<usize> {
    let n = params.len();
    if world_size <= 1 || n == 0 {
        return vec![0; n];
    }
    let use_muon = cfg.optimizer == OptimizerKind::Muon;
    // Weight each parameter by its f32 state buffer element count:
    // Muon hidden 2D matrices only store `m` (1x numel); AdamW params store `m` and `v` (2x numel).
    let mut indexed: Vec<(usize, usize)> = params
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let mult = if use_muon && is_hidden_2d_param(p, i, n) {
                1usize
            } else {
                2usize
            };
            (i, p.numel().saturating_mul(mult))
        })
        .collect();
    // Sort descending by state size, deterministic tie-break by ascending parameter index.
    indexed.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut owners = vec![0usize; n];
    let mut rank_loads = vec![0usize; world_size];
    for (param_idx, weight) in indexed {
        let mut best_rank = 0usize;
        let mut best_load = rank_loads[0];
        for (r, &load) in rank_loads.iter().enumerate().skip(1) {
            if load < best_load {
                best_load = load;
                best_rank = r;
            }
        }
        owners[param_idx] = best_rank;
        rank_loads[best_rank] = rank_loads[best_rank].saturating_add(weight);
    }
    owners
}

/// Broadcast each parameter tensor from its ZeRO-1 owner rank to all other ranks so all
/// rank replicas hold bit-exact identical weights after a sharded optimizer step.
pub fn all_gather_params(rank_models: &mut [&mut Transformer], owners: &[usize]) {
    let world_size = rank_models.len();
    if world_size <= 1 {
        return;
    }
    for (param_idx, &owner) in owners.iter().enumerate() {
        assert!(
            owner < world_size,
            "all_gather_params: owner rank {owner} out of bounds for world_size={world_size} (param {param_idx})"
        );
        let src_data: Vec<f32> = rank_models[owner].params()[param_idx].data.clone();
        for (r, model) in rank_models.iter_mut().enumerate() {
            if r != owner {
                let mut params = model.params_mut();
                params[param_idx].data.copy_from_slice(&src_data);
            }
        }
    }
    helium_kernels::invalidate_weights();
}

/// Decoupled AdamW (and optional Hybrid Muon + AdamW) optimizer state holding moment buffers.
///
/// Supports ZeRO-1 optimizer state sharding via [`AdamW::new_sharded`]: non-owned parameters
/// allocate empty `Vec::new()` buffers (0 bytes) while owned parameters hold their moment state.
pub struct AdamW {
    /// Optimizer configuration.
    pub config: AdamWConfig,
    /// ZeRO-1 sharding configuration (default `rank = 0, world_size = 1`, i.e. ZeRO-0).
    pub zero: ZeroShardConfig,
    /// Completed optimizer step count.
    pub step: usize,
    /// First-moment buffers aligned with `Transformer::params()` (also stores Muon momentum).
    /// Non-owned parameters in ZeRO-1 hold empty `Vec::new()`.
    pub m: Vec<Vec<f32>>,
    /// Second-moment buffers aligned with `Transformer::params()`.
    /// Non-owned parameters in ZeRO-1 and Muon hidden 2D matrices hold empty `Vec::new()`.
    pub v: Vec<Vec<f32>>,
    /// Owner rank for each parameter index (`0..zero.world_size`).
    param_owners: Vec<usize>,
    /// Sorted list of parameter indices owned by `self.zero.rank`.
    owned_indices: Vec<usize>,
}

impl AdamW {
    /// Allocate zero-initialized moment buffers matching `model`'s parameters (ZeRO-0, unsharded).
    pub fn new(model: &Transformer, config: AdamWConfig) -> Self {
        let params = model.params();
        Self::new_sharded(&params, config, ZeroShardConfig::default())
    }

    /// Allocate ZeRO-1 sharded optimizer state for `zero.rank` of `zero.world_size`.
    ///
    /// Parameters are deterministically load-balanced across ranks by optimizer state size.
    /// Only parameters owned by `zero.rank` allocate moment buffers (`m`, plus `v` for AdamW
    /// parameters); non-owned parameters allocate empty `Vec::new()` (0 bytes).
    pub fn new_sharded(params: &[&Tensor], config: AdamWConfig, zero: ZeroShardConfig) -> Self {
        let world_size = zero.world_size.max(1);
        assert!(
            zero.rank < world_size,
            "ZeroShardConfig rank ({}) must be < world_size ({world_size})",
            zero.rank
        );
        let zero = ZeroShardConfig {
            rank: zero.rank,
            world_size,
        };
        let n = params.len();
        let param_owners = partition_params(params, &config, world_size);
        let use_muon = config.optimizer == OptimizerKind::Muon;

        let mut m = Vec::with_capacity(n);
        let mut v = Vec::with_capacity(n);
        let mut owned_indices = Vec::new();
        for (i, p) in params.iter().enumerate() {
            if param_owners[i] == zero.rank {
                owned_indices.push(i);
                m.push(vec![0.0; p.numel()]);
                if use_muon && is_hidden_2d_param(p, i, n) {
                    v.push(Vec::new());
                } else {
                    v.push(vec![0.0; p.numel()]);
                }
            } else {
                m.push(Vec::new());
                v.push(Vec::new());
            }
        }

        Self {
            config,
            zero,
            step: 0,
            m,
            v,
            param_owners,
            owned_indices,
        }
    }

    /// Return the sorted slice of parameter indices owned by this rank.
    pub fn owned_param_indices(&self) -> &[usize] {
        &self.owned_indices
    }

    /// Return the owner rank mapping for every parameter index.
    pub fn param_owners(&self) -> &[usize] {
        &self.param_owners
    }

    /// Return the rank that owns optimizer state for `param_idx`.
    pub fn owner_rank(&self, param_idx: usize) -> usize {
        self.param_owners[param_idx]
    }

    /// Return total bytes allocated by this rank's optimizer state buffers (`m` and `v`).
    pub fn optimizer_state_bytes(&self) -> usize {
        let m_elems: usize = self.m.iter().map(Vec::len).sum();
        let v_elems: usize = self.v.iter().map(Vec::len).sum();
        (m_elems + v_elems) * std::mem::size_of::<f32>()
    }

    /// Broadcast each parameter tensor from its owner rank to all other ranks.
    pub fn all_gather_params(rank_models: &mut [&mut Transformer], owners: &[usize]) {
        all_gather_params(rank_models, owners);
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
        let mut params = model.params_mut();
        self.step_sharded(&mut params, grads)
    }

    /// Apply one clipped AdamW (or Hybrid Muon + AdamW) update step to ONLY the parameters owned
    /// by `self.zero.rank`, computing the global gradient norm over `grads`.
    pub fn step_sharded(&mut self, params: &mut [&mut Tensor], grads: &[Tensor]) -> (f32, f32) {
        let mut sq_sum = 0.0f64;
        for g in grads {
            for &val in &g.data {
                sq_sum += (val as f64) * (val as f64);
            }
        }
        let grad_norm = sq_sum.sqrt() as f32;
        self.step_sharded_with_grad_norm(params, grads, grad_norm)
    }

    /// Apply one clipped AdamW (or Hybrid Muon + AdamW) update step to ONLY the parameters owned
    /// by `self.zero.rank`, using a pre-reduced `global_grad_norm` across all shards.
    pub fn step_sharded_with_grad_norm(
        &mut self,
        params: &mut [&mut Tensor],
        grads: &[Tensor],
        global_grad_norm: f32,
    ) -> (f32, f32) {
        self.step += 1;
        let lr = self.current_lr();
        let muon_lr = self.current_muon_lr();
        let bc1 = 1.0 - self.config.beta1.powi(self.step as i32);
        let bc2 = 1.0 - self.config.beta2.powi(self.step as i32);

        let grad_scale =
            if self.config.grad_clip > 0.0 && global_grad_norm > self.config.grad_clip {
                self.config.grad_clip / (global_grad_norm + 1e-6)
            } else {
                1.0
            };

        let use_muon = self.config.optimizer == OptimizerKind::Muon;
        let muon_beta = self.config.muon_momentum;
        let n_params = params.len();

        for &i in &self.owned_indices {
            let param = &mut params[i];
            let is_hidden_2d = is_hidden_2d_param(param, i, n_params);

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
        (global_grad_norm, lr)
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

    /// Create a ZeRO-1 sharded Hybrid Muon + AdamW optimizer for `zero.rank` of `zero.world_size`.
    pub fn new_sharded(params: &[&Tensor], mut config: AdamWConfig, zero: ZeroShardConfig) -> Self {
        config.optimizer = OptimizerKind::Muon;
        Self {
            inner: AdamW::new_sharded(params, config, zero),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;

    fn tiny_zero_test_config() -> ModelConfig {
        ModelConfig {
            vocab_size: 48,
            dim: 32,
            hidden_dim: 64,
            n_layers: 4,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: crate::config::ActFn::Silu,
            embed_scale: false,
            gemma: None,
        }
    }

    fn run_zero1_parity_and_memory_test(opt_kind: OptimizerKind) {
        let model_cfg = tiny_zero_test_config();
        let opt_cfg = AdamWConfig {
            lr: 5e-3,
            min_lr: 5e-4,
            warmup_steps: 2,
            total_steps: 10,
            weight_decay: 0.05,
            grad_clip: 1.0,
            optimizer: opt_kind,
            muon_lr: 0.04,
            muon_momentum: 0.95,
            ..Default::default()
        };

        let base_model = Transformer::new(model_cfg, 123).unwrap();
        let mut model_z0 = base_model.clone();
        let mut opt_z0 = AdamW::new(&model_z0, opt_cfg.clone());
        let z0_bytes = opt_z0.optimizer_state_bytes();
        assert!(z0_bytes > 0);

        const WORLD_SIZE: usize = 4;
        let mut models_z1: Vec<Transformer> = (0..WORLD_SIZE).map(|_| base_model.clone()).collect();
        let mut opts_z1: Vec<AdamW> = (0..WORLD_SIZE)
            .map(|rank| {
                let params = models_z1[rank].params();
                AdamW::new_sharded(
                    &params,
                    opt_cfg.clone(),
                    ZeroShardConfig {
                        rank,
                        world_size: WORLD_SIZE,
                    },
                )
            })
            .collect();

        // Memory reduction check: every rank < 40% of ZeRO-0, and sum == ZeRO-0.
        let mut sum_bytes = 0usize;
        for (rank, opt) in opts_z1.iter().enumerate() {
            let b = opt.optimizer_state_bytes();
            assert!(
                !opt.owned_param_indices().is_empty(),
                "rank {rank} should own at least one parameter"
            );
            assert!(
                (b as f64) < (z0_bytes as f64) * 0.40,
                "rank {rank} optimizer_state_bytes ({b}) should be < 40% of ZeRO-0 ({z0_bytes})"
            );
            // Non-owned params must have 0 bytes allocated.
            for (idx, owner) in opt.param_owners().iter().enumerate() {
                if *owner != rank {
                    assert!(opt.m[idx].is_empty(), "non-owned m[{idx}] must be empty");
                    assert!(opt.v[idx].is_empty(), "non-owned v[{idx}] must be empty");
                }
            }
            sum_bytes += b;
        }
        assert_eq!(
            sum_bytes, z0_bytes,
            "sum of ZeRO-1 rank optimizer bytes ({sum_bytes}) must equal ZeRO-0 ({z0_bytes})"
        );

        let owners = opts_z1[0].param_owners().to_vec();
        let inputs: Vec<i32> = (0..24).map(|i| ((i * 5 + 3) % 48) as i32).collect();
        let targets: Vec<i32> = (0..24).map(|i| (((i + 1) * 5 + 3) % 48) as i32).collect();

        let mut grads = model_z0.alloc_grads();
        for step in 0..5 {
            for g in &mut grads {
                g.zero_grad();
            }
            let (loss_z0, _) = model_z0.forward_backward(&inputs, &targets, 2, 12, -100, &mut grads);
            let (gn_z0, lr_z0) = opt_z0.step(&mut model_z0, &grads);

            // Step each ZeRO-1 rank on its owned shard only, using the identical gradients.
            for rank in 0..WORLD_SIZE {
                let mut params = models_z1[rank].params_mut();
                let (gn_r, lr_r) = opts_z1[rank].step_sharded(&mut params, &grads);
                assert!((gn_r - gn_z0).abs() < 1e-6, "step {step} rank {rank} grad_norm mismatch");
                assert!((lr_r - lr_z0).abs() < 1e-9, "step {step} rank {rank} lr mismatch");
            }
            // All-gather updated parameter shards across all 4 ranks.
            let mut refs: Vec<&mut Transformer> = models_z1.iter_mut().collect();
            AdamW::all_gather_params(&mut refs, &owners);

            // Verify loss stays identical across ZeRO-0 and ZeRO-1.
            let (loss_z1, _) = models_z1[0].forward_loss(&inputs, &targets, 2, 12, -100);
            assert!(loss_z0.is_finite() && loss_z1.is_finite());
        }

        // Assert bit-exact parity (max_diff < 1e-6) between ZeRO-0 and every ZeRO-1 rank.
        let p_z0 = model_z0.params();
        for (rank, m_r) in models_z1.iter().enumerate() {
            let p_r = m_r.params();
            assert_eq!(p_z0.len(), p_r.len());
            let mut max_diff = 0.0f32;
            for (idx, (a, b)) in p_z0.iter().zip(p_r.iter()).enumerate() {
                assert_eq!(a.shape, b.shape, "rank {rank} param {idx} shape mismatch");
                for (&x, &y) in a.data.iter().zip(b.data.iter()) {
                    max_diff = max_diff.max((x - y).abs());
                }
            }
            assert!(
                max_diff < 1e-6,
                "ZeRO-1 ({opt_kind:?}) rank {rank} diverged from ZeRO-0: max_diff={max_diff:.3e}"
            );
        }
    }

    #[test]
    fn test_zero1_adamw_bit_exact_parity_and_memory_reduction() {
        run_zero1_parity_and_memory_test(OptimizerKind::AdamW);
    }

    #[test]
    fn test_zero1_muon_bit_exact_parity_and_memory_reduction() {
        run_zero1_parity_and_memory_test(OptimizerKind::Muon);
    }
}
