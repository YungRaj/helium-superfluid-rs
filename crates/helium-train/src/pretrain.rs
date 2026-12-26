//! Causal language-model pretraining (single-GPU, multi-GPU DDP, and host fallback) and CUDA selftests.

use crate::dataset::{restore_rng_state, BatchSource, DatasetCursor, IGNORE_INDEX};
use crate::TrainConfig;
use helium_core::checkpoint::{load_checkpoint, save_checkpoint};
use helium_core::optim::{partition_params, ZeroShardConfig};
use helium_core::{
    compute_doc_ids_batch, AdamW, AdamWConfig, ModelConfig, OptimizerKind, Rng, Tensor, Transformer,
};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn cursor_path_for(ckpt: &Path) -> PathBuf {
    ckpt.with_extension("cursor.json")
}

fn update_ema_weights(ema: &mut Option<Vec<Vec<f32>>>, model: &Transformer, decay: f32) {
    let params = model.params();
    match ema {
        None => {
            *ema = Some(params.iter().map(|p| p.data.clone()).collect());
        }
        Some(shadow) => {
            let one_minus = 1.0 - decay;
            for (s, p) in shadow.iter_mut().zip(params.iter()) {
                for (sv, &pv) in s.iter_mut().zip(p.data.iter()) {
                    *sv = decay * (*sv) + one_minus * pv;
                }
            }
        }
    }
}

fn compute_doc_ids_i32(inputs: &[i32], batch_size: usize, seq_len: usize, eos_id: i32) -> Vec<i32> {
    compute_doc_ids_batch(inputs, batch_size, seq_len, eos_id)
        .into_iter()
        .map(|d| d as i32)
        .collect()
}

/// Multi-rank ZeRO-1 Data-Parallel coordinator.
///
/// Replicates model weights across `world_size` ranks while sharding optimizer state
/// (`AdamW` / `Muon` moments) so each rank only allocates and updates its owned parameter
/// shard (~`1 / world_size` of total optimizer memory).
pub struct Zero1DdpCoordinator {
    /// Number of data-parallel ranks (`>= 1`).
    pub world_size: usize,
    /// Parameter-index -> owner-rank mapping shared across all ranks.
    pub param_owners: Vec<usize>,
    /// Model replicas (one per rank); kept bit-exact synchronized after every step.
    pub models: Vec<Transformer>,
    /// Sharded optimizers (one per rank); rank `r` holds state only for `param_owners[i] == r`.
    pub optimizers: Vec<AdamW>,
    /// Per-rank gradient buffers.
    pub grads: Vec<Vec<Tensor>>,
}

impl Zero1DdpCoordinator {
    /// Initialize a `world_size`-rank ZeRO-1 coordinator from a base `Transformer` and `AdamWConfig`.
    pub fn new(base_model: Transformer, opt_cfg: AdamWConfig, world_size: usize) -> Self {
        let world_size = world_size.max(1);
        let mut models = Vec::with_capacity(world_size);
        for _ in 1..world_size {
            models.push(base_model.clone());
        }
        models.insert(0, base_model);

        let optimizers: Vec<AdamW> = (0..world_size)
            .map(|rank| {
                let params = models[rank].params();
                AdamW::new_sharded(
                    &params,
                    opt_cfg.clone(),
                    ZeroShardConfig { rank, world_size },
                )
            })
            .collect();
        let param_owners = optimizers[0].param_owners().to_vec();
        let grads: Vec<Vec<Tensor>> = models.iter().map(Transformer::alloc_grads).collect();

        Self {
            world_size,
            param_owners,
            models,
            optimizers,
            grads,
        }
    }

    /// Initialize a `world_size`-rank ZeRO-1 coordinator from a resumed model and full (ZeRO-0)
    /// optimizer state, sharding each parameter's moments onto its assigned owner rank.
    pub fn from_resumed(base_model: Transformer, full_opt: &AdamW, world_size: usize) -> Self {
        let mut coord = Self::new(base_model, full_opt.config.clone(), world_size);
        for (rank, opt) in coord.optimizers.iter_mut().enumerate() {
            opt.step = full_opt.step;
            for &idx in opt.owned_param_indices().to_vec().iter() {
                if full_opt.m[idx].len() == opt.m[idx].len() {
                    opt.m[idx].copy_from_slice(&full_opt.m[idx]);
                }
                if full_opt.v[idx].len() == opt.v[idx].len() {
                    opt.v[idx].copy_from_slice(&full_opt.v[idx]);
                }
            }
            let _ = rank;
        }
        coord
    }

    /// Return the optimizer state bytes allocated on each rank.
    pub fn per_rank_optimizer_bytes(&self) -> Vec<usize> {
        self.optimizers
            .iter()
            .map(AdamW::optimizer_state_bytes)
            .collect()
    }

    /// Return the total optimizer state bytes across all ranks (equals ZeRO-0 optimizer bytes).
    pub fn total_optimizer_bytes(&self) -> usize {
        self.optimizers.iter().map(AdamW::optimizer_state_bytes).sum()
    }

    /// Return the peak (maximum) optimizer state bytes held by any single rank.
    pub fn max_rank_optimizer_bytes(&self) -> usize {
        self.optimizers
            .iter()
            .map(AdamW::optimizer_state_bytes)
            .max()
            .unwrap_or(0)
    }

    /// Return the optimizer memory reduction factor (`ZeRO-0 bytes / peak per-rank bytes`).
    pub fn optimizer_vram_reduction(&self) -> f64 {
        let max_b = self.max_rank_optimizer_bytes();
        if max_b == 0 {
            1.0
        } else {
            self.total_optimizer_bytes() as f64 / max_b as f64
        }
    }

    /// Print the exact optimizer VRAM savings achieved by ZeRO-1 across `world_size` ranks.
    pub fn log_vram_savings(&self) {
        let total = self.total_optimizer_bytes();
        let max_b = self.max_rank_optimizer_bytes();
        let avg_b = total as f64 / self.world_size.max(1) as f64;
        let reduction = self.optimizer_vram_reduction();
        println!(
            "[Helium Pretrain] ZeRO-1 across {} ranks: {:.1}x smaller optimizer state per device ({:.2} MB/rank avg, {:.2} MB/rank peak vs {:.2} MB ZeRO-0)",
            self.world_size,
            reduction,
            avg_b / (1024.0 * 1024.0),
            max_b as f64 / (1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0),
        );
    }

    /// Perform reduce-scatter gradient averaging across ranks, step each rank's sharded
    /// `AdamW`/`Muon` optimizer on its owned parameter shard only, and all-gather updated
    /// parameters so all rank replicas stay bit-exact synchronized.
    pub fn reduce_scatter_and_step(&mut self) -> (f32, f32) {
        let world_size = self.world_size;
        let inv_world = 1.0f32 / world_size as f32;
        let n_params = self.param_owners.len();

        // 1. Reduce-scatter: accumulate and average each parameter's gradient onto its owner rank.
        for param_idx in 0..n_params {
            let owner = self.param_owners[param_idx];
            let len = self.grads[owner][param_idx].data.len();
            let mut sum = vec![0.0f32; len];
            for rank in 0..world_size {
                let g = &self.grads[rank][param_idx].data;
                for j in 0..len {
                    sum[j] += g[j];
                }
            }
            if world_size > 1 {
                for v in &mut sum {
                    *v *= inv_world;
                }
            }
            self.grads[owner][param_idx].data = sum;
        }

        // 2. Global gradient norm all-reduce (scalar sum of squared norms across owned shards).
        let mut global_sq_sum = 0.0f64;
        for rank in 0..world_size {
            for &param_idx in self.optimizers[rank].owned_param_indices() {
                for &val in &self.grads[rank][param_idx].data {
                    global_sq_sum += (val as f64) * (val as f64);
                }
            }
        }
        let global_grad_norm = global_sq_sum.sqrt() as f32;

        // 3. Sharded optimizer step: each rank updates ONLY its owned parameters.
        let mut lr = 0.0f32;
        for rank in 0..world_size {
            let mut params = self.models[rank].params_mut();
            let (_, rank_lr) = self.optimizers[rank].step_sharded_with_grad_norm(
                &mut params,
                &self.grads[rank],
                global_grad_norm,
            );
            lr = rank_lr;
        }

        // 4. All-gather updated parameter shards so all ranks hold bit-exact identical weights.
        let mut model_refs: Vec<&mut Transformer> = self.models.iter_mut().collect();
        AdamW::all_gather_params(&mut model_refs, &self.param_owners);

        (global_grad_norm, lr)
    }

    /// Execute one full multi-rank ZeRO-1 DDP training step on CPU:
    /// sample `world_size * per_rank_accum` micro-batches, run forward/backward per rank,
    /// reduce-scatter gradients, step each sharded optimizer, and all-gather updated weights.
    ///
    /// Returns `(mean_loss, grad_norm, lr)`.
    #[allow(clippy::too_many_arguments)]
    pub fn train_step<D: BatchSource>(
        &mut self,
        dataset: &D,
        batch_size: usize,
        seq_len: usize,
        per_rank_accum: usize,
        doc_mask: bool,
        eos_id: i32,
        grad_checkpoint: bool,
        rng: &mut Rng,
    ) -> (f32, f32, f32) {
        let per_rank_accum = per_rank_accum.max(1);
        let mut total_loss = 0.0f32;

        for rank in 0..self.world_size {
            for g in &mut self.grads[rank] {
                g.zero_grad();
            }
            let mut rank_loss = 0.0f32;
            for _ in 0..per_rank_accum {
                let (inputs, targets) = dataset.sample_batch(batch_size, seq_len, rng);
                let doc_ids_buf = if doc_mask {
                    Some(compute_doc_ids_batch(&inputs, batch_size, seq_len, eos_id))
                } else {
                    None
                };
                let doc_ids = doc_ids_buf.as_deref();
                let (loss, _) = if grad_checkpoint {
                    self.models[rank].forward_backward_checkpointed_masked(
                        &inputs,
                        &targets,
                        batch_size,
                        seq_len,
                        IGNORE_INDEX,
                        doc_ids,
                        &mut self.grads[rank],
                    )
                } else {
                    self.models[rank].forward_train_masked(
                        &inputs,
                        &targets,
                        batch_size,
                        seq_len,
                        IGNORE_INDEX,
                        doc_ids,
                        &mut self.grads[rank],
                    )
                };
                rank_loss += loss / per_rank_accum as f32;
            }
            if per_rank_accum > 1 {
                let inv = 1.0f32 / per_rank_accum as f32;
                for g in &mut self.grads[rank] {
                    for v in &mut g.data {
                        *v *= inv;
                    }
                }
            }
            total_loss += rank_loss / self.world_size as f32;
        }

        let (grad_norm, lr) = self.reduce_scatter_and_step();
        (total_loss, grad_norm, lr)
    }

    /// Reconstruct a full (ZeRO-0) `AdamW` optimizer state by gathering each parameter's
    /// moment buffers from its owner rank (used for portable `.hsf` checkpoint saving).
    pub fn gather_full_optimizer(&self) -> AdamW {
        let mut full = AdamW::new(&self.models[0], self.optimizers[0].config.clone());
        full.step = self.optimizers[0].step;
        for (param_idx, &owner) in self.param_owners.iter().enumerate() {
            let src = &self.optimizers[owner];
            if src.m[param_idx].len() == full.m[param_idx].len() {
                full.m[param_idx].copy_from_slice(&src.m[param_idx]);
            }
            if src.v[param_idx].len() == full.v[param_idx].len() {
                full.v[param_idx].copy_from_slice(&src.v[param_idx]);
            }
        }
        full
    }
}

/// Run causal language-model pretraining using `CudaDeviceTrainer` (when available) or host `AdamW`/`MuonAdamW`.
pub fn train_pretrain<D: BatchSource>(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    dataset: &D,
) -> Result<Transformer, String> {
    if train_cfg.zero_stage > 1 {
        return Err(format!(
            "Unsupported zero_stage {} (expected 0 or 1)",
            train_cfg.zero_stage
        ));
    }
    let mut opt_cfg = AdamWConfig {
        lr: train_cfg.lr,
        min_lr: train_cfg.min_lr,
        weight_decay: train_cfg.weight_decay,
        grad_clip: train_cfg.grad_clip,
        warmup_steps: train_cfg.warmup_steps,
        total_steps: train_cfg.steps,
        schedule: train_cfg.schedule,
        optimizer: train_cfg.optimizer,
        muon_lr: train_cfg.muon_lr,
        muon_momentum: train_cfg.muon_momentum,
        ..Default::default()
    };

    let (mut model, mut opt) = if let Some(ref resume) = train_cfg.resume_from {
        let (m, _) = load_checkpoint(resume, None)?;
        let mut o = AdamW::new(&m, opt_cfg.clone());
        let (m2, step) = load_checkpoint(resume, Some(&mut o))?;
        o.step = step;
        opt_cfg.total_steps = train_cfg.steps.max(step + 1);
        o.config = opt_cfg;
        (m2, o)
    } else {
        let m = Transformer::new(model_cfg, train_cfg.seed)?;
        let o = AdamW::new(&m, opt_cfg);
        (m, o)
    };

    let mut grads = model.alloc_grads();
    let mut rng = Rng::new(train_cfg.seed ^ 0x5555_aaaa);
    let devices = if train_cfg.devices.is_empty() {
        vec![0usize]
    } else {
        train_cfg.devices.clone()
    };

    let mut cuda_trainers: Vec<helium_kernels::CudaDeviceTrainer> = Vec::new();
    if helium_kernels::cuda_available() && model.config.is_cuda_trainer_compatible() {
        if train_cfg.z_loss > 0.0 && train_cfg.z_loss.is_finite() {
            unsafe {
                std::env::set_var("HSF_Z_LOSS", format!("{}", train_cfg.z_loss));
            }
        } else {
            unsafe {
                std::env::remove_var("HSF_Z_LOSS");
            }
        }
        if train_cfg.fp8 {
            unsafe {
                std::env::set_var("HSF_FP8_GEMM", "1");
            }
        }
        let use_zero1_gpu = train_cfg.zero_stage == 1 && devices.len() > 1;
        let zero_world_size = if use_zero1_gpu { devices.len() } else { 1 };
        for (rank, &dev_id) in devices.iter().enumerate() {
            let zero_rank = if use_zero1_gpu { rank } else { 0 };
            match create_cuda_trainer_zero1(
                &model,
                &opt,
                train_cfg.batch_size * train_cfg.seq_len,
                dev_id as i32,
                train_cfg.grad_checkpoint,
                zero_rank,
                zero_world_size,
            ) {
                Some(ct) => cuda_trainers.push(ct),
                None => {
                    if devices.len() > 1 {
                        return Err(format!("Failed to initialize CUDA trainer on device {dev_id}"));
                    }
                    break;
                }
            }
        }
    }
    if cuda_trainers.len() > 1 {
        println!(
            "[Helium Pretrain] Multi-GPU DDP active on {} devices {:?} (grad_checkpoint={}, zero_stage={})",
            cuda_trainers.len(),
            devices,
            train_cfg.grad_checkpoint,
            train_cfg.zero_stage
        );
        if train_cfg.zero_stage == 1 {
            let gpu_per_rank: Vec<usize> = cuda_trainers.iter().map(|ct| ct.opt_bytes()).collect();
            let gpu_total_b: usize = gpu_per_rank.iter().sum();
            let (total_b, max_b) = if gpu_total_b > 0 {
                let gpu_max_b = gpu_per_rank.iter().copied().max().unwrap_or(1);
                (gpu_total_b, gpu_max_b)
            } else {
                let params = model.params();
                let owners = partition_params(&params, &opt.config, cuda_trainers.len());
                let mut per_rank_bytes = vec![0usize; cuda_trainers.len()];
                let use_muon = opt.config.optimizer == OptimizerKind::Muon;
                let n_params = params.len();
                for (i, p) in params.iter().enumerate() {
                    let is_h2d = p.shape.len() == 2 && i > 0 && i + 1 < n_params;
                    let mult = if use_muon && is_h2d { 1 } else { 2 };
                    per_rank_bytes[owners[i]] += p.numel() * mult * std::mem::size_of::<f32>();
                }
                let tb: usize = per_rank_bytes.iter().sum();
                let mb: usize = per_rank_bytes.iter().copied().max().unwrap_or(1);
                (tb, mb)
            };
            let avg_b = total_b as f64 / cuda_trainers.len() as f64;
            let factor = total_b as f64 / max_b.max(1) as f64;
            println!(
                "[Helium Pretrain] GPU-resident ZeRO-1 across {} GPUs: {:.2}x smaller optimizer VRAM per GPU ({:.2} MB/GPU avg, {:.2} MB/GPU peak vs {:.2} MB ZeRO-0)",
                cuda_trainers.len(),
                factor,
                avg_b / (1024.0 * 1024.0),
                max_b as f64 / (1024.0 * 1024.0),
                total_b as f64 / (1024.0 * 1024.0),
            );
        }
    } else if cuda_trainers.len() == 1 {
        println!(
            "[Helium Pretrain] GPU-resident CUDA trainer active on device {} (zero per-op PCIe copies, grad_checkpoint={})",
            cuda_trainers[0].device_id(),
            train_cfg.grad_checkpoint
        );
    }

    // Host multi-rank ZeRO-1 DDP coordinator when CUDA is not active and zero_stage == 1 with >1 devices.
    let mut zero1_coord: Option<Zero1DdpCoordinator> =
        if cuda_trainers.is_empty() && train_cfg.zero_stage == 1 && devices.len() > 1 {
            let coord = Zero1DdpCoordinator::from_resumed(model.clone(), &opt, devices.len());
            coord.log_vram_savings();
            Some(coord)
        } else {
            None
        };

    let n_dev = if cuda_trainers.len() > 1 {
        cuda_trainers.len()
    } else if let Some(ref coord) = zero1_coord {
        coord.world_size
    } else {
        1
    };
    let per_dev_accum = (train_cfg.grad_accum_steps + n_dev - 1) / n_dev;
    let total_micro_batches = if n_dev > 1 {
        per_dev_accum * n_dev
    } else {
        train_cfg.grad_accum_steps
    };
    let tokens_per_step = train_cfg.batch_size * train_cfg.seq_len * total_micro_batches;

    let opt_label = match train_cfg.optimizer {
        OptimizerKind::AdamW => "adamw",
        OptimizerKind::Muon => "muon",
    };
    let param_count = model.config.param_count();
    println!(
        "[Helium Pretrain] params={} | steps={} | tok/step={} | seq_len={} | opt={} | doc_mask={} | zero_stage={} | z_loss={:.1e} | spike_mult={:.1} | ema={:.4}",
        param_count,
        train_cfg.steps,
        tokens_per_step,
        train_cfg.seq_len,
        opt_label,
        train_cfg.doc_mask,
        train_cfg.zero_stage,
        train_cfg.z_loss,
        train_cfg.spike_mult,
        train_cfg.ema_decay
    );

    let start_step = opt.step;
    if start_step > 0 {
        // Prefer exact O(1) cursor restore from `<resume>.cursor.json` when available; fall back
        // to fast-forwarding for legacy checkpoints without a cursor file.
        let mut restored_cursor = false;
        if let Some(ref resume) = train_cfg.resume_from {
            let primary = cursor_path_for(resume);
            let fallback = PathBuf::from(format!("{}.cursor.json", resume.display()));
            let found = if primary.is_file() {
                Some(primary)
            } else if fallback.is_file() {
                Some(fallback)
            } else {
                None
            };
            if let Some(cpath) = found {
                match DatasetCursor::load(&cpath) {
                    Ok(cursor) => {
                        dataset.restore_cursor(&cursor);
                        rng = restore_rng_state(cursor.rng_state);
                        restored_cursor = true;
                        println!(
                            "[Helium Pretrain] resumed at step {start_step}: restored exact dataset cursor from {} (epoch={})",
                            cpath.display(),
                            cursor.epoch
                        );
                    }
                    Err(e) => {
                        println!(
                            "[Helium Pretrain] warning: failed to load cursor {} ({e}); falling back to fast-forward",
                            cpath.display()
                        );
                    }
                }
            }
        }
        if !restored_cursor {
            let t_ff = Instant::now();
            for _ in 0..start_step * total_micro_batches {
                let _ = dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
            }
            println!(
                "[Helium Pretrain] resumed at step {start_step}: fast-forwarded data stream in {:.1}s",
                t_ff.elapsed().as_secs_f32()
            );
        }
    }
    let mut best_val_loss = f32::INFINITY;
    let metrics_path = train_cfg.checkpoint_out.with_extension("metrics.jsonl");
    let best_path = train_cfg.checkpoint_out.with_extension("best.hsf");
    let cursor_path = cursor_path_for(&train_cfg.checkpoint_out);

    let mut ema_gnorm = 0.0f32;
    let mut skipped_spikes = 0usize;
    let use_ema = train_cfg.ema_decay > 0.0 && train_cfg.ema_decay < 1.0;
    let ema_start_step = (train_cfg.steps * 7) / 10;
    let ema_gpu_interval = train_cfg.eval_every.max(10);
    let mut ema_weights: Option<Vec<Vec<f32>>> = None;

    for step in (start_step + 1)..=train_cfg.steps {
        let t0 = Instant::now();
        let mut total_loss = 0.0f32;
        let mut zero1_step_out: Option<(f32, f32)> = None;
        if let Some(ref mut coord) = zero1_coord {
            let (loss, gn, lr) = coord.train_step(
                dataset,
                train_cfg.batch_size,
                train_cfg.seq_len,
                per_dev_accum,
                train_cfg.doc_mask,
                train_cfg.eos_id,
                train_cfg.grad_checkpoint,
                &mut rng,
            );
            total_loss = loss;
            zero1_step_out = Some((gn, lr));
        } else if cuda_trainers.len() == 1 {
            // Single-GPU fast path (zero thread/allreduce overhead).
            let ct = &cuda_trainers[0];
            ct.zero_grad();
            for _ in 0..train_cfg.grad_accum_steps {
                let (inputs, targets) =
                    dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
                let doc_ids_buf = if train_cfg.doc_mask {
                    Some(compute_doc_ids_i32(
                        &inputs,
                        train_cfg.batch_size,
                        train_cfg.seq_len,
                        train_cfg.eos_id,
                    ))
                } else {
                    None
                };
                let (loss, _) = ct.forward_backward_masked(
                    &inputs,
                    &targets,
                    doc_ids_buf.as_deref(),
                    train_cfg.batch_size,
                    train_cfg.seq_len,
                    IGNORE_INDEX,
                );
                total_loss += loss / train_cfg.grad_accum_steps as f32;
            }
        } else if cuda_trainers.len() > 1 {
            // Multi-GPU DDP: shard micro-batches across devices in parallel, then allreduce gradients.
            let mut dev_batches: Vec<Vec<(Vec<i32>, Vec<i32>)>> = Vec::with_capacity(n_dev);
            for _ in 0..n_dev {
                let mut b = Vec::with_capacity(per_dev_accum);
                for _ in 0..per_dev_accum {
                    b.push(dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng));
                }
                dev_batches.push(b);
            }
            let mut dev_losses = vec![0.0f32; n_dev];
            let bs = train_cfg.batch_size;
            let sl = train_cfg.seq_len;
            let use_doc_mask = train_cfg.doc_mask;
            let eos_id = train_cfg.eos_id;
            std::thread::scope(|s| {
                for ((ct, batches), loss_slot) in cuda_trainers
                    .iter()
                    .zip(dev_batches.iter())
                    .zip(dev_losses.iter_mut())
                {
                    s.spawn(move || {
                        ct.zero_grad();
                        let mut acc = 0.0f32;
                        for (inputs, targets) in batches {
                            let doc_ids_buf = if use_doc_mask {
                                Some(compute_doc_ids_i32(inputs, bs, sl, eos_id))
                            } else {
                                None
                            };
                            let (loss, _) = ct.forward_backward_masked(
                                inputs,
                                targets,
                                doc_ids_buf.as_deref(),
                                bs,
                                sl,
                                IGNORE_INDEX,
                            );
                            acc += loss / per_dev_accum as f32;
                        }
                        *loss_slot = acc;
                    });
                }
            });
            total_loss = dev_losses.iter().sum::<f32>() / n_dev as f32;
            if !helium_kernels::CudaDeviceTrainer::allreduce_grads(&cuda_trainers) {
                return Err("Multi-GPU gradient allreduce failed".into());
            }
        } else {
            for g in &mut grads {
                g.zero_grad();
            }
            for _ in 0..train_cfg.grad_accum_steps {
                let (inputs, targets) =
                    dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
                let doc_ids_buf = if train_cfg.doc_mask {
                    Some(compute_doc_ids_batch(
                        &inputs,
                        train_cfg.batch_size,
                        train_cfg.seq_len,
                        train_cfg.eos_id,
                    ))
                } else {
                    None
                };
                let doc_ids = doc_ids_buf.as_deref();
                let (loss, _) = if train_cfg.grad_checkpoint {
                    model.forward_backward_checkpointed_masked(
                        &inputs,
                        &targets,
                        train_cfg.batch_size,
                        train_cfg.seq_len,
                        IGNORE_INDEX,
                        doc_ids,
                        &mut grads,
                    )
                } else {
                    model.forward_train_masked(
                        &inputs,
                        &targets,
                        train_cfg.batch_size,
                        train_cfg.seq_len,
                        IGNORE_INDEX,
                        doc_ids,
                        &mut grads,
                    )
                };
                total_loss += loss / train_cfg.grad_accum_steps as f32;
            }
            if train_cfg.grad_accum_steps > 1 {
                let inv = 1.0 / train_cfg.grad_accum_steps as f32;
                for g in &mut grads {
                    for v in &mut g.data {
                        *v *= inv;
                    }
                }
            }
        }

        if !total_loss.is_finite() {
            skipped_spikes += 1;
            for ct in &cuda_trainers {
                ct.zero_grad();
            }
            for g in &mut grads {
                g.zero_grad();
            }
            println!(
                "step {:>5}/{} | SKIPPED (non-finite loss: {total_loss}) | skipped_spikes={skipped_spikes}",
                step, train_cfg.steps
            );
            continue;
        }

        // Host-path pre-step gradient spike guard (avoids corrupting weights/moments on bad batches).
        if zero1_step_out.is_none()
            && cuda_trainers.is_empty()
            && train_cfg.spike_mult > 0.0
            && step > train_cfg.warmup_steps.max(10)
            && ema_gnorm > 0.0
        {
            let pre_gnorm = grads
                .iter()
                .flat_map(|g| g.data.iter())
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt() as f32;
            if !pre_gnorm.is_finite() || pre_gnorm > train_cfg.spike_mult * ema_gnorm {
                skipped_spikes += 1;
                for g in &mut grads {
                    g.zero_grad();
                }
                println!(
                    "step {:>5}/{} | SKIPPED (grad spike {:.3} > {:.1}x ema {:.3}) | skipped_spikes={skipped_spikes}",
                    step, train_cfg.steps, pre_gnorm, train_cfg.spike_mult, ema_gnorm
                );
                continue;
            }
        }

        let (grad_norm, lr) = if let Some((gn, lr)) = zero1_step_out {
            (gn, lr)
        } else if cuda_trainers.len() == 1 {
            opt.step += 1;
            let lr = opt.current_lr();
            let inv = 1.0 / train_cfg.grad_accum_steps as f32;
            let gn = match train_cfg.optimizer {
                OptimizerKind::Muon => cuda_trainers[0].muon_step(
                    inv,
                    lr,
                    opt.current_muon_lr(),
                    opt.config.muon_momentum,
                    opt.config.beta1,
                    opt.config.beta2,
                    opt.config.eps,
                    opt.config.weight_decay,
                    opt.config.grad_clip,
                    opt.step,
                ),
                OptimizerKind::AdamW => cuda_trainers[0].adamw_step(
                    inv,
                    lr,
                    opt.config.beta1,
                    opt.config.beta2,
                    opt.config.eps,
                    opt.config.weight_decay,
                    opt.config.grad_clip,
                    opt.step,
                ),
            };
            (gn, lr)
        } else if cuda_trainers.len() > 1 {
            opt.step += 1;
            let lr = opt.current_lr();
            let muon_lr = opt.current_muon_lr();
            let inv = 1.0 / per_dev_accum as f32;
            let opt_kind = train_cfg.optimizer;
            let (muon_mom, b1, b2, eps, wd, clip, step_num) = (
                opt.config.muon_momentum,
                opt.config.beta1,
                opt.config.beta2,
                opt.config.eps,
                opt.config.weight_decay,
                opt.config.grad_clip,
                opt.step,
            );
            let mut gnorms = vec![0.0f32; n_dev];
            std::thread::scope(|s| {
                for (ct, gn_slot) in cuda_trainers.iter().zip(gnorms.iter_mut()) {
                    s.spawn(move || {
                        *gn_slot = match opt_kind {
                            OptimizerKind::Muon => ct.muon_step(
                                inv, lr, muon_lr, muon_mom, b1, b2, eps, wd, clip, step_num,
                            ),
                            OptimizerKind::AdamW => {
                                ct.adamw_step(inv, lr, b1, b2, eps, wd, clip, step_num)
                            }
                        };
                    });
                }
            });
            if train_cfg.zero_stage == 1
                && !helium_kernels::CudaDeviceTrainer::ddp_allgather_weights(&mut cuda_trainers)
            {
                return Err("Multi-GPU ZeRO-1 parameter all-gather failed".into());
            }
            (gnorms[0], lr)
        } else {
            opt.step(&mut model, &grads)
        };
        let dt = t0.elapsed().as_secs_f32().max(1e-6);
        let tok_s = tokens_per_step as f32 / dt;
        let bpt = total_loss / std::f32::consts::LN_2;
        let tflops = (6.0 * param_count as f64 * tokens_per_step as f64) / (dt as f64) / 1e12;
        let is_gpu_spike = train_cfg.spike_mult > 0.0
            && step > train_cfg.warmup_steps.max(10)
            && ema_gnorm > 0.0
            && grad_norm.is_finite()
            && grad_norm > train_cfg.spike_mult * ema_gnorm;
        if grad_norm.is_finite() {
            ema_gnorm = if ema_gnorm == 0.0 {
                grad_norm
            } else {
                0.95 * ema_gnorm + 0.05 * grad_norm
            };
        }

        if use_ema && step >= ema_start_step {
            if let Some(ref coord) = zero1_coord {
                update_ema_weights(&mut ema_weights, &coord.models[0], train_cfg.ema_decay);
            } else if cuda_trainers.is_empty() {
                update_ema_weights(&mut ema_weights, &model, train_cfg.ema_decay);
            } else if step % ema_gpu_interval == 0 || step == train_cfg.steps {
                sync_cuda_trainers(&cuda_trainers, &mut model, &mut opt, train_cfg.zero_stage);
                update_ema_weights(&mut ema_weights, &model, train_cfg.ema_decay);
            }
        }

        if step % train_cfg.log_every == 0 || step == 1 || step == train_cfg.steps || is_gpu_spike {
            let spike_tag = if is_gpu_spike { " [SPIKE]" } else { "" };
            println!(
                "step {:>5}/{} | loss {:.4} | bpt {:.3} | ppl {:>7.2} | gnorm {:.3} | lr {:.2e} | {:.0} tok/s | {:.2} TF/s{spike_tag}",
                step,
                train_cfg.steps,
                total_loss,
                bpt,
                total_loss.exp().min(99999.9),
                grad_norm,
                lr,
                tok_s,
                tflops
            );
        }

        if train_cfg.eval_every > 0 && (step % train_cfg.eval_every == 0 || step == train_cfg.steps) {
            // Fixed seed => identical validation windows at every evaluation (low-noise comparisons).
            let mut erng = Rng::new(train_cfg.seed ^ 0x00E7_A11D);
            let domains = dataset.val_domains();
            let mut per_domain: Vec<(String, f32)> = Vec::with_capacity(domains.len());
            for (d, name) in domains.iter().enumerate() {
                let (mut sum, mut cnt) = (0.0f64, 0usize);
                for _ in 0..train_cfg.eval_batches.max(1) {
                    let (vi, vt) =
                        dataset.sample_domain_val_batch(d, train_cfg.batch_size, train_cfg.seq_len, &mut erng);
                    let (l, v) = if let Some(ct) = cuda_trainers.first() {
                        let vdoc = if train_cfg.doc_mask {
                            Some(compute_doc_ids_i32(
                                &vi,
                                train_cfg.batch_size,
                                train_cfg.seq_len,
                                train_cfg.eos_id,
                            ))
                        } else {
                            None
                        };
                        ct.eval_loss_masked(
                            &vi,
                            &vt,
                            vdoc.as_deref(),
                            train_cfg.batch_size,
                            train_cfg.seq_len,
                            IGNORE_INDEX,
                        )
                    } else if train_cfg.doc_mask {
                        let vdoc = compute_doc_ids_batch(
                            &vi,
                            train_cfg.batch_size,
                            train_cfg.seq_len,
                            train_cfg.eos_id,
                        );
                        let eval_model = zero1_coord.as_ref().map(|c| &c.models[0]).unwrap_or(&model);
                        eval_model.forward_loss_masked(
                            &vi,
                            &vt,
                            train_cfg.batch_size,
                            train_cfg.seq_len,
                            IGNORE_INDEX,
                            Some(&vdoc),
                        )
                    } else {
                        let eval_model = zero1_coord.as_ref().map(|c| &c.models[0]).unwrap_or(&model);
                        eval_model.forward_loss(&vi, &vt, train_cfg.batch_size, train_cfg.seq_len, IGNORE_INDEX)
                    };
                    sum += l as f64 * v as f64;
                    cnt += v;
                }
                per_domain.push((name.clone(), (sum / cnt.max(1) as f64) as f32));
            }
            // Macro-average over domains so each data domain counts equally.
            let vloss = per_domain.iter().map(|(_, l)| *l).sum::<f32>() / per_domain.len().max(1) as f32;
            let vppl = vloss.exp().min(99999.9);
            println!("  [eval] step {} | val_loss {:.4} | val_ppl {:.2}", step, vloss, vppl);
            if per_domain.len() > 1 {
                let detail: Vec<String> = per_domain.iter().map(|(n, l)| format!("{n}={l:.3}")).collect();
                println!("  [eval]   domains: {}", detail.join(" "));
            }
            if let Ok(mut mf) = std::fs::OpenOptions::new().create(true).append(true).open(&metrics_path) {
                let dj: Vec<String> = per_domain
                    .iter()
                    .map(|(n, l)| format!("\"{}\":{:.4}", n.replace('"', ""), l))
                    .collect();
                let _ = writeln!(
                    mf,
                    "{{\"step\":{step},\"train_loss\":{total_loss:.4},\"bpt\":{bpt:.4},\"val_loss\":{vloss:.4},\"val_ppl\":{vppl:.2},\"lr\":{lr:.6},\"tok_s\":{tok_s:.1},\"tflops\":{tflops:.3},\"skipped_spikes\":{skipped_spikes},\"tokens_seen\":{},\"domains\":{{{}}}}}",
                    step * tokens_per_step,
                    dj.join(",")
                );
            }
            if vloss < best_val_loss {
                best_val_loss = vloss;
                if let Some(ref coord) = zero1_coord {
                    let gathered = coord.gather_full_optimizer();
                    let _ = save_checkpoint(&best_path, &coord.models[0], Some(&gathered));
                } else {
                    if !cuda_trainers.is_empty() {
                        sync_cuda_trainers(&cuda_trainers, &mut model, &mut opt, train_cfg.zero_stage);
                    }
                    let _ = save_checkpoint(&best_path, &model, Some(&opt));
                }
            }
        }

        if train_cfg.save_every > 0 && step % train_cfg.save_every == 0 {
            if let Some(ref coord) = zero1_coord {
                let gathered = coord.gather_full_optimizer();
                save_checkpoint(&train_cfg.checkpoint_out, &coord.models[0], Some(&gathered))?;
            } else {
                if !cuda_trainers.is_empty() {
                    sync_cuda_trainers(&cuda_trainers, &mut model, &mut opt, train_cfg.zero_stage);
                }
                save_checkpoint(&train_cfg.checkpoint_out, &model, Some(&opt))?;
            }
            if let Some(cur) = dataset.snapshot_cursor(step, &rng) {
                let _ = cur.save(&cursor_path);
            }
            println!("  -> saved checkpoint to {}", train_cfg.checkpoint_out.display());
        }
    }

    if let Some(coord) = zero1_coord {
        let gathered = coord.gather_full_optimizer();
        model = coord.models.into_iter().next().unwrap();
        opt = gathered;
    } else if !cuda_trainers.is_empty() {
        sync_cuda_trainers(&cuda_trainers, &mut model, &mut opt, train_cfg.zero_stage);
    }
    save_checkpoint(&train_cfg.checkpoint_out, &model, Some(&opt))?;
    if let Some(ema_vecs) = ema_weights {
        let mut ema_model = model.clone();
        for (p, ev) in ema_model.params_mut().iter_mut().zip(ema_vecs.iter()) {
            p.data.copy_from_slice(ev);
        }
        let ema_path = train_cfg.checkpoint_out.with_extension("ema.hsf");
        save_checkpoint(&ema_path, &ema_model, None)?;
        println!(
            "[Helium Pretrain] saved EMA weights (decay={:.4}) -> {}",
            train_cfg.ema_decay,
            ema_path.display()
        );
    }
    if let Some(cur) = dataset.snapshot_cursor(opt.step, &rng) {
        let _ = cur.save(&cursor_path);
    }
    Ok(model)
}

pub(crate) fn create_cuda_trainer_zero1(
    model: &Transformer,
    opt: &AdamW,
    max_rows: usize,
    device_id: i32,
    grad_checkpoint: bool,
    zero_rank: usize,
    zero_world_size: usize,
) -> Option<helium_kernels::CudaDeviceTrainer> {
    if !helium_kernels::cuda_available() || !model.config.is_cuda_trainer_compatible() {
        return None;
    }
    let params = model.params();
    let param_ptrs: Vec<*const f32> = params.iter().map(|p| p.data.as_ptr()).collect();
    let param_sizes: Vec<i64> = params.iter().map(|p| p.data.len() as i64).collect();
    let m_ptrs: Vec<*const f32> = opt
        .m
        .iter()
        .map(|v| if v.is_empty() { std::ptr::null() } else { v.as_ptr() })
        .collect();
    let v_ptrs: Vec<*const f32> = opt
        .v
        .iter()
        .map(|v| if v.is_empty() { std::ptr::null() } else { v.as_ptr() })
        .collect();
    let c = &model.config;
    unsafe {
        helium_kernels::CudaDeviceTrainer::new_zero1(
            c.vocab_size,
            c.dim,
            c.hidden_dim,
            c.n_layers,
            c.n_heads,
            c.n_kv_heads,
            c.head_dim,
            c.rope_theta,
            c.rms_norm_eps,
            c.qk_norm,
            c.qkv_bias,
            c.tie_word_embeddings,
            max_rows,
            &param_ptrs,
            &param_sizes,
            &m_ptrs,
            &v_ptrs,
            device_id,
            grad_checkpoint,
            zero_rank,
            zero_world_size,
        )
    }
}

pub(crate) fn create_cuda_trainer_on_device(
    model: &Transformer,
    opt: &AdamW,
    max_rows: usize,
    device_id: i32,
    grad_checkpoint: bool,
) -> Option<helium_kernels::CudaDeviceTrainer> {
    create_cuda_trainer_zero1(model, opt, max_rows, device_id, grad_checkpoint, 0, 1)
}

pub(crate) fn create_cuda_trainer(
    model: &Transformer,
    opt: &AdamW,
    max_rows: usize,
) -> Option<helium_kernels::CudaDeviceTrainer> {
    create_cuda_trainer_on_device(model, opt, max_rows, 0, false)
}

pub(crate) fn sync_cuda_trainer(ct: &helium_kernels::CudaDeviceTrainer, model: &mut Transformer, opt: &mut AdamW) {
    let mut params = model.params_mut();
    let mut param_ptrs: Vec<*mut f32> = params.iter_mut().map(|p| p.data.as_mut_ptr()).collect();
    let mut m_ptrs: Vec<*mut f32> = opt
        .m
        .iter_mut()
        .map(|v| if v.is_empty() { std::ptr::null_mut() } else { v.as_mut_ptr() })
        .collect();
    let mut v_ptrs: Vec<*mut f32> = opt
        .v
        .iter_mut()
        .map(|v| if v.is_empty() { std::ptr::null_mut() } else { v.as_mut_ptr() })
        .collect();
    unsafe {
        ct.sync_to_host(&mut param_ptrs, &mut m_ptrs, &mut v_ptrs);
    }
}

/// Syncs weights (from rank 0) and optimizer moments (from rank 0 in ZeRO-0, or gathered across
/// every rank's owned shard in ZeRO-1) back to host `model` and `opt`.
pub(crate) fn sync_cuda_trainers(
    trainers: &[helium_kernels::CudaDeviceTrainer],
    model: &mut Transformer,
    opt: &mut AdamW,
    zero_stage: u8,
) {
    let Some(first) = trainers.first() else {
        return;
    };
    sync_cuda_trainer(first, model, opt);
    if zero_stage == 1 && trainers.len() > 1 {
        let n_params = opt.m.len();
        let mut null_params: Vec<*mut f32> = vec![std::ptr::null_mut(); n_params];
        let mut m_ptrs: Vec<*mut f32> = opt
            .m
            .iter_mut()
            .map(|v| if v.is_empty() { std::ptr::null_mut() } else { v.as_mut_ptr() })
            .collect();
        let mut v_ptrs: Vec<*mut f32> = opt
            .v
            .iter_mut()
            .map(|v| if v.is_empty() { std::ptr::null_mut() } else { v.as_mut_ptr() })
            .collect();
        for ct in &trainers[1..] {
            unsafe {
                ct.sync_to_host(&mut null_params, &mut m_ptrs, &mut v_ptrs);
            }
        }
    }
}

/// Numerically cross-check the GPU-resident CUDA trainer against the host reference implementation.
///
/// Builds a tiny model, then runs the same batches through (a) the CPU `Transformer` +
/// host `AdamW` and (b) `CudaDeviceTrainer`, comparing the forward loss and a short training
/// trajectory. Intended to run on a GPU pod **before** an expensive training run so kernel bugs
/// fail fast. Returns a human-readable report, or `Err` if CUDA is unavailable or results diverge.
pub fn cuda_selftest(qk_norm: bool, qkv_bias: bool, tie: bool, head_dim: usize) -> Result<String, String> {
    if !helium_kernels::cuda_available() {
        return Err("CUDA is not available on this machine".into());
    }
    let mut cfg = ModelConfig::nano(512);
    cfg.dim = 128;
    cfg.hidden_dim = 352;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = head_dim;
    cfg.max_seq_len = 128;
    cfg.qk_norm = qk_norm;
    cfg.qkv_bias = qkv_bias;
    cfg.tie_word_embeddings = tie;
    if !cfg.is_cuda_trainer_compatible() {
        return Err("selftest config is not CUDA-trainer compatible".into());
    }
    // The reference must use the independent host kernels, not the standalone CUDA op path.
    let prev_backend = helium_kernels::get_backend();
    helium_kernels::set_backend(helium_kernels::DeviceBackend::Cpu);
    let result = cuda_selftest_inner(cfg);
    helium_kernels::set_backend(prev_backend);
    result
}

/// Cross-check the tensor-core (mma, BF16) CUDA attention kernels against the FP32 tiled kernels
/// on random inputs (forward output + LSE and accumulated dQ/dK/dV), over head_dim 64/128, GQA
/// group sizes 1/2/4 and sequence lengths that are not multiples of the 64-row tile. Returns a
/// report, or `Err` if any error exceeds the BF16 tolerance. Skips (Ok) if mma is unsupported.
pub fn cuda_attn_selftest() -> Result<String, String> {
    if !helium_kernels::cuda_available() {
        return Err("CUDA is not available on this machine".into());
    }
    // (batch, seq, n_heads, n_kv_heads, head_dim)
    let cases = [
        (3usize, 72usize, 4usize, 2usize, 64usize),
        (2, 130, 8, 2, 64),
        (2, 256, 4, 4, 64),
        (1, 200, 4, 1, 128),
        (3, 72, 4, 2, 128),
        (2, 512, 8, 2, 64),
    ];
    // Relative to the max |reference| (gradients: of the accumulated delta). BF16 inputs with FP32
    // accumulation give ~0.5% on these inputs; 3% leaves margin while catching indexing bugs.
    const REL_TOL: f32 = 0.03;
    const LSE_TOL: f32 = 0.03;
    let mut report = String::new();
    let mut failed = false;
    for (i, &(b, t, h, kvh, hd)) in cases.iter().enumerate() {
        match helium_kernels::cuda_attn_selftest(b, t, h, kvh, hd, 1000 + i as u64)? {
            None => {
                report.push_str(&format!("attn mma vs tiled B={b} T={t} H={h} KVH={kvh} hd={hd}: SKIP (mma unsupported on this GPU)\n"));
            }
            Some(e) => {
                let ok = e.iter().all(|x| x.is_finite())
                    && e[0] <= REL_TOL
                    && e[1] <= LSE_TOL
                    && e[2] <= REL_TOL
                    && e[3] <= REL_TOL
                    && e[4] <= REL_TOL;
                failed |= !ok;
                report.push_str(&format!(
                    "attn mma vs tiled B={b} T={t} H={h} KVH={kvh} hd={hd}: out {:.2e} lse {:.2e} dq {:.2e} dk {:.2e} dv {:.2e} {}\n",
                    e[0],
                    e[1],
                    e[2],
                    e[3],
                    e[4],
                    if ok { "OK" } else { "FAIL" }
                ));
            }
        }
    }
    if failed {
        return Err(format!("{report}FAIL: mma attention kernels disagree with the FP32 tiled kernels (tol rel {REL_TOL}, lse {LSE_TOL})"));
    }
    report.push_str("PASS (attention kernels)\n");
    Ok(report)
}

/// Benchmark CUDA training attention (fwd + bwd) for each kernel family at the given shape and
/// return a human-readable table (ms per call, speed-up of mma over tiled).
pub fn cuda_attn_bench(
    batch: usize,
    seq: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    iters: usize,
    include_naive: bool,
) -> Result<String, String> {
    if !helium_kernels::cuda_available() {
        return Err("CUDA is not available on this machine".into());
    }
    if n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
        return Err("n_heads must be a multiple of n_kv_heads".into());
    }
    let res = helium_kernels::cuda_attn_bench(batch, seq, n_heads, n_kv_heads, head_dim, iters, include_naive)?;
    let names = ["naive", "tiled", "mma"];
    let mut out = format!("attention B={batch} T={seq} H={n_heads} KVH={n_kv_heads} hd={head_dim} (ms per layer call, avg of {iters})\n");
    for (name, r) in names.iter().zip(res.iter()) {
        match r {
            Some((f, b)) => out.push_str(&format!("  {name:<6} fwd {f:>9.3}  bwd {b:>9.3}  total {:>9.3}\n", f + b)),
            None => out.push_str(&format!("  {name:<6} (skipped / unsupported)\n")),
        }
    }
    if let (Some((tf, tb)), Some((mf, mb))) = (res[1], res[2]) {
        out.push_str(&format!(
            "  mma speed-up vs tiled: fwd {:.2}x  bwd {:.2}x  total {:.2}x\n",
            tf / mf.max(1e-6),
            tb / mb.max(1e-6),
            (tf + tb) / (mf + mb).max(1e-6)
        ));
    }
    Ok(out)
}

fn cuda_selftest_inner(cfg: ModelConfig) -> Result<String, String> {
    // Odd batch and a sequence length that is not a multiple of the 32-key attention tile.
    let (batch, seq) = (3usize, 72usize);
    let opt_cfg = AdamWConfig { lr: 3e-3, min_lr: 3e-3, warmup_steps: 0, total_steps: 100, weight_decay: 0.1, ..Default::default() };
    let mut cpu_model = Transformer::new(cfg.clone(), 1234)?;
    let gpu_model = cpu_model.clone();
    let mut cpu_opt = AdamW::new(&cpu_model, opt_cfg.clone());
    let mut gpu_opt = AdamW::new(&gpu_model, opt_cfg);
    let ct = create_cuda_trainer(&gpu_model, &gpu_opt, batch * seq).ok_or("failed to create CUDA trainer")?;
    let mut grads = cpu_model.alloc_grads();

    // Structured (learnable) data: noisy repeating sequences, so losses fall measurably in 8 steps.
    let mut rng = Rng::new(99);
    let make_batch = |rng: &mut Rng| {
        let mut toks = Vec::with_capacity(batch * (seq + 1));
        for _ in 0..batch {
            let start = (rng.next_u64() % 400) as i32;
            for i in 0..=seq {
                let noise = (rng.next_u64() % 10 == 0) as i32 * 7;
                toks.push((start + (i as i32 % 13) * 5 + noise) % 512);
            }
        }
        let mut inputs = Vec::with_capacity(batch * seq);
        let mut targets = Vec::with_capacity(batch * seq);
        for b in 0..batch {
            let row = &toks[b * (seq + 1)..(b + 1) * (seq + 1)];
            inputs.extend_from_slice(&row[..seq]);
            targets.extend_from_slice(&row[1..]);
        }
        // Exercise ignore_index handling.
        targets[3] = IGNORE_INDEX;
        (inputs, targets)
    };

    let mut report = String::new();
    let (vi, vt) = make_batch(&mut rng);
    let (cpu_l0, _) = cpu_model.forward_loss(&vi, &vt, batch, seq, IGNORE_INDEX);
    let (gpu_l0, _) = ct.eval_loss(&vi, &vt, batch, seq, IGNORE_INDEX);
    report.push_str(&format!("forward: cpu={cpu_l0:.5} gpu={gpu_l0:.5}\n"));
    let mut worst = (cpu_l0 - gpu_l0).abs();

    // Train on one fixed batch: an overfitting target that must make the loss fall on both
    // backends within 8 steps (fresh random batches of this toy data are not learnable that fast).
    let (inp, tgt) = make_batch(&mut rng);
    let mut first_train = (0.0f32, 0.0f32);
    let mut last_train = (0.0f32, 0.0f32);
    for step in 1..=8 {
        for g in &mut grads {
            g.zero_grad();
        }
        let (cl, _) = cpu_model.forward_backward(&inp, &tgt, batch, seq, IGNORE_INDEX, &mut grads);
        let (cgn, _) = cpu_opt.step(&mut cpu_model, &grads);
        ct.zero_grad();
        let (gl, _) = ct.forward_backward(&inp, &tgt, batch, seq, IGNORE_INDEX);
        gpu_opt.step += 1;
        let lr = gpu_opt.current_lr();
        let c = &gpu_opt.config;
        let ggn = ct.adamw_step(1.0, lr, c.beta1, c.beta2, c.eps, c.weight_decay, c.grad_clip, gpu_opt.step);
        report.push_str(&format!(
            "step {step}: loss cpu={cl:.5} gpu={gl:.5} | grad_norm cpu={cgn:.4} gpu={ggn:.4}\n"
        ));
        worst = worst.max((cl - gl).abs());
        if step == 1 {
            first_train = (cl, gl);
        }
        last_train = (cl, gl);
        // BF16 tensor-core GEMMs make gradient norms drift a few percent as weights diverge.
        let gn_rel = (cgn - ggn).abs() / cgn.max(1e-6);
        if gn_rel > 0.10 {
            return Err(format!("{report}FAIL: gradient norm mismatch {:.2}% at step {step}", 100.0 * gn_rel));
        }
    }
    let (cpu_l1, _) = cpu_model.forward_loss(&vi, &vt, batch, seq, IGNORE_INDEX);
    let (gpu_l1, _) = ct.eval_loss(&vi, &vt, batch, seq, IGNORE_INDEX);
    report.push_str(&format!("after 8 steps: cpu={cpu_l1:.5} gpu={gpu_l1:.5}\n"));
    worst = worst.max((cpu_l1 - gpu_l1).abs());
    if !(last_train.0 < first_train.0 - 0.05 && last_train.1 < first_train.1 - 0.05) {
        return Err(format!("{report}FAIL: training loss on the fixed batch did not decrease"));
    }
    // GPU GEMMs run in BF16 tensor-core mode, so allow small absolute drift.
    if worst > 0.05 {
        return Err(format!("{report}FAIL: max |cpu-gpu| loss difference {worst:.4} > 0.05"));
    }
    report.push_str(&format!("PASS (max |cpu-gpu| loss difference {worst:.4})\n"));
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct PackedDocSource {
        eos_id: i32,
    }

    impl BatchSource for PackedDocSource {
        fn sample_batch(&self, batch_size: usize, seq_len: usize, _rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
            let mut inputs = Vec::with_capacity(batch_size * seq_len);
            let mut targets = Vec::with_capacity(batch_size * seq_len);
            for b in 0..batch_size {
                for t in 0..seq_len {
                    // Place an EOS boundary halfway through each sequence to exercise doc_mask.
                    let tok = if t == seq_len / 2 {
                        self.eos_id
                    } else {
                        ((b * 13 + t * 3 + 5) % 60 + 2) as i32
                    };
                    let nxt = ((b * 13 + (t + 1) * 3 + 5) % 60 + 2) as i32;
                    inputs.push(tok);
                    targets.push(nxt);
                }
            }
            (inputs, targets)
        }
    }

    #[test]
    fn test_pretrain_muon_with_doc_mask_runs_cleanly() {
        let mut model_cfg = ModelConfig::nano(64);
        model_cfg.dim = 32;
        model_cfg.hidden_dim = 64;
        model_cfg.n_layers = 1;
        model_cfg.n_heads = 2;
        model_cfg.n_kv_heads = 1;
        model_cfg.head_dim = 16;
        model_cfg.max_seq_len = 16;

        let tmp = std::env::temp_dir().join(format!(
            "helium_muon_docmask_test_{}.hsf",
            std::process::id()
        ));
        let train_cfg = TrainConfig {
            steps: 3,
            batch_size: 2,
            seq_len: 12,
            grad_accum_steps: 1,
            lr: 1e-3,
            min_lr: 1e-4,
            warmup_steps: 1,
            optimizer: OptimizerKind::Muon,
            muon_lr: 0.02,
            muon_momentum: 0.95,
            doc_mask: true,
            eos_id: 1,
            eval_every: 3,
            eval_batches: 1,
            save_every: 0,
            log_every: 10,
            checkpoint_out: tmp.clone(),
            ..Default::default()
        };

        let src = PackedDocSource { eos_id: 1 };
        let model = train_pretrain(model_cfg, train_cfg, &src).expect("muon + doc_mask pretrain");
        for p in model.params() {
            assert!(p.data.iter().all(|x| x.is_finite()), "non-finite weight after muon + doc_mask step");
        }
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("metrics.jsonl"));
        let _ = std::fs::remove_file(tmp.with_extension("best.hsf"));
        let _ = std::fs::remove_file(tmp.with_extension("cursor.json"));
    }

    #[test]
    fn test_zero1_ddp_coordinator_matches_single_rank_pretrain() {
        let mut model_cfg = ModelConfig::nano(64);
        model_cfg.dim = 32;
        model_cfg.hidden_dim = 64;
        model_cfg.n_layers = 2;
        model_cfg.n_heads = 4;
        model_cfg.n_kv_heads = 2;
        model_cfg.head_dim = 8;
        model_cfg.max_seq_len = 16;
        model_cfg.tie_word_embeddings = false;

        let opt_cfg = AdamWConfig {
            lr: 8e-3,
            min_lr: 8e-4,
            warmup_steps: 1,
            total_steps: 10,
            weight_decay: 0.01,
            grad_clip: 1.0,
            optimizer: OptimizerKind::AdamW,
            ..Default::default()
        };

        let base_model = Transformer::new(model_cfg, 77).unwrap();
        let mut z0_model = base_model.clone();
        let mut z0_opt = AdamW::new(&z0_model, opt_cfg.clone());
        let mut z0_grads = z0_model.alloc_grads();

        let mut coord = Zero1DdpCoordinator::new(base_model, opt_cfg, 2);
        assert!(
            coord.optimizer_vram_reduction() > 1.5,
            "Expected >1.5x optimizer VRAM reduction across 2 ranks, got {:.2}x",
            coord.optimizer_vram_reduction()
        );
        assert_eq!(
            coord.total_optimizer_bytes(),
            z0_opt.optimizer_state_bytes()
        );

        let src = PackedDocSource { eos_id: 1 };
        let mut rng_z0 = Rng::new(2026);
        let mut rng_z1 = Rng::new(2026);

        let batch_size = 2;
        let seq_len = 12;
        let mut z0_losses = Vec::new();
        let mut z1_losses = Vec::new();

        for step in 0..6 {
            // ZeRO-0 single-rank with grad_accum_steps = 2 (identical micro-batch stream).
            for g in &mut z0_grads {
                g.zero_grad();
            }
            let mut z0_loss = 0.0f32;
            for _ in 0..2 {
                let (inp, tgt) = src.sample_batch(batch_size, seq_len, &mut rng_z0);
                let (l, _) = z0_model.forward_train_masked(
                    &inp,
                    &tgt,
                    batch_size,
                    seq_len,
                    IGNORE_INDEX,
                    None,
                    &mut z0_grads,
                );
                z0_loss += l * 0.5;
            }
            for g in &mut z0_grads {
                for v in &mut g.data {
                    *v *= 0.5;
                }
            }
            let (gn0, lr0) = z0_opt.step(&mut z0_model, &z0_grads);
            z0_losses.push(z0_loss);

            // ZeRO-1 2-rank DDP coordinator with per_rank_accum = 1.
            let (z1_loss, gn1, lr1) =
                coord.train_step(&src, batch_size, seq_len, 1, false, 1, false, &mut rng_z1);
            z1_losses.push(z1_loss);

            assert!(
                (z0_loss - z1_loss).abs() < 1e-5,
                "step {step} loss mismatch: z0={z0_loss:.6} vs z1={z1_loss:.6}"
            );
            assert!(
                (gn0 - gn1).abs() < 1e-5,
                "step {step} grad_norm mismatch: z0={gn0:.6} vs z1={gn1:.6}"
            );
            assert!((lr0 - lr1).abs() < 1e-9, "step {step} lr mismatch");
        }

        // Loss should drop over the 6 steps.
        assert!(
            z1_losses.last().unwrap() < z1_losses.first().unwrap(),
            "Expected ZeRO-1 loss to drop: {:.4} -> {:.4}",
            z1_losses[0],
            z1_losses.last().unwrap()
        );

        // Both ranks must hold bit-exact identical weights and match ZeRO-0 (< 1e-6).
        let p_z0 = z0_model.params();
        let p_r0 = coord.models[0].params();
        let p_r1 = coord.models[1].params();
        for i in 0..p_z0.len() {
            assert_eq!(
                p_r0[i].data, p_r1[i].data,
                "rank 0 and rank 1 weights diverged on param {i}"
            );
            let max_diff = p_z0[i]
                .data
                .iter()
                .zip(p_r0[i].data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "ZeRO-1 param {i} diverged from ZeRO-0: max_diff={max_diff:.3e}"
            );
        }
    }

    #[test]
    fn test_pretrain_ema_and_spike_guard() {
        let mut model_cfg = ModelConfig::nano(64);
        model_cfg.dim = 32;
        model_cfg.hidden_dim = 64;
        model_cfg.n_layers = 1;
        model_cfg.n_heads = 2;
        model_cfg.n_kv_heads = 1;
        model_cfg.head_dim = 16;
        model_cfg.max_seq_len = 16;

        let tmp = std::env::temp_dir().join(format!(
            "helium_ema_spike_test_{}.hsf",
            std::process::id()
        ));
        let ema_path = tmp.with_extension("ema.hsf");
        let _ = std::fs::remove_file(&ema_path);

        let train_cfg = TrainConfig {
            steps: 5,
            batch_size: 2,
            seq_len: 12,
            grad_accum_steps: 1,
            lr: 1e-3,
            min_lr: 1e-4,
            warmup_steps: 1,
            z_loss: 1e-4,
            spike_mult: 10.0,
            ema_decay: 0.9,
            eval_every: 5,
            eval_batches: 1,
            save_every: 0,
            log_every: 10,
            checkpoint_out: tmp.clone(),
            ..Default::default()
        };

        let src = PackedDocSource { eos_id: 1 };
        let model = train_pretrain(model_cfg, train_cfg, &src).expect("ema + spike guard pretrain");
        for p in model.params() {
            assert!(p.data.iter().all(|x| x.is_finite()), "non-finite weight after ema pretrain");
        }
        assert!(ema_path.is_file(), "expected EMA checkpoint at {}", ema_path.display());

        let (ema_model, _) = load_checkpoint(&ema_path, None).expect("load ema checkpoint");
        for p in ema_model.params() {
            assert!(p.data.iter().all(|x| x.is_finite()), "non-finite EMA weight");
        }

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(&ema_path);
        let _ = std::fs::remove_file(tmp.with_extension("metrics.jsonl"));
        let _ = std::fs::remove_file(tmp.with_extension("best.hsf"));
        let _ = std::fs::remove_file(tmp.with_extension("cursor.json"));
    }
}
