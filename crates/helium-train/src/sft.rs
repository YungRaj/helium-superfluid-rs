//! Supervised Fine-Tuning (SFT) and LoRA adapter fine-tuning.

use crate::dataset::{SftDataset, IGNORE_INDEX};
use crate::pretrain::{create_cuda_trainer_on_device, sync_cuda_trainer};
use crate::TrainConfig;
use helium_core::checkpoint::{load_checkpoint, save_checkpoint};
use helium_core::lora::{LoraAdapter, LoraConfig};
use helium_core::{layer_param_indices, AdamW, AdamWConfig, ModelConfig, Rng, Transformer};
use std::time::Instant;

/// Run loss-masked Supervised Fine-Tuning (SFT) over ChatML/agentic trajectories.
pub fn train_sft(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    dataset: &SftDataset,
) -> Result<Transformer, String> {
    if dataset.examples.is_empty() {
        return Err("SFT dataset has 0 valid examples".into());
    }
    let opt_cfg = AdamWConfig {
        lr: train_cfg.lr,
        min_lr: train_cfg.min_lr,
        weight_decay: train_cfg.weight_decay,
        grad_clip: train_cfg.grad_clip,
        warmup_steps: train_cfg.warmup_steps,
        total_steps: train_cfg.steps,
        schedule: train_cfg.schedule,
        ..Default::default()
    };

    let (mut model, mut opt) = if let Some(ref resume) = train_cfg.resume_from {
        let (m, _) = load_checkpoint(resume, None)?;
        let o = AdamW::new(&m, opt_cfg);
        (m, o)
    } else {
        let m = Transformer::new(model_cfg, train_cfg.seed)?;
        let o = AdamW::new(&m, opt_cfg);
        (m, o)
    };

    let mut grads = model.alloc_grads();
    let mut rng = Rng::new(train_cfg.seed ^ 0x1234_5678);
    let cuda_trainer = create_cuda_trainer_on_device(
        &model,
        &opt,
        train_cfg.batch_size * train_cfg.seq_len,
        train_cfg.devices.first().copied().unwrap_or(0) as i32,
        train_cfg.grad_checkpoint,
    );
    if cuda_trainer.is_some() {
        println!("[Helium Agentic SFT] GPU-resident CUDA trainer active");
    }

    println!(
        "[Helium Agentic SFT] params={} | examples={} | steps={}",
        model.config.param_count(),
        dataset.examples.len(),
        train_cfg.steps
    );

    for step in 1..=train_cfg.steps {
        let t0 = Instant::now();
        let mut total_loss = 0.0f32;
        if let Some(ref ct) = cuda_trainer {
            ct.zero_grad();
            for _ in 0..train_cfg.grad_accum_steps {
                let (inputs, targets) =
                    dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
                let (loss, _) = ct.forward_backward(
                    &inputs,
                    &targets,
                    train_cfg.batch_size,
                    train_cfg.seq_len,
                    IGNORE_INDEX,
                );
                total_loss += loss / train_cfg.grad_accum_steps as f32;
            }
        } else {
            for g in &mut grads {
                g.zero_grad();
            }
            for _ in 0..train_cfg.grad_accum_steps {
                let (inputs, targets) =
                    dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
                let (loss, _) = if train_cfg.grad_checkpoint {
                    model.forward_backward_checkpointed(
                        &inputs,
                        &targets,
                        train_cfg.batch_size,
                        train_cfg.seq_len,
                        IGNORE_INDEX,
                        &mut grads,
                    )
                } else {
                    model.forward_backward(
                        &inputs,
                        &targets,
                        train_cfg.batch_size,
                        train_cfg.seq_len,
                        IGNORE_INDEX,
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
        let (grad_norm, lr) = if let Some(ref ct) = cuda_trainer {
            opt.step += 1;
            let lr = opt.current_lr();
            let inv = 1.0 / train_cfg.grad_accum_steps as f32;
            let gn = ct.adamw_step(
                inv,
                lr,
                opt.config.beta1,
                opt.config.beta2,
                opt.config.eps,
                opt.config.weight_decay,
                opt.config.grad_clip,
                opt.step,
            );
            (gn, lr)
        } else {
            opt.step(&mut model, &grads)
        };
        let dt = t0.elapsed().as_secs_f32().max(1e-6);

        if step % train_cfg.log_every == 0 || step == 1 || step == train_cfg.steps {
            println!(
                "sft step {:>5}/{} | loss {:.4} | gnorm {:.3} | lr {:.2e} | {:.1} ms/step",
                step,
                train_cfg.steps,
                total_loss,
                grad_norm,
                lr,
                dt * 1000.0
            );
        }

        if train_cfg.eval_every > 0 && step % train_cfg.eval_every == 0 {
            let (vi, vt) = dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
            let (vloss, _) = if let Some(ref ct) = cuda_trainer {
                ct.eval_loss(&vi, &vt, train_cfg.batch_size, train_cfg.seq_len, IGNORE_INDEX)
            } else {
                model.forward_loss(&vi, &vt, train_cfg.batch_size, train_cfg.seq_len, IGNORE_INDEX)
            };
            let vppl = vloss.exp().min(99999.9);
            println!("  [eval] step {} | val_loss {:.4} | val_ppl {:.2}", step, vloss, vppl);
        }

        if train_cfg.save_every > 0 && step % train_cfg.save_every == 0 {
            if let Some(ref ct) = cuda_trainer {
                sync_cuda_trainer(ct, &mut model, &mut opt);
            }
            save_checkpoint(&train_cfg.checkpoint_out, &model, Some(&opt))?;
        }
    }

    if let Some(ref ct) = cuda_trainer {
        sync_cuda_trainer(ct, &mut model, &mut opt);
    }
    save_checkpoint(&train_cfg.checkpoint_out, &model, Some(&opt))?;
    Ok(model)
}

/// LoRA fine-tuning: freezes base model weights, computes exact low-rank gradients
/// `dB = s * dW @ A^T` and `dA = s * B^T @ dW` on `wq, wv, wo`, updates A/B with AdamW,
/// and merges the adapted LoRA weights into the returned model.
/// Train a LoRA adapter and return both the merged model and standalone `LoraAdapter`.
pub fn train_lora_adapter(
    mut model: Transformer,
    lora_cfg: LoraConfig,
    train_cfg: TrainConfig,
    dataset: &SftDataset,
) -> Result<(Transformer, LoraAdapter), String> {
    if dataset.examples.is_empty() {
        return Err("LoRA SFT dataset has 0 valid examples".into());
    }
    let mut lora = LoraAdapter::new(&model, lora_cfg, train_cfg.seed);
    let scale = lora.scale();
    let n_layers = model.config.n_layers;

    // Snapshot frozen base weights for wq, wv, wo
    let base_w: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = model
        .layers
        .iter()
        .map(|l| (l.wq.data.clone(), l.wv.data.clone(), l.wo.data.clone()))
        .collect();

    // AdamW moments for (A, B) of wq, wv, wo per layer
    let mut m_bufs: Vec<[Vec<f32>; 6]> = lora
        .layers
        .iter()
        .map(|l| {
            [
                vec![0.0; l.wq.a.numel()],
                vec![0.0; l.wq.b.numel()],
                vec![0.0; l.wv.a.numel()],
                vec![0.0; l.wv.b.numel()],
                vec![0.0; l.wo.a.numel()],
                vec![0.0; l.wo.b.numel()],
            ]
        })
        .collect();
    let mut v_bufs = m_bufs.clone();

    let mut grads = model.alloc_grads();
    let mut rng = Rng::new(train_cfg.seed ^ 0x9999_1111);

    println!(
        "[Helium LoRA] base_params={} | lora_trainable={} | rank={} | steps={}",
        model.config.param_count(),
        lora.param_count(),
        lora.config.rank,
        train_cfg.steps
    );

    for step in 1..=train_cfg.steps {
        // Materialize W_eff = W_base + scale * B @ A for forward/backward
        for i in 0..n_layers {
            model.layers[i].wq.data.copy_from_slice(&base_w[i].0);
            model.layers[i].wv.data.copy_from_slice(&base_w[i].1);
            model.layers[i].wo.data.copy_from_slice(&base_w[i].2);
            lora.layers[i].wq.merge_into(&mut model.layers[i].wq.data, scale);
            lora.layers[i].wv.merge_into(&mut model.layers[i].wv.data, scale);
            lora.layers[i].wo.merge_into(&mut model.layers[i].wo.data, scale);
        }
        helium_kernels::invalidate_weights();

        for g in &mut grads {
            g.zero_grad();
        }
        let (inputs, targets) = dataset.sample_batch(train_cfg.batch_size, train_cfg.seq_len, &mut rng);
        let (loss, _) = if train_cfg.grad_checkpoint {
            model.forward_backward_checkpointed(&inputs, &targets, train_cfg.batch_size, train_cfg.seq_len, IGNORE_INDEX, &mut grads)
        } else {
            model.forward_backward(&inputs, &targets, train_cfg.batch_size, train_cfg.seq_len, IGNORE_INDEX, &mut grads)
        };

        let lr = train_cfg.lr;
        let bc1 = 1.0 - 0.9f32.powi(step as i32);
        let bc2 = 1.0 - 0.999f32.powi(step as i32);

        let mut step_updates: Vec<(usize, usize, Vec<f32>, Vec<f32>)> = Vec::with_capacity(n_layers * 3);
        let mut norm_sq = 0.0f64;
        for i in 0..n_layers {
            let p_idx = layer_param_indices(&model.config, i);
            let layer_lora = &lora.layers[i];
            let pairs = [
                (p_idx.wq, &layer_lora.wq, 0usize),
                (p_idx.wv, &layer_lora.wv, 2usize),
                (p_idx.wo, &layer_lora.wo, 4usize),
            ];
            for (g_idx, pair, mv_off) in pairs {
                let out_dim = pair.b.shape[0];
                let rank = pair.a.shape[0];
                let in_dim = pair.a.shape[1];
                let dw = &grads[g_idx].data;

                // dB = scale * dW @ A^T  ([out_dim, in_dim] @ [in_dim, rank])
                let mut db = vec![0.0f32; out_dim * rank];
                helium_kernels::sgemm(false, true, out_dim, rank, in_dim, scale, dw, &pair.a.data, 0.0, &mut db);

                // dA = scale * B^T @ dW  ([rank, out_dim] @ [out_dim, in_dim])
                let mut da = vec![0.0f32; rank * in_dim];
                helium_kernels::sgemm(true, false, rank, in_dim, out_dim, scale, &pair.b.data, dw, 0.0, &mut da);

                norm_sq += da.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
                norm_sq += db.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
                step_updates.push((i, mv_off, da, db));
            }
        }
        let gnorm = norm_sq.sqrt() as f32;
        let grad_scale = if gnorm > 1.0 && gnorm.is_finite() { 1.0 / gnorm } else { 1.0 };
        for (i, mv_off, da, db) in step_updates {
            let layer_lora = &mut lora.layers[i];
            let pair = match mv_off {
                0 => &mut layer_lora.wq,
                2 => &mut layer_lora.wv,
                _ => &mut layer_lora.wo,
            };
            helium_kernels::adamw_step(&mut pair.a.data, &da, &mut m_bufs[i][mv_off], &mut v_bufs[i][mv_off], lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, grad_scale);
            helium_kernels::adamw_step(&mut pair.b.data, &db, &mut m_bufs[i][mv_off + 1], &mut v_bufs[i][mv_off + 1], lr, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, grad_scale);
        }

        if step % train_cfg.log_every == 0 || step == 1 || step == train_cfg.steps {
            println!("lora step {:>4}/{} | loss {:.4}", step, train_cfg.steps, loss);
        }
    }

    // Finalize merged weights
    for i in 0..n_layers {
        model.layers[i].wq.data.copy_from_slice(&base_w[i].0);
        model.layers[i].wv.data.copy_from_slice(&base_w[i].1);
        model.layers[i].wo.data.copy_from_slice(&base_w[i].2);
    }
    lora.merge_into(&mut model);
    helium_kernels::invalidate_weights();
    save_checkpoint(&train_cfg.checkpoint_out, &model, None)?;
    Ok((model, lora))
}

/// Train a LoRA adapter and return the merged `Transformer`.
pub fn train_lora(
    model: Transformer,
    lora_cfg: LoraConfig,
    train_cfg: TrainConfig,
    dataset: &SftDataset,
) -> Result<Transformer, String> {
    let (m, _) = train_lora_adapter(model, lora_cfg, train_cfg, dataset)?;
    Ok(m)
}
