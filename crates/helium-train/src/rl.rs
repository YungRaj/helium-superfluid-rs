//! Reinforcement learning & preference alignment: GRPO and SimPO-style DPO.

use crate::dataset::{SftDataset, IGNORE_INDEX};
use helium_core::checkpoint::save_checkpoint;
use helium_core::{AdamW, AdamWConfig, Rng, Transformer};
use std::path::Path;

/// Group Relative Policy Optimization (GRPO) for verifiable coding RL.
/// Each prompt generates `group_size` rollouts, scored by `reward_fn(prompt, completion) -> f32`.
/// Optional `anchor_sft` mixes an SFT anchor gradient (`anchor_weight`) to prevent language collapse.
pub fn train_grpo<F>(
    mut model: Transformer,
    tok: &helium_tokenizer::Tokenizer,
    prompts: &[String],
    group_size: usize,
    max_new_tokens: usize,
    steps: usize,
    lr: f32,
    anchor_sft: Option<(&SftDataset, f32)>,
    checkpoint_out: &Path,
    mut reward_fn: F,
) -> Result<Transformer, String>
where
    F: FnMut(&str, &str) -> f32,
{
    use helium_core::{sample_token, KvCache, SamplerConfig};

    let opt_cfg = AdamWConfig {
        lr,
        min_lr: lr * 0.1,
        warmup_steps: 5,
        total_steps: steps.max(10),
        ..Default::default()
    };
    let mut opt = AdamW::new(&model, opt_cfg);
    let mut grads = model.alloc_grads();
    let mut rng = Rng::new(777);
    let sampler = SamplerConfig::default();

    for step in 1..=steps {
        let prompt = &prompts[(step - 1) % prompts.len()];
        let prompt_ids = tok.encode(prompt);
        let mut rollouts: Vec<(Vec<i32>, f32)> = Vec::with_capacity(group_size);

        for _ in 0..group_size {
            let mut kv = KvCache::new(&model.config);
            let mut history = prompt_ids.clone();
            let mut logits = model.forward_infer(&history, &mut kv)?;
            let mut gen_toks = Vec::new();
            for _ in 0..max_new_tokens {
                if kv.len >= model.config.max_seq_len {
                    break;
                }
                let next_tok = sample_token(&logits, &history, &sampler, &mut rng);
                if next_tok == tok.eos_id() || next_tok == tok.im_end_id() {
                    break;
                }
                history.push(next_tok);
                gen_toks.push(next_tok);
                logits = model.forward_infer(&[next_tok], &mut kv)?;
            }
            let completion = tok.decode(&gen_toks);
            let r = reward_fn(prompt, &completion);
            rollouts.push((history, r));
        }

        let mean_r: f32 = rollouts.iter().map(|x| x.1).sum::<f32>() / group_size.max(1) as f32;
        let var_r: f32 = rollouts
            .iter()
            .map(|x| (x.1 - mean_r) * (x.1 - mean_r))
            .sum::<f32>()
            / group_size.max(1) as f32;
        let std_r = var_r.sqrt().max(1e-4);

        for g in &mut grads {
            g.zero_grad();
        }
        let mut step_grads = model.alloc_grads();
        for (seq, r) in &rollouts {
            let adv = (r - mean_r) / std_r;
            if adv.abs() < 1e-5 || seq.len() <= prompt_ids.len() + 1 {
                continue;
            }
            let len = seq.len() - 1;
            let inputs = &seq[..len];
            let mut targets = vec![IGNORE_INDEX; len];
            for t in (prompt_ids.len() - 1)..len {
                targets[t] = seq[t + 1];
            }
            for g in &mut step_grads {
                g.zero_grad();
            }
            let _ = model.forward_backward_checkpointed(inputs, &targets, 1, len, IGNORE_INDEX, &mut step_grads);
            let scale = adv / group_size.max(1) as f32;
            for (dst, src) in grads.iter_mut().zip(step_grads.iter()) {
                helium_kernels::vec_axpy(scale, &src.data, &mut dst.data);
            }
        }

        if let Some((sft_ds, anchor_w)) = anchor_sft {
            if !sft_ds.examples.is_empty() && anchor_w > 0.0 {
                let (ai, at) = sft_ds.sample_batch(1, model.config.max_seq_len.min(384), &mut rng);
                for g in &mut step_grads {
                    g.zero_grad();
                }
                let _ = model.forward_backward_checkpointed(&ai, &at, 1, ai.len(), IGNORE_INDEX, &mut step_grads);
                for (dst, src) in grads.iter_mut().zip(step_grads.iter()) {
                    helium_kernels::vec_axpy(anchor_w, &src.data, &mut dst.data);
                }
            }
        }

        let (gnorm, cur_lr) = opt.step(&mut model, &grads);
        println!(
            "grpo step {:>4}/{} | mean_reward {:.3} | gnorm {:.3} | lr {:.2e}",
            step, steps, mean_r, gnorm, cur_lr
        );
    }

    save_checkpoint(checkpoint_out, &model, Some(&opt))?;
    Ok(model)
}

/// Direct Preference Optimization (SimPO-style margin alignment) over `(prompt, chosen, rejected)` triples.
pub fn train_dpo(
    mut model: Transformer,
    tok: &helium_tokenizer::Tokenizer,
    pairs: &[(String, String, String)],
    beta: f32,
    steps: usize,
    lr: f32,
    checkpoint_out: &Path,
) -> Result<Transformer, String> {
    if pairs.is_empty() {
        return Err("DPO dataset is empty".into());
    }
    let opt_cfg = AdamWConfig {
        lr,
        min_lr: lr * 0.1,
        warmup_steps: 5,
        total_steps: steps.max(10),
        ..Default::default()
    };
    let mut opt = AdamW::new(&model, opt_cfg);
    let mut grads = model.alloc_grads();
    let mut step_grads = model.alloc_grads();

    for step in 1..=steps {
        let (prompt, chosen, rejected) = &pairs[(step - 1) % pairs.len()];
        let p_ids = tok.encode(prompt);
        let mut c_ids = p_ids.clone();
        c_ids.extend(tok.encode(chosen));
        let mut r_ids = p_ids.clone();
        r_ids.extend(tok.encode(rejected));

        let c_len = (c_ids.len() - 1).min(model.config.max_seq_len);
        let r_len = (r_ids.len() - 1).min(model.config.max_seq_len);
        let mut c_tgt = vec![IGNORE_INDEX; c_len];
        for t in (p_ids.len().saturating_sub(1))..c_len {
            c_tgt[t] = c_ids[t + 1];
        }
        let mut r_tgt = vec![IGNORE_INDEX; r_len];
        for t in (p_ids.len().saturating_sub(1))..r_len {
            r_tgt[t] = r_ids[t + 1];
        }

        for g in &mut grads {
            g.zero_grad();
        }
        let (loss_c, _) = model.forward_backward_checkpointed(&c_ids[..c_len], &c_tgt, 1, c_len, IGNORE_INDEX, &mut grads);
        for g in &mut step_grads {
            g.zero_grad();
        }
        let (loss_r, _) = model.forward_backward_checkpointed(&r_ids[..r_len], &r_tgt, 1, r_len, IGNORE_INDEX, &mut step_grads);

        // SimPO margin gradient: sigmoid(beta * (loss_c - loss_r)) * (grad_c - grad_r)
        let margin = beta * (loss_c - loss_r);
        let weight = 1.0 / (1.0 + (-margin).exp());
        for (dc, dr) in grads.iter_mut().zip(step_grads.iter()) {
            for i in 0..dc.data.len() {
                dc.data[i] = weight * (dc.data[i] - 0.5 * dr.data[i]);
            }
        }
        let (gnorm, cur_lr) = opt.step(&mut model, &grads);
        if step % 5 == 0 || step == 1 || step == steps {
            println!("dpo step {:>4}/{} | loss_c {:.4} | loss_r {:.4} | gnorm {:.3} | lr {:.2e}", step, steps, loss_c, loss_r, gnorm, cur_lr);
        }
    }

    save_checkpoint(checkpoint_out, &model, Some(&opt))?;
    Ok(model)
}
