//! Lossless Speculative Decoding (Leviathan et al., 2023) for [`GpuQwen3Moe`].
//!
//! A fast draft model proposes up to `K` tokens autoregressively, and the target model
//! verifies all `K + 1` positions in a single batched forward pass (`forward_logits`),
//! guaranteeing mathematically identical output distributions to standard target decoding
//! (exact token-for-token parity for greedy `temperature == 0.0`, and exact distribution
//! parity via rejection sampling + residual sampling for `temperature > 0.0`).

use super::backend::Backend;
use super::trainer::{GpuQwen3Moe, Input};

/// Configuration for [`speculative_generate`].
#[derive(Clone, Debug)]
pub struct SpeculativeConfig {
    /// Number of candidate tokens proposed by the draft model per verification round.
    pub draft_k: usize,
    /// Maximum number of new tokens to generate.
    pub max_new: usize,
    /// Sampling temperature (`<= 0.0` selects deterministic greedy decoding).
    pub temperature: f32,
    /// Nucleus sampling threshold in `(0.0, 1.0]` (`1.0` disables truncation).
    pub top_p: f32,
    /// Deterministic PRNG seed for stochastic sampling and rejection checks.
    pub seed: u64,
    /// Stop token IDs; generation stops immediately (including the stop token) when hit.
    pub stop_tokens: Vec<u32>,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self { draft_k: 4, max_new: 256, temperature: 0.0, top_p: 1.0, seed: 1234, stop_tokens: Vec::new() }
    }
}

/// Statistics collected during [`speculative_generate`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpeculativeStats {
    /// Total number of new tokens emitted.
    pub generated_tokens: usize,
    /// Number of target-model verification forward passes executed.
    pub target_steps: usize,
    /// Total candidate tokens proposed by the draft model.
    pub draft_tokens_proposed: usize,
    /// Total candidate tokens accepted by the target model.
    pub draft_tokens_accepted: usize,
    /// Fraction of proposed draft tokens accepted (`draft_tokens_accepted / draft_tokens_proposed`).
    pub acceptance_rate: f32,
}

/// Minimal deterministic SplitMix64 PRNG (zero external dependencies).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

/// Greedy argmax over raw logits (ties break toward the lowest token ID, matching `host_sample`).
#[inline]
fn argmax(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

/// Convert raw logits to a normalized probability distribution with `temperature` and `top_p`.
fn logits_to_probs(logits: &[f32], temperature: f32, top_p: f32) -> Vec<f32> {
    let inv_t = 1.0 / temperature.max(1e-7);
    let max_l = logits.iter().map(|&x| x * inv_t).fold(f32::NEG_INFINITY, f32::max);
    let mut probs = vec![0.0f32; logits.len()];
    let mut sum = 0.0f64;
    for (p, &l) in probs.iter_mut().zip(logits.iter()) {
        let e = ((l * inv_t - max_l) as f64).exp();
        *p = e as f32;
        sum += e;
    }
    if sum > 0.0 {
        let inv_s = (1.0 / sum) as f32;
        for p in &mut probs {
            *p *= inv_s;
        }
    } else if !probs.is_empty() {
        probs[0] = 1.0;
        return probs;
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut order: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut kept = vec![0.0f32; logits.len()];
        let mut cum = 0.0f64;
        for (idx, p) in order {
            kept[idx] = p;
            cum += p as f64;
            if cum >= top_p as f64 {
                break;
            }
        }
        if cum > 0.0 {
            let inv_c = (1.0 / cum) as f32;
            for p in &mut kept {
                *p *= inv_c;
            }
        }
        probs = kept;
    }

    probs
}

/// Sample a token ID from a normalized probability distribution.
fn sample_categorical(probs: &[f32], rng: &mut Rng) -> u32 {
    let u = rng.next_f32() as f64;
    let mut cdf = 0.0f64;
    let mut last_nz = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nz = i;
            cdf += p as f64;
            if u < cdf {
                return i as u32;
            }
        }
    }
    last_nz as u32
}

/// Run lossless speculative decoding using `draft` to propose up to `cfg.draft_k` tokens per
/// round and `target` to verify all candidate positions in a single batched forward pass.
pub fn speculative_generate<B: Backend>(
    target: &mut GpuQwen3Moe<B>,
    draft: &mut GpuQwen3Moe<B>,
    prompt: &[u32],
    cfg: &SpeculativeConfig,
) -> Result<(Vec<u32>, SpeculativeStats), String> {
    if prompt.is_empty() {
        return Err("speculative_generate: empty prompt".into());
    }
    if cfg.draft_k == 0 {
        return Err("speculative_generate: draft_k must be >= 1".into());
    }
    let vocab = target.config().vocab_size;
    let draft_vocab = draft.config().vocab_size;
    if vocab != draft_vocab {
        return Err(format!("speculative_generate: vocab mismatch (target {vocab} != draft {draft_vocab})"));
    }
    if let Some(&bad) = prompt.iter().find(|&&t| t as usize >= vocab) {
        return Err(format!("speculative_generate: prompt token {bad} out of range (vocab {vocab})"));
    }
    if cfg.max_new == 0 {
        return Ok((Vec::new(), SpeculativeStats::default()));
    }

    let max_seq = target.geometry().max_seq.min(draft.geometry().max_seq);
    if prompt.len() > max_seq {
        return Err(format!("speculative_generate: prompt length {} exceeds max_seq {}", prompt.len(), max_seq));
    }

    let is_greedy = cfg.temperature <= 0.0;
    let mut rng = Rng::new(cfg.seed);
    let mut ctx: Vec<u32> = prompt.to_vec();
    let mut generated: Vec<u32> = Vec::with_capacity(cfg.max_new);
    let mut stats = SpeculativeStats::default();
    let mut stopped = false;

    while !stopped && generated.len() < cfg.max_new {
        let remaining = cfg.max_new - generated.len();
        let avail = max_seq.saturating_sub(ctx.len());
        let m = cfg.draft_k.min(remaining).min(avail);

        // Edge case: context is already at max_seq; perform a single target step to emit 1 token.
        if m == 0 {
            let logits = target.forward_logits(Input::Tokens(&ctx), 1, ctx.len())?;
            stats.target_steps += 1;
            let last = &logits[(ctx.len() - 1) * vocab..ctx.len() * vocab];
            let tok = if is_greedy {
                argmax(last)
            } else {
                let p = logits_to_probs(last, cfg.temperature, cfg.top_p);
                sample_categorical(&p, &mut rng)
            };
            generated.push(tok);
            break;
        }

        // 1) Draft phase: autoregressively propose up to `m` candidate tokens.
        let mut draft_ctx = ctx.clone();
        let mut draft_toks = Vec::with_capacity(m);
        let mut draft_probs: Vec<Vec<f32>> = if is_greedy { Vec::new() } else { Vec::with_capacity(m) };

        for _ in 0..m {
            let logits = draft.forward_logits(Input::Tokens(&draft_ctx), 1, draft_ctx.len())?;
            let last = &logits[(draft_ctx.len() - 1) * vocab..draft_ctx.len() * vocab];
            let tok = if is_greedy {
                argmax(last)
            } else {
                let q = logits_to_probs(last, cfg.temperature, cfg.top_p);
                let t = sample_categorical(&q, &mut rng);
                draft_probs.push(q);
                t
            };
            draft_toks.push(tok);
            draft_ctx.push(tok);
            if cfg.stop_tokens.contains(&tok) {
                break;
            }
        }

        let k_proposed = draft_toks.len();
        stats.draft_tokens_proposed += k_proposed;

        // 2) Target verification phase: evaluate context + all K candidates in ONE batched forward pass.
        let verify_len = draft_ctx.len();
        let target_logits = target.forward_logits(Input::Tokens(&draft_ctx), 1, verify_len)?;
        stats.target_steps += 1;

        let base = ctx.len() - 1;
        let mut accepted = 0usize;
        let mut rejected_tok: Option<u32> = None;

        // 3) Accept/reject verification.
        if is_greedy {
            for (i, &d_tok) in draft_toks.iter().enumerate() {
                let row = &target_logits[(base + i) * vocab..(base + i + 1) * vocab];
                let t_star = argmax(row);
                if t_star == d_tok {
                    accepted += 1;
                } else {
                    rejected_tok = Some(t_star);
                    break;
                }
            }
        } else {
            for (i, &d_tok) in draft_toks.iter().enumerate() {
                let row = &target_logits[(base + i) * vocab..(base + i + 1) * vocab];
                let p = logits_to_probs(row, cfg.temperature, cfg.top_p);
                let q = &draft_probs[i];
                let idx = d_tok as usize;
                let p_tok = p[idx];
                let q_tok = q[idx];
                let accept_prob = if q_tok <= 0.0 {
                    if p_tok > 0.0 { 1.0 } else { 0.0 }
                } else {
                    (p_tok / q_tok).min(1.0)
                };
                if rng.next_f32() < accept_prob {
                    accepted += 1;
                } else {
                    // Sample from normalized residual distribution max(0, p - q).
                    let mut residual = vec![0.0f32; vocab];
                    let mut rsum = 0.0f64;
                    for v in 0..vocab {
                        let d = (p[v] - q[v]).max(0.0);
                        residual[v] = d;
                        rsum += d as f64;
                    }
                    let corr = if rsum > 0.0 {
                        let inv = (1.0 / rsum) as f32;
                        for r in &mut residual {
                            *r *= inv;
                        }
                        sample_categorical(&residual, &mut rng)
                    } else {
                        sample_categorical(&p, &mut rng)
                    };
                    rejected_tok = Some(corr);
                    break;
                }
            }
        }

        stats.draft_tokens_accepted += accepted;

        // Commit accepted draft tokens.
        for &tok in &draft_toks[..accepted] {
            generated.push(tok);
            ctx.push(tok);
            if cfg.stop_tokens.contains(&tok) || generated.len() >= cfg.max_new {
                stopped = true;
                break;
            }
        }

        // Emit either the corrected token (on rejection) or the bonus token (when all K accepted).
        if !stopped && generated.len() < cfg.max_new {
            let next_tok = match rejected_tok {
                Some(t) => t,
                None => {
                    let bonus_row = &target_logits[(verify_len - 1) * vocab..verify_len * vocab];
                    if is_greedy {
                        argmax(bonus_row)
                    } else {
                        let p_bonus = logits_to_probs(bonus_row, cfg.temperature, cfg.top_p);
                        sample_categorical(&p_bonus, &mut rng)
                    }
                }
            };
            generated.push(next_tok);
            ctx.push(next_tok);
            if cfg.stop_tokens.contains(&next_tok) || generated.len() >= cfg.max_new {
                stopped = true;
            }
        }
    }

    stats.generated_tokens = generated.len();
    stats.acceptance_rate = if stats.draft_tokens_proposed > 0 {
        stats.draft_tokens_accepted as f32 / stats.draft_tokens_proposed as f32
    } else {
        0.0
    };

    Ok((generated, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::host::HostBackend;
    use crate::gpu::selftest::gpu_tiny_weights;
    use crate::gpu::trainer::{GenOptions, GpuOptions};
    use crate::lora::{LoraConfig, LoraSet, LoraTargets};
    use helium_core::SamplerConfig;

    fn make_model(variant: u32, seed: u64, max_seq: usize) -> GpuQwen3Moe<HostBackend> {
        let w = gpu_tiny_weights(variant, seed).unwrap();
        let lora = LoraSet::new(
            &w.config,
            LoraConfig { r: 4, alpha: 8.0, targets: LoraTargets { q: true, k: false, v: true, o: false, dense_mlp: false, experts: false }, rslora: false },
            seed + 100,
        );
        let opts = GpuOptions::new(vec![0], 1, max_seq);
        let mut g = GpuQwen3Moe::with_backend(HostBackend::new(1), &w, &lora, &opts).unwrap();
        // Use exact f32 KV cache for standard generate_batch reference parity.
        g.set_gen_options(GenOptions { kv_f32: true, ..Default::default() }).unwrap();
        g
    }

    #[test]
    fn greedy_lossless_parity_with_different_draft() {
        let mut target = make_model(0, 41, 64);
        let mut draft = make_model(0, 99, 64);
        let prompt_u32: Vec<u32> = vec![1, 5, 12, 23, 34, 45];
        let prompt_i32: Vec<i32> = prompt_u32.iter().map(|&x| x as i32).collect();
        let max_new = 12;

        let greedy = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
        let baseline = target.generate_batch(&[prompt_i32], max_new, &greedy, 0, &[]).unwrap();
        let baseline_u32: Vec<u32> = baseline[0].tokens.iter().map(|&x| x as u32).collect();

        let cfg = SpeculativeConfig { draft_k: 4, max_new, temperature: 0.0, top_p: 1.0, seed: 42, stop_tokens: Vec::new() };
        let (spec_toks, stats) = speculative_generate(&mut target, &mut draft, &prompt_u32, &cfg).unwrap();

        assert_eq!(spec_toks, baseline_u32, "speculative greedy output must match standard greedy generation token-for-token");
        assert_eq!(stats.generated_tokens, max_new);
        assert!(stats.target_steps > 0);
        assert!(stats.draft_tokens_proposed > 0);
    }

    #[test]
    fn self_draft_full_acceptance() {
        let mut target = make_model(0, 77, 64);
        let mut draft = make_model(0, 77, 64);
        let prompt_u32: Vec<u32> = vec![2, 9, 17, 29];
        let max_new = 15;

        let cfg = SpeculativeConfig { draft_k: 4, max_new, temperature: 0.0, top_p: 1.0, seed: 7, stop_tokens: Vec::new() };
        let (spec_toks, stats) = speculative_generate(&mut target, &mut draft, &prompt_u32, &cfg).unwrap();

        assert_eq!(spec_toks.len(), max_new);
        assert_eq!(stats.generated_tokens, max_new);
        assert_eq!(stats.acceptance_rate, 1.0, "identical draft/target weights must yield 100% acceptance");
        assert_eq!(stats.draft_tokens_accepted, stats.draft_tokens_proposed);
        assert!(
            stats.target_steps < stats.generated_tokens,
            "expected target_steps ({}) < generated_tokens ({})",
            stats.target_steps,
            stats.generated_tokens
        );
    }

    #[test]
    fn stochastic_rejection_sampling_and_stop_tokens() {
        let mut target = make_model(0, 51, 64);
        let mut draft = make_model(0, 52, 64);
        let vocab = target.config().vocab_size as u32;
        let prompt_u32: Vec<u32> = vec![3, 14, 15, 92];

        // First run without stop tokens to verify valid tokens and clean execution.
        let cfg = SpeculativeConfig { draft_k: 3, max_new: 10, temperature: 0.8, top_p: 0.9, seed: 12345, stop_tokens: Vec::new() };
        let (toks, stats) = speculative_generate(&mut target, &mut draft, &prompt_u32, &cfg).unwrap();
        assert_eq!(toks.len(), 10);
        assert_eq!(stats.generated_tokens, 10);
        assert!(toks.iter().all(|&t| t < vocab));
        assert!(stats.acceptance_rate >= 0.0 && stats.acceptance_rate <= 1.0);

        // Now mark the 3rd generated token as a stop token with the same seed and verify early stop.
        let stop_tok = toks[2];
        let cfg_stop = SpeculativeConfig { stop_tokens: vec![stop_tok], ..cfg };
        let (stopped_toks, stopped_stats) = speculative_generate(&mut target, &mut draft, &prompt_u32, &cfg_stop).unwrap();
        assert!(!stopped_toks.is_empty());
        assert!(stopped_toks.len() <= 3, "should stop at or before index 2, got len {}", stopped_toks.len());
        assert_eq!(*stopped_toks.last().unwrap(), stop_tok);
        assert_eq!(stopped_stats.generated_tokens, stopped_toks.len());
    }
}
