//! Pure training math for the Qwen3-MoE CLI (DPO, GRPO, KL estimator, LR schedule, perplexity).
//!
//! Everything here is backend-free and unit-tested (including finite-difference gradient checks), so the
//! training loops only glue these functions to `GpuQwen3Moe::forward_backward(TokenLoss::Logprob(..))`, whose
//! hook receives per-token target log-probs `logp[i]` and must return `(loss, dloss/dlogp)`.

/// Deterministic SplitMix64 RNG (shuffling, sampling indices).
#[derive(Clone, Debug)]
pub struct SplitMix(pub u64);

impl SplitMix {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

/// Linear warmup (from `base/warmup` at step 0 to `base` at step `warmup-1`), then cosine decay from `base`
/// to `min_lr` reaching `min_lr` at the last step (`total-1`). `step` is 0-based.
pub fn lr_at(step: usize, total: usize, warmup: usize, base: f32, min_lr: f32) -> f32 {
    if warmup > 0 && step < warmup {
        return base * (step + 1) as f32 / warmup as f32;
    }
    let decay_steps = total.saturating_sub(warmup);
    if decay_steps <= 1 {
        return base;
    }
    let p = ((step - warmup) as f64 / (decay_steps - 1) as f64).clamp(0.0, 1.0);
    let c = 0.5 * (1.0 + (std::f64::consts::PI * p).cos());
    (min_lr as f64 + (base - min_lr) as f64 * c) as f32
}

/// Numerically stable `log(sigmoid(x))`.
pub fn log_sigmoid(x: f64) -> f64 {
    if x >= 0.0 { -(-x).exp().ln_1p() } else { x - x.exp().ln_1p() }
}

pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Sigmoid DPO (Rafailov et al. 2023) with optional label smoothing (cDPO, Mitchell 2023) for one pair.
///
/// `z = beta * ((pi_c - ref_c) - (pi_r - ref_r))`, `loss = -(1-eps) log sigma(z) - eps log sigma(-z)`.
/// Inputs are sequence log-probs (sums over response tokens). Returns `(loss, dloss/dpi_c, dloss/dpi_r)`;
/// every response token of the chosen sequence gets gradient `dloss/dpi_c` (sum rule), same for rejected.
pub fn dpo_pair(pi_c: f64, pi_r: f64, ref_c: f64, ref_r: f64, beta: f64, label_smoothing: f64) -> (f64, f64, f64) {
    let z = beta * ((pi_c - ref_c) - (pi_r - ref_r));
    let eps = label_smoothing;
    let loss = -(1.0 - eps) * log_sigmoid(z) - eps * log_sigmoid(-z);
    // d/dz [-log sigma(z)] = -sigma(-z); d/dz [-log sigma(-z)] = sigma(z)
    let dz = -(1.0 - eps) * sigmoid(-z) + eps * sigmoid(z);
    (loss, beta * dz, -beta * dz)
}

/// Group-relative advantages (GRPO, Shao et al. 2024): rewards are laid out group by group
/// (`rewards.len() == n_groups * group`); `A_i = (r_i - mean_g)` divided by the group's sample standard
/// deviation (+`eps`) when `scale_std` (set `false` for the "Dr. GRPO" mean-only variant). A group with zero
/// variance gets all-zero advantages.
pub fn group_advantages(rewards: &[f32], group: usize, scale_std: bool, eps: f32) -> Vec<f32> {
    assert!(group > 0 && rewards.len() % group == 0, "rewards must be a whole number of groups");
    let mut out = vec![0.0f32; rewards.len()];
    for (g, chunk) in rewards.chunks(group).enumerate() {
        let n = chunk.len() as f64;
        let mean = chunk.iter().map(|&r| r as f64).sum::<f64>() / n;
        let var = if chunk.len() > 1 { chunk.iter().map(|&r| (r as f64 - mean).powi(2)).sum::<f64>() / (n - 1.0) } else { 0.0 };
        let std = var.sqrt();
        for (i, &r) in chunk.iter().enumerate() {
            let a = r as f64 - mean;
            out[g * group + i] = if std < 1e-12 {
                0.0
            } else if scale_std {
                (a / (std + eps as f64)) as f32
            } else {
                a as f32
            };
        }
    }
    out
}

/// Schulman's unbiased, always-positive "k3" KL estimator of `KL(pi || ref)` per token:
/// `k = exp(ref - logp) - (ref - logp) - 1`. Returns `(k, dk/dlogp)` with `dk/dlogp = 1 - exp(ref - logp)`.
pub fn kl_k3(logp: f64, ref_logp: f64) -> (f64, f64) {
    let d = (ref_logp - logp).clamp(-30.0, 30.0);
    let e = d.exp();
    (e - d - 1.0, 1.0 - e)
}

/// Per-token PPO-clip surrogate `min(rho*A, clip(rho, 1-eps_lo, 1+eps_hi)*A)` with `rho = exp(logp - old)`.
/// Returns `(objective, dobjective/dlogp, clipped)`. When the clipped branch is active the gradient is 0.
pub fn clipped_surrogate(logp: f64, old_logp: f64, adv: f64, eps_lo: f64, eps_hi: f64) -> (f64, f64, bool) {
    let rho = (logp - old_logp).clamp(-30.0, 30.0).exp();
    let unclipped = rho * adv;
    let rc = rho.clamp(1.0 - eps_lo, 1.0 + eps_hi);
    let clipped = rc * adv;
    if clipped < unclipped {
        // the pessimistic (clipped) branch is selected -> constant in logp
        (clipped, 0.0, true)
    } else {
        (unclipped, unclipped, false)
    }
}

/// How the GRPO per-token objective is averaged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LossNorm {
    /// Original GRPO: mean over tokens within each sequence, then mean over sequences.
    Seq,
    /// DAPO-style: sum over all tokens divided by the total number of completion tokens.
    Token,
}

#[derive(Clone, Copy, Debug)]
pub struct GrpoConfig {
    pub eps_lo: f64,
    pub eps_hi: f64,
    /// KL penalty coefficient (0 disables the reference model).
    pub beta: f64,
    pub norm: LossNorm,
}

impl Default for GrpoConfig {
    fn default() -> Self {
        Self { eps_lo: 0.2, eps_hi: 0.2, beta: 0.04, norm: LossNorm::Seq }
    }
}

/// One sampled completion inside a flattened `[rows * seq]` token grid: completion tokens are the positions
/// `start..end` (indices into the per-token arrays).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct SeqSpan {
    pub start: usize,
    pub end: usize,
    pub adv: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GrpoStats {
    pub loss: f64,
    pub kl_sum: f64,
    pub clipped: usize,
    pub tokens: usize,
}

/// GRPO loss over the spans of one micro-batch and its gradient w.r.t. every per-token log-prob.
///
/// `loss = -(1/D) sum_i w_i sum_{t in span_i} [surr_t - beta * k3_t]` with `w_i = 1/|span_i|` and
/// `D = denom` (number of sequences in the whole optimizer step) for [`LossNorm::Seq`], or `w_i = 1` and
/// `D = denom` (total completion tokens in the step) for [`LossNorm::Token`]. Using the step-global `denom`
/// makes gradient accumulation over micro-batches exact. `ref_logp` may be empty when `beta == 0`.
#[allow(dead_code)]
pub fn grpo_loss(spans: &[SeqSpan], logp: &[f32], old_logp: &[f32], ref_logp: &[f32], c: &GrpoConfig, denom: f64) -> (GrpoStats, Vec<f32>) {
    let mut grad = vec![0.0f32; logp.len()];
    let mut st = GrpoStats::default();
    for s in spans {
        let len = s.end - s.start;
        if len == 0 {
            continue;
        }
        let w = match c.norm {
            LossNorm::Seq => 1.0 / len as f64,
            LossNorm::Token => 1.0,
        } / denom;
        for t in s.start..s.end {
            let (obj, dobj, clipped) = clipped_surrogate(logp[t] as f64, old_logp[t] as f64, s.adv as f64, c.eps_lo, c.eps_hi);
            let (mut k, mut dk) = (0.0, 0.0);
            if c.beta != 0.0 {
                (k, dk) = kl_k3(logp[t] as f64, ref_logp[t] as f64);
            }
            st.loss -= w * (obj - c.beta * k);
            grad[t] = (-w * (dobj - c.beta * dk)) as f32;
            st.kl_sum += k;
            st.clipped += clipped as usize;
            st.tokens += 1;
        }
    }
    (st, grad)
}

/// Masked GRPO loss over rows of a `[rows, seq]` micro-batch: for each row `r`, only positions `t` where
/// `targets[r * seq + t] != -100` contribute to the policy gradient, KL penalty, and token count.
/// Supports arbitrary disjoint assistant spans (multi-turn trajectories with masked tool-feedback tokens).
pub fn grpo_loss_masked(
    row_advs: &[f32],
    targets: &[i32],
    seq: usize,
    logp: &[f32],
    old_logp: &[f32],
    ref_logp: &[f32],
    c: &GrpoConfig,
    denom: f64,
) -> (GrpoStats, Vec<f32>) {
    let mut grad = vec![0.0f32; logp.len()];
    let mut st = GrpoStats::default();
    for (r, &adv) in row_advs.iter().enumerate() {
        let row_start = r * seq;
        let row_end = (row_start + seq).min(targets.len()).min(logp.len());
        let len = targets[row_start..row_end].iter().filter(|&&t| t != -100).count();
        if len == 0 {
            continue;
        }
        let w = match c.norm {
            LossNorm::Seq => 1.0 / len as f64,
            LossNorm::Token => 1.0,
        } / denom;
        for t in row_start..row_end {
            if targets[t] == -100 {
                continue;
            }
            let (obj, dobj, clipped) = clipped_surrogate(logp[t] as f64, old_logp[t] as f64, adv as f64, c.eps_lo, c.eps_hi);
            let (mut k, mut dk) = (0.0, 0.0);
            if c.beta != 0.0 {
                (k, dk) = kl_k3(logp[t] as f64, ref_logp[t] as f64);
            }
            st.loss -= w * (obj - c.beta * k);
            grad[t] = (-w * (dobj - c.beta * dk)) as f32;
            st.kl_sum += k;
            st.clipped += clipped as usize;
            st.tokens += 1;
        }
    }
    (st, grad)
}

/// Perplexity from a summed negative log-likelihood.
pub fn perplexity(nll_sum: f64, count: usize) -> f64 {
    if count == 0 { f64::NAN } else { (nll_sum / count as f64).exp() }
}

/// Sum per-token values over rows of a `[rows, seq]` grid.
pub fn row_sums(v: &[f32], rows: usize, seq: usize) -> Vec<f64> {
    (0..rows).map(|r| v[r * seq..(r + 1) * seq].iter().map(|&x| x as f64).sum()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lr_schedule_endpoints() {
        let (b, m) = (1e-3f32, 1e-5f32);
        assert!((lr_at(0, 100, 10, b, m) - b / 10.0).abs() < 1e-9);
        assert!((lr_at(9, 100, 10, b, m) - b).abs() < 1e-9);
        assert!((lr_at(10, 100, 10, b, m) - b).abs() < 1e-9);
        assert!((lr_at(99, 100, 10, b, m) - m).abs() < 1e-9);
        let mid = lr_at(10 + 89 / 2, 100, 10, b, m);
        assert!(mid < b && mid > m);
        // monotone decay after warmup
        let mut prev = f32::MAX;
        for s in 10..100 {
            let l = lr_at(s, 100, 10, b, m);
            assert!(l <= prev + 1e-12);
            prev = l;
        }
        assert_eq!(lr_at(0, 1, 0, b, m), b);
    }

    #[test]
    fn log_sigmoid_stable() {
        assert!((log_sigmoid(0.0) + 2f64.ln()).abs() < 1e-12);
        assert!(log_sigmoid(-800.0).is_finite() && (log_sigmoid(-800.0) + 800.0).abs() < 1e-9);
        assert!(log_sigmoid(800.0).abs() < 1e-12);
        assert!((sigmoid(2.0) + sigmoid(-2.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn dpo_known_answers_and_fd() {
        // equal policy and reference -> z = 0 -> loss ln 2, grads -/+ beta/2
        let (l, gc, gr) = dpo_pair(-5.0, -7.0, -5.0, -7.0, 0.1, 0.0);
        assert!((l - 2f64.ln()).abs() < 1e-12);
        assert!((gc + 0.05).abs() < 1e-12 && (gr - 0.05).abs() < 1e-12);
        // increasing the chosen margin lowers the loss
        let (l2, _, _) = dpo_pair(-4.0, -7.0, -5.0, -7.0, 0.1, 0.0);
        assert!(l2 < l);
        // finite differences, with and without label smoothing
        for &ls in &[0.0, 0.1] {
            let (pc, pr, rc, rr, b) = (-3.2, -4.1, -3.9, -3.5, 0.5);
            let (_, gc, gr) = dpo_pair(pc, pr, rc, rr, b, ls);
            let h = 1e-6;
            let fc = (dpo_pair(pc + h, pr, rc, rr, b, ls).0 - dpo_pair(pc - h, pr, rc, rr, b, ls).0) / (2.0 * h);
            let fr = (dpo_pair(pc, pr + h, rc, rr, b, ls).0 - dpo_pair(pc, pr - h, rc, rr, b, ls).0) / (2.0 * h);
            assert!((gc - fc).abs() < 1e-7, "{gc} {fc}");
            assert!((gr - fr).abs() < 1e-7, "{gr} {fr}");
        }
    }

    #[test]
    fn advantages_normalized_per_group() {
        let r = [1.0, 0.0, 0.0, 1.0, 0.5, 0.5, 0.5, 0.5];
        let a = group_advantages(&r, 4, true, 0.0);
        // group 0: mean .5, sample std sqrt(1/3)
        let s = (1.0f64 / 3.0).sqrt();
        assert!((a[0] as f64 - 0.5 / s).abs() < 1e-6 && (a[1] as f64 + 0.5 / s).abs() < 1e-6);
        assert!(a[..4].iter().map(|&x| x as f64).sum::<f64>().abs() < 1e-6);
        // zero-variance group -> zeros
        assert!(a[4..].iter().all(|&x| x == 0.0));
        // mean-only variant
        let b = group_advantages(&r, 4, false, 0.0);
        assert_eq!(&b[..4], &[0.5, -0.5, -0.5, 0.5]);
    }

    #[test]
    fn kl_k3_properties() {
        let (k, d) = kl_k3(-1.0, -1.0);
        assert!(k.abs() < 1e-15 && d.abs() < 1e-15);
        for &(a, b) in &[(-1.0, -2.0), (-3.0, -0.5), (-0.1, -0.2)] {
            let (k, d) = kl_k3(a, b);
            assert!(k >= 0.0);
            let h = 1e-6;
            let fd = (kl_k3(a + h, b).0 - kl_k3(a - h, b).0) / (2.0 * h);
            assert!((d - fd).abs() < 1e-6);
        }
        // E_{x~p}[k3] == KL(p||q) for a discrete distribution
        let p = [0.5f64, 0.3, 0.2];
        let q = [0.2f64, 0.5, 0.3];
        let est: f64 = (0..3).map(|i| p[i] * kl_k3(p[i].ln(), q[i].ln()).0).sum();
        let kl: f64 = (0..3).map(|i| p[i] * (p[i] / q[i]).ln()).sum();
        assert!((est - kl).abs() < 1e-12);
    }

    #[test]
    fn clipping_rules() {
        let e = 0.2;
        // ratio 1: unclipped, gradient A
        let (o, d, c) = clipped_surrogate(-1.0, -1.0, 2.0, e, e);
        assert!((o - 2.0).abs() < 1e-12 && (d - 2.0).abs() < 1e-12 && !c);
        // positive advantage, ratio above 1+eps -> clipped, no gradient
        let (o, d, c) = clipped_surrogate(-1.0 + 0.5, -1.0, 1.0, e, e);
        assert!(c && d == 0.0 && (o - 1.2).abs() < 1e-12);
        // positive advantage, ratio below 1-eps -> NOT clipped (pessimistic min keeps rho*A)
        let (_, d, c) = clipped_surrogate(-1.0 - 0.5, -1.0, 1.0, e, e);
        assert!(!c && d > 0.0);
        // negative advantage, ratio below 1-eps -> clipped
        let (_, d, c) = clipped_surrogate(-1.0 - 0.5, -1.0, -1.0, e, e);
        assert!(c && d == 0.0);
        // negative advantage, ratio above 1+eps -> unclipped, gradient rho*A
        let (_, d, c) = clipped_surrogate(-1.0 + 0.5, -1.0, -1.0, e, e);
        assert!(!c && (d + 0.5f64.exp()).abs() < 1e-12);
    }

    #[test]
    fn grpo_loss_matches_finite_differences() {
        let logp: Vec<f32> = vec![-1.0, -0.7, -2.0, -0.3, -1.4, -0.9, -0.2, -3.0];
        let old: Vec<f32> = vec![-1.1, -0.6, -2.0, -0.35, -1.0, -0.95, -0.25, -2.9];
        let rf: Vec<f32> = vec![-1.2, -0.5, -1.8, -0.4, -1.3, -1.0, -0.3, -2.5];
        let spans = [SeqSpan { start: 1, end: 4, adv: 0.8 }, SeqSpan { start: 5, end: 8, adv: -1.3 }];
        for norm in [LossNorm::Seq, LossNorm::Token] {
            let c = GrpoConfig { eps_lo: 0.2, eps_hi: 0.28, beta: 0.05, norm };
            let denom = 2.0;
            let (st, g) = grpo_loss(&spans, &logp, &old, &rf, &c, denom);
            assert_eq!(g[0], 0.0);
            assert_eq!(g[4], 0.0);
            assert_eq!(st.tokens, 6);
            for i in 0..logp.len() {
                let h = 1e-3f32;
                let mut lp = logp.clone();
                lp[i] += h;
                let up = grpo_loss(&spans, &lp, &old, &rf, &c, denom).0.loss;
                lp[i] -= 2.0 * h;
                let dn = grpo_loss(&spans, &lp, &old, &rf, &c, denom).0.loss;
                let fd = (up - dn) / (2.0 * h as f64);
                assert!((g[i] as f64 - fd).abs() < 2e-3, "{norm:?} {i}: {} vs {fd}", g[i]);
            }
        }
        // on-policy (old == logp), no KL: gradient = -A/(|o| * G) per token
        let c = GrpoConfig { beta: 0.0, ..Default::default() };
        let (_, g) = grpo_loss(&spans, &logp, &logp, &[], &c, 2.0);
        assert!((g[1] as f64 + 0.8 / 3.0 / 2.0).abs() < 1e-6);
        assert!((g[6] as f64 - 1.3 / 3.0 / 2.0).abs() < 1e-6);
    }

    #[test]
    fn grpo_loss_masked_ignores_tool_and_prompt_tokens() {
        // 1 row of 8 positions: prompt [0], asst1 [1,2], tool [3,4], asst2 [5,6], pad [7]
        let targets = [-100, 10, 11, -100, -100, 12, 13, -100];
        let logp = vec![-1.0, -0.7, -2.0, -5.0, -5.0, -0.9, -0.2, -3.0];
        let old = vec![-1.1, -0.6, -2.0, -1.0, -1.0, -0.95, -0.25, -2.9];
        let rf = vec![-1.2, -0.5, -1.8, -0.1, -0.1, -1.0, -0.3, -2.5];
        for norm in [LossNorm::Seq, LossNorm::Token] {
            let c = GrpoConfig { eps_lo: 0.2, eps_hi: 0.28, beta: 0.05, norm };
            let (st, g) = grpo_loss_masked(&[0.8], &targets, 8, &logp, &old, &rf, &c, 1.0);
            assert_eq!(st.tokens, 4);
            for &masked_i in &[0usize, 3, 4, 7] {
                assert_eq!(g[masked_i], 0.0, "masked pos {masked_i} must have 0 grad");
            }
            for &active_i in &[1usize, 2, 5, 6] {
                let h = 1e-3f32;
                let mut lp = logp.clone();
                lp[active_i] += h;
                let up = grpo_loss_masked(&[0.8], &targets, 8, &lp, &old, &rf, &c, 1.0).0.loss;
                lp[active_i] -= 2.0 * h;
                let dn = grpo_loss_masked(&[0.8], &targets, 8, &lp, &old, &rf, &c, 1.0).0.loss;
                let fd = (up - dn) / (2.0 * h as f64);
                assert!((g[active_i] as f64 - fd).abs() < 2e-3, "{norm:?} {active_i}: {} vs {fd}", g[active_i]);
            }
        }
    }

    #[test]
    fn misc_helpers() {
        assert!((perplexity(2f64.ln() * 10.0, 10) - 2.0).abs() < 1e-12);
        assert_eq!(row_sums(&[1.0, 2.0, 3.0, 4.0], 2, 2), vec![3.0, 7.0]);
        let mut r = SplitMix(1);
        let mut v: Vec<usize> = (0..10).collect();
        r.shuffle(&mut v);
        let mut s = v.clone();
        s.sort();
        assert_eq!(s, (0..10).collect::<Vec<_>>());
    }
}
