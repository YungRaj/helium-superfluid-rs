//! SOTA token sampling: Temperature, Top-K, Top-P (nucleus), Min-P, and Repetition Penalty.

use crate::tensor::Rng;

/// Token sampling hyperparameters for autoregressive decoding.
#[derive(Clone, Debug)]
pub struct SamplerConfig {
    /// Softmax temperature (`<= 0.0` selects greedy argmax decoding).
    pub temperature: f32,
    /// Top-K truncation (`0` disables).
    pub top_k: usize,
    /// Nucleus (top-p) cumulative probability threshold (`>= 1.0` disables).
    pub top_p: f32,
    /// Min-P relative probability threshold (`<= 0.0` disables).
    pub min_p: f32,
    /// Multiplicative penalty applied to tokens already present in `history`.
    pub repetition_penalty: f32,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repetition_penalty: 1.05,
        }
    }
}

/// Generation-only repetition penalty (HF / vLLM semantics: each *distinct* token in `generated` has its logit
/// divided by `penalty` if positive, multiplied if negative). Unlike `SamplerConfig::repetition_penalty`, this
/// applies under greedy decoding too, and callers pass only generated tokens, so prompt text (e.g. the option
/// letters of a multiple-choice question) is never penalized.
pub fn apply_generation_penalty(logits: &mut [f32], generated: &[i32], penalty: f32) {
    if (penalty - 1.0).abs() < 1e-6 || !penalty.is_finite() || penalty <= 0.0 {
        return;
    }
    let mut seen = std::collections::HashSet::with_capacity(generated.len());
    for &tok in generated {
        if tok < 0 || !seen.insert(tok) {
            continue;
        }
        if let Some(v) = logits.get_mut(tok as usize) {
            *v = if *v > 0.0 { *v / penalty } else { *v * penalty };
        }
    }
}

/// Sample the next token ID from `logits` given prior `history` and `cfg`.
pub fn sample_token(
    logits: &[f32],
    history: &[i32],
    cfg: &SamplerConfig,
    rng: &mut Rng,
) -> i32 {
    if cfg.temperature <= 0.0 {
        let mut best_idx = 0;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as i32;
    }

    let mut scaled: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v))
        .collect();

    // Repetition penalty on recent window
    if (cfg.repetition_penalty - 1.0).abs() > 1e-4 && !history.is_empty() {
        let window = history.len().saturating_sub(128);
        // once per *distinct* token (HF / vLLM semantics): per-occurrence division compounded to penalty^k,
        // crushing tokens a tool call needs repeatedly (`"`, `,`, `{`, newlines)
        let mut seen = std::collections::HashSet::with_capacity(128);
        for &tok in &history[window..] {
            if !seen.insert(tok) {
                continue;
            }
            if let Some(item) = scaled.get_mut(tok as usize) {
                if item.1 > 0.0 {
                    item.1 /= cfg.repetition_penalty;
                } else {
                    item.1 *= cfg.repetition_penalty;
                }
            }
        }
    }

    // Apply temperature and find max logit in one pass
    let inv_temp = 1.0 / cfg.temperature;
    let mut max_l = f32::NEG_INFINITY;
    for item in &mut scaled {
        item.1 *= inv_temp;
        if item.1 > max_l {
            max_l = item.1;
        }
    }

    if cfg.top_k > 0 && cfg.top_k < scaled.len() {
        // O(V) partition to top_k, then sort only the top_k elements (100x faster than full vocab sort).
        let k = cfg.top_k;
        scaled.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        scaled.truncate(k);
        scaled.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    } else {
        // Prune negligible tail (exp(-20) ~ 2e-9) before sorting so we sort tens instead of 150k logits.
        let floor = max_l - 20.0;
        scaled.retain(|&(_, l)| l >= floor);
        scaled.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    }

    let max_logit = scaled[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(scaled.len());
    let mut sum = 0.0f32;
    for &(idx, l) in &scaled {
        let p = (l - max_logit).exp();
        sum += p;
        probs.push((idx, p));
    }
    for p in &mut probs {
        p.1 /= sum;
    }

    // Min-P filter
    if cfg.min_p > 0.0 {
        let threshold = probs[0].1 * cfg.min_p;
        probs.retain(|&(_, p)| p >= threshold);
    }

    // Top-P (nucleus) filter
    if cfg.top_p < 1.0 && !probs.is_empty() {
        let mut cum = 0.0f32;
        let mut cutoff = probs.len();
        for (i, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= cfg.top_p {
                cutoff = i + 1;
                break;
            }
        }
        probs.truncate(cutoff);
    }

    let final_sum: f32 = probs.iter().map(|&(_, p)| p).sum();
    let r = rng.next_f32() * final_sum;
    let mut acc = 0.0f32;
    for &(idx, p) in &probs {
        acc += p;
        if acc >= r {
            return idx as i32;
        }
    }
    probs[0].0 as i32
}
