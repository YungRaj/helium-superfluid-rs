//! Mixture-of-Experts (MoE) top-k routing layer with load-balancing auxiliary loss.

use crate::tensor::{Rng, Tensor};

/// Single SwiGLU expert MLP block inside a Mixture-of-Experts layer.
#[derive(Clone, Debug)]
pub struct ExpertSwiGlu {
    /// Gate projection `[hidden_dim, dim]`.
    pub w_gate: Tensor, // [hidden_dim, dim]
    /// Up projection `[hidden_dim, dim]`.
    pub w_up: Tensor,   // [hidden_dim, dim]
    /// Down projection `[dim, hidden_dim]`.
    pub w_down: Tensor, // [dim, hidden_dim]
}

/// Top-K sparse Mixture-of-Experts layer with auxiliary load-balancing loss.
#[derive(Clone, Debug)]
pub struct MoeLayer {
    /// Gating router weights `[n_experts, dim]`.
    pub router: Tensor, // [n_experts, dim]
    /// Expert MLP blocks.
    pub experts: Vec<ExpertSwiGlu>,
    /// Number of active experts routed per token.
    pub top_k: usize,
}

impl MoeLayer {
    /// Initialize `n_experts` SwiGLU experts and a router projection with `std = 0.02`.
    pub fn new(dim: usize, hidden_dim: usize, n_experts: usize, top_k: usize, rng: &mut Rng) -> Self {
        let std = 0.02f32;
        let experts = (0..n_experts)
            .map(|_| ExpertSwiGlu {
                w_gate: Tensor::randn(&[hidden_dim, dim], std, rng),
                w_up: Tensor::randn(&[hidden_dim, dim], std, rng),
                w_down: Tensor::randn(&[dim, hidden_dim], std, rng),
            })
            .collect();
        Self {
            router: Tensor::randn(&[n_experts, dim], std, rng),
            experts,
            top_k: top_k.min(n_experts).max(1),
        }
    }

    /// Forward pass returning `(output [rows * dim], aux_load_balance_loss)`.
    pub fn forward(&self, x: &[f32], rows: usize, dim: usize, hidden_dim: usize) -> (Vec<f32>, f32) {
        let n_experts = self.experts.len();
        let mut router_logits = vec![0.0f32; rows * n_experts];
        helium_kernels::sgemm(false, true, rows, n_experts, dim, 1.0, x, &self.router.data, 0.0, &mut router_logits);

        let mut out = vec![0.0f32; rows * dim];
        let mut expert_counts = vec![0usize; n_experts];
        let mut expert_prob_sum = vec![0.0f32; n_experts];

        let mut gate_buf = vec![0.0f32; hidden_dim];
        let mut up_buf = vec![0.0f32; hidden_dim];
        let mut swi_buf = vec![0.0f32; hidden_dim];
        let mut exp_out = vec![0.0f32; dim];

        for r in 0..rows {
            let logits = &router_logits[r * n_experts..(r + 1) * n_experts];
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<(usize, f32)> = logits
                .iter()
                .enumerate()
                .map(|(i, &l)| (i, (l - max_l).exp()))
                .collect();
            let sum: f32 = probs.iter().map(|p| p.1).sum();
            for p in &mut probs {
                p.1 /= sum;
                expert_prob_sum[p.0] += p.1;
            }
            probs.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            let top_sum: f32 = probs[..self.top_k].iter().map(|p| p.1).sum();
            let xr = &x[r * dim..(r + 1) * dim];

            for &(e_idx, p) in &probs[..self.top_k] {
                expert_counts[e_idx] += 1;
                let w = p / top_sum.max(1e-6);
                let exp = &self.experts[e_idx];
                helium_kernels::sgemm(false, true, 1, hidden_dim, dim, 1.0, xr, &exp.w_gate.data, 0.0, &mut gate_buf);
                helium_kernels::sgemm(false, true, 1, hidden_dim, dim, 1.0, xr, &exp.w_up.data, 0.0, &mut up_buf);
                helium_kernels::swiglu_fwd(&gate_buf, &up_buf, &mut swi_buf);
                helium_kernels::sgemm(false, true, 1, dim, hidden_dim, 1.0, &swi_buf, &exp.w_down.data, 0.0, &mut exp_out);
                for d in 0..dim {
                    out[r * dim + d] += w * exp_out[d];
                }
            }
        }

        // Switch-style auxiliary load-balancing loss: N * sum_i (f_i * P_i)
        let mut aux_loss = 0.0f32;
        let denom = (rows * self.top_k).max(1) as f32;
        for i in 0..n_experts {
            let fi = expert_counts[i] as f32 / denom;
            let pi = expert_prob_sum[i] / rows.max(1) as f32;
            aux_loss += fi * pi;
        }
        aux_loss *= n_experts as f32;

        (out, aux_loss)
    }
}
