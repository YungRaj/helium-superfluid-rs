//! SOTA Decoder-Only Transformer for Helium Superfluid:
//! - Pre-RMSNorm
//! - Grouped-Query Attention (GQA) with optional QK-Norm
//! - Rotary Position Embeddings (RoPE)
//! - Online-softmax Causal Attention (forward + backward)
//! - SwiGLU Feed-Forward Network
//! - KV-Cache autoregressive inference

use crate::config::ModelConfig;
use crate::moe::MoeLayer;
use crate::tensor::{Rng, Tensor};

#[derive(Clone, Debug)]
pub struct BlockWeights {
    pub attn_norm: Tensor,        // [dim]
    pub wq: Tensor,               // [q_dim, dim]
    pub wk: Tensor,               // [kv_dim, dim]
    pub wv: Tensor,               // [kv_dim, dim]
    pub wo: Tensor,               // [dim, q_dim]
    pub bq: Option<Tensor>,       // [q_dim]
    pub bk: Option<Tensor>,       // [kv_dim]
    pub bv: Option<Tensor>,       // [kv_dim]
    pub q_norm: Option<Tensor>,   // [head_dim]
    pub k_norm: Option<Tensor>,   // [head_dim]
    pub ffn_norm: Tensor,         // [dim]
    pub w_gate: Tensor,           // [hidden_dim, dim]
    pub w_up: Tensor,             // [hidden_dim, dim]
    pub w_down: Tensor,           // [dim, hidden_dim]
    pub moe: Option<MoeLayer>,    // Optional Sparse MoE experts
}

#[derive(Clone, Debug)]
pub struct Transformer {
    pub config: ModelConfig,
    pub tok_embeddings: Tensor,   // [vocab_size, dim]
    pub layers: Vec<BlockWeights>,
    pub norm: Tensor,             // [dim]
    pub lm_head: Option<Tensor>,  // [vocab_size, dim] if !tie_word_embeddings
}

#[derive(Clone, Debug)]
pub struct KvCache {
    /// Per-layer cached keys: [max_seq_len, kv_dim]
    pub k: Vec<Vec<f32>>,
    /// Per-layer cached values: [max_seq_len, kv_dim]
    pub v: Vec<Vec<f32>>,
    pub len: usize,
    pub max_seq_len: usize,
    pub kv_dim: usize,
}

impl KvCache {
    pub fn new(config: &ModelConfig) -> Self {
        let kv_dim = config.n_kv_heads * config.head_dim;
        let cap = config.max_seq_len * kv_dim;
        Self {
            k: (0..config.n_layers).map(|_| vec![0.0; cap]).collect(),
            v: (0..config.n_layers).map(|_| vec![0.0; cap]).collect(),
            len: 0,
            max_seq_len: config.max_seq_len,
            kv_dim,
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }
}

struct BlockActivations {
    x_in: Vec<f32>,
    attn_norm_out: Vec<f32>,
    attn_inv_rms: Vec<f32>,
    q_raw: Vec<f32>,
    k_raw: Vec<f32>,
    q_norm_inv_rms: Vec<f32>,
    k_norm_inv_rms: Vec<f32>,
    q_rope: Vec<f32>,
    k_rope: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    lse: Vec<f32>,
    x_mid: Vec<f32>,
    ffn_norm_out: Vec<f32>,
    ffn_inv_rms: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    swiglu_out: Vec<f32>,
}

impl Transformer {
    pub fn new(config: ModelConfig, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let mut rng = Rng::new(seed);
        let std_base = 0.02f32;
        let resid_scale = 1.0 / (2.0 * config.n_layers as f32).sqrt();

        let tok_embeddings = Tensor::randn(&[config.vocab_size, config.dim], std_base, &mut rng);
        let q_dim = config.n_heads * config.head_dim;
        let kv_dim = config.n_kv_heads * config.head_dim;

        let mut layers = Vec::with_capacity(config.n_layers);
        for _ in 0..config.n_layers {
            layers.push(BlockWeights {
                attn_norm: Tensor::ones(&[config.dim]),
                wq: Tensor::randn(&[q_dim, config.dim], std_base, &mut rng),
                wk: Tensor::randn(&[kv_dim, config.dim], std_base, &mut rng),
                wv: Tensor::randn(&[kv_dim, config.dim], std_base, &mut rng),
                wo: Tensor::randn(&[config.dim, q_dim], std_base * resid_scale, &mut rng),
                bq: None,
                bk: None,
                bv: None,
                q_norm: if config.qk_norm {
                    Some(Tensor::ones(&[config.head_dim]))
                } else {
                    None
                },
                k_norm: if config.qk_norm {
                    Some(Tensor::ones(&[config.head_dim]))
                } else {
                    None
                },
                ffn_norm: Tensor::ones(&[config.dim]),
                w_gate: Tensor::randn(&[config.hidden_dim, config.dim], std_base, &mut rng),
                w_up: Tensor::randn(&[config.hidden_dim, config.dim], std_base, &mut rng),
                w_down: Tensor::randn(&[config.dim, config.hidden_dim], std_base * resid_scale, &mut rng),
                moe: if config.n_experts > 1 {
                    Some(MoeLayer::new(
                        config.dim,
                        config.hidden_dim,
                        config.n_experts,
                        config.n_experts_per_tok,
                        &mut rng,
                    ))
                } else {
                    None
                },
            });
        }

        let norm = Tensor::ones(&[config.dim]);
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(Tensor::randn(&[config.vocab_size, config.dim], std_base, &mut rng))
        };

        Ok(Self {
            config,
            tok_embeddings,
            layers,
            norm,
            lm_head,
        })
    }

    /// Flat mutable view of all parameters in deterministic order (for optimizer & checkpointing).
    pub fn params_mut(&mut self) -> Vec<&mut Tensor> {
        let mut out = Vec::new();
        out.push(&mut self.tok_embeddings);
        for l in &mut self.layers {
            out.push(&mut l.attn_norm);
            out.push(&mut l.wq);
            out.push(&mut l.wk);
            out.push(&mut l.wv);
            out.push(&mut l.wo);
            if let Some(qn) = &mut l.q_norm {
                out.push(qn);
            }
            if let Some(kn) = &mut l.k_norm {
                out.push(kn);
            }
            out.push(&mut l.ffn_norm);
            out.push(&mut l.w_gate);
            out.push(&mut l.w_up);
            out.push(&mut l.w_down);
            if let Some(moe) = &mut l.moe {
                out.push(&mut moe.router);
                for exp in &mut moe.experts {
                    out.push(&mut exp.w_gate);
                    out.push(&mut exp.w_up);
                    out.push(&mut exp.w_down);
                }
            }
        }
        out.push(&mut self.norm);
        if let Some(head) = &mut self.lm_head {
            out.push(head);
        }
        out
    }

    pub fn params(&self) -> Vec<&Tensor> {
        let mut out = Vec::new();
        out.push(&self.tok_embeddings);
        for l in &self.layers {
            out.push(&l.attn_norm);
            out.push(&l.wq);
            out.push(&l.wk);
            out.push(&l.wv);
            out.push(&l.wo);
            if let Some(qn) = &l.q_norm {
                out.push(qn);
            }
            if let Some(kn) = &l.k_norm {
                out.push(kn);
            }
            out.push(&l.ffn_norm);
            out.push(&l.w_gate);
            out.push(&l.w_up);
            out.push(&l.w_down);
            if let Some(moe) = &l.moe {
                out.push(&moe.router);
                for exp in &moe.experts {
                    out.push(&exp.w_gate);
                    out.push(&exp.w_up);
                    out.push(&exp.w_down);
                }
            }
        }
        out.push(&self.norm);
        if let Some(head) = &self.lm_head {
            out.push(head);
        }
        out
    }

    /// Allocate zeroed gradient buffers matching `params()`.
    pub fn alloc_grads(&self) -> Vec<Tensor> {
        self.params().into_iter().map(|p| Tensor::zeros(&p.shape)).collect()
    }

    /// Fast inference forward pass with KV-cache.
    /// `tokens` has length `seq_q` (batch = 1). Returns logits for the LAST token `[vocab_size]`.
    pub fn forward_infer(&self, tokens: &[i32], kv_cache: &mut KvCache) -> Result<Vec<f32>, String> {
        let seq_q = tokens.len();
        if seq_q == 0 {
            return Err("Empty token slice".into());
        }
        let pos_offset = kv_cache.len;
        let seq_kv = pos_offset + seq_q;
        if seq_kv > kv_cache.max_seq_len {
            return Err(format!(
                "Sequence length {seq_kv} exceeds max_seq_len {}",
                kv_cache.max_seq_len
            ));
        }

        let cfg = &self.config;
        let dim = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();

        let mut x = vec![0.0f32; seq_q * dim];
        for (t, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(cfg.vocab_size - 1);
            x[t * dim..(t + 1) * dim]
                .copy_from_slice(&self.tok_embeddings.data[tid * dim..(tid + 1) * dim]);
        }

        let mut norm_buf = vec![0.0f32; seq_q * dim];
        let mut q = vec![0.0f32; seq_q * q_dim];
        let mut k = vec![0.0f32; seq_q * kv_dim];
        let mut v = vec![0.0f32; seq_q * kv_dim];
        let mut attn_out = vec![0.0f32; seq_q * q_dim];
        let mut proj_out = vec![0.0f32; seq_q * dim];
        let mut gate = vec![0.0f32; seq_q * cfg.hidden_dim];
        let mut up = vec![0.0f32; seq_q * cfg.hidden_dim];
        let mut swiglu = vec![0.0f32; seq_q * cfg.hidden_dim];

        for (layer_idx, l) in self.layers.iter().enumerate() {
            helium_kernels::rmsnorm_fwd(&x, &l.attn_norm.data, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);

            // Q, K, V projections: [seq_q, dim] @ [out_dim, dim]^T
            helium_kernels::sgemm(false, true, seq_q, q_dim, dim, 1.0, &norm_buf, &l.wq.data, 0.0, &mut q);
            helium_kernels::sgemm(false, true, seq_q, kv_dim, dim, 1.0, &norm_buf, &l.wk.data, 0.0, &mut k);
            helium_kernels::sgemm(false, true, seq_q, kv_dim, dim, 1.0, &norm_buf, &l.wv.data, 0.0, &mut v);

            if let Some(bq) = &l.bq {
                for s in 0..seq_q {
                    for d in 0..q_dim {
                        q[s * q_dim + d] += bq.data[d];
                    }
                }
            }
            if let Some(bk) = &l.bk {
                for s in 0..seq_q {
                    for d in 0..kv_dim {
                        k[s * kv_dim + d] += bk.data[d];
                    }
                }
            }
            if let Some(bv) = &l.bv {
                for s in 0..seq_q {
                    for d in 0..kv_dim {
                        v[s * kv_dim + d] += bv.data[d];
                    }
                }
            }

            if let Some(qn) = &l.q_norm {
                let mut qn_out = vec![0.0f32; q.len()];
                helium_kernels::rmsnorm_fwd(&q, &qn.data, &mut qn_out, None, seq_q * cfg.n_heads, cfg.head_dim, cfg.rms_norm_eps);
                q.copy_from_slice(&qn_out);
            }
            if let Some(kn) = &l.k_norm {
                let mut kn_out = vec![0.0f32; k.len()];
                helium_kernels::rmsnorm_fwd(&k, &kn.data, &mut kn_out, None, seq_q * cfg.n_kv_heads, cfg.head_dim, cfg.rms_norm_eps);
                k.copy_from_slice(&kn_out);
            }

            helium_kernels::rope_fwd(
                &mut q,
                Some(&mut k),
                1,
                seq_q,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                pos_offset,
                cfg.rope_theta,
            );

            // Write K, V into cache
            let cache_off = pos_offset * kv_dim;
            kv_cache.k[layer_idx][cache_off..cache_off + seq_q * kv_dim].copy_from_slice(&k);
            kv_cache.v[layer_idx][cache_off..cache_off + seq_q * kv_dim].copy_from_slice(&v);

            helium_kernels::causal_gqa_fwd(
                &q,
                &kv_cache.k[layer_idx][..seq_kv * kv_dim],
                &kv_cache.v[layer_idx][..seq_kv * kv_dim],
                &mut attn_out,
                None,
                1,
                seq_q,
                seq_kv,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                pos_offset,
                scale,
            );

            // Wo + residual
            helium_kernels::sgemm(false, true, seq_q, dim, q_dim, 1.0, &attn_out, &l.wo.data, 0.0, &mut proj_out);
            helium_kernels::vec_axpy(1.0, &proj_out, &mut x);

            // FFN (Dense SwiGLU or Sparse MoE)
            helium_kernels::rmsnorm_fwd(&x, &l.ffn_norm.data, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
            if let Some(moe) = &l.moe {
                let (moe_out, _) = moe.forward(&norm_buf, seq_q, dim, cfg.hidden_dim);
                helium_kernels::vec_axpy(1.0, &moe_out, &mut x);
            } else {
                helium_kernels::sgemm(false, true, seq_q, cfg.hidden_dim, dim, 1.0, &norm_buf, &l.w_gate.data, 0.0, &mut gate);
                helium_kernels::sgemm(false, true, seq_q, cfg.hidden_dim, dim, 1.0, &norm_buf, &l.w_up.data, 0.0, &mut up);
                helium_kernels::swiglu_fwd(&gate, &up, &mut swiglu);
                helium_kernels::sgemm(false, true, seq_q, dim, cfg.hidden_dim, 1.0, &swiglu, &l.w_down.data, 0.0, &mut proj_out);
                helium_kernels::vec_axpy(1.0, &proj_out, &mut x);
            }
        }

        kv_cache.len = seq_kv;

        // Final norm + logits only for the last token
        let last_x = &x[(seq_q - 1) * dim..seq_q * dim];
        let mut last_norm = vec![0.0f32; dim];
        helium_kernels::rmsnorm_fwd(last_x, &self.norm.data, &mut last_norm, None, 1, dim, cfg.rms_norm_eps);

        let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_embeddings);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        helium_kernels::sgemm(false, true, 1, cfg.vocab_size, dim, 1.0, &last_norm, &head_w.data, 0.0, &mut logits);
        Ok(logits)
    }

    /// Evaluation-only forward loss (no backward pass, low memory).
    pub fn forward_loss(
        &self,
        tokens: &[i32],
        targets: &[i32],
        batch: usize,
        seq_len: usize,
        ignore_index: i32,
    ) -> (f32, usize) {
        let cfg = &self.config;
        let rows = batch * seq_len;
        let dim = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();

        let mut x = vec![0.0f32; rows * dim];
        for (i, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(cfg.vocab_size - 1);
            x[i * dim..(i + 1) * dim]
                .copy_from_slice(&self.tok_embeddings.data[tid * dim..(tid + 1) * dim]);
        }

        let mut norm_buf = vec![0.0f32; rows * dim];
        let mut q = vec![0.0f32; rows * q_dim];
        let mut k = vec![0.0f32; rows * kv_dim];
        let mut v = vec![0.0f32; rows * kv_dim];
        let mut attn_out = vec![0.0f32; rows * q_dim];
        let mut proj_out = vec![0.0f32; rows * dim];
        let mut gate = vec![0.0f32; rows * cfg.hidden_dim];
        let mut up = vec![0.0f32; rows * cfg.hidden_dim];
        let mut swiglu = vec![0.0f32; rows * cfg.hidden_dim];

        for l in &self.layers {
            helium_kernels::rmsnorm_fwd(&x, &l.attn_norm.data, &mut norm_buf, None, rows, dim, cfg.rms_norm_eps);
            helium_kernels::sgemm(false, true, rows, q_dim, dim, 1.0, &norm_buf, &l.wq.data, 0.0, &mut q);
            helium_kernels::sgemm(false, true, rows, kv_dim, dim, 1.0, &norm_buf, &l.wk.data, 0.0, &mut k);
            helium_kernels::sgemm(false, true, rows, kv_dim, dim, 1.0, &norm_buf, &l.wv.data, 0.0, &mut v);

            if let Some(qn) = &l.q_norm {
                let mut tmp = vec![0.0f32; q.len()];
                helium_kernels::rmsnorm_fwd(&q, &qn.data, &mut tmp, None, rows * cfg.n_heads, cfg.head_dim, cfg.rms_norm_eps);
                q.copy_from_slice(&tmp);
            }
            if let Some(kn) = &l.k_norm {
                let mut tmp = vec![0.0f32; k.len()];
                helium_kernels::rmsnorm_fwd(&k, &kn.data, &mut tmp, None, rows * cfg.n_kv_heads, cfg.head_dim, cfg.rms_norm_eps);
                k.copy_from_slice(&tmp);
            }

            helium_kernels::rope_fwd(&mut q, Some(&mut k), batch, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 0, cfg.rope_theta);
            helium_kernels::causal_gqa_fwd(&q, &k, &v, &mut attn_out, None, batch, seq_len, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 0, scale);
            helium_kernels::sgemm(false, true, rows, dim, q_dim, 1.0, &attn_out, &l.wo.data, 0.0, &mut proj_out);
            helium_kernels::vec_axpy(1.0, &proj_out, &mut x);

            helium_kernels::rmsnorm_fwd(&x, &l.ffn_norm.data, &mut norm_buf, None, rows, dim, cfg.rms_norm_eps);
            if let Some(moe) = &l.moe {
                let (moe_out, _) = moe.forward(&norm_buf, rows, dim, cfg.hidden_dim);
                helium_kernels::vec_axpy(1.0, &moe_out, &mut x);
            } else {
                helium_kernels::sgemm(false, true, rows, cfg.hidden_dim, dim, 1.0, &norm_buf, &l.w_gate.data, 0.0, &mut gate);
                helium_kernels::sgemm(false, true, rows, cfg.hidden_dim, dim, 1.0, &norm_buf, &l.w_up.data, 0.0, &mut up);
                helium_kernels::swiglu_fwd(&gate, &up, &mut swiglu);
                helium_kernels::sgemm(false, true, rows, dim, cfg.hidden_dim, 1.0, &swiglu, &l.w_down.data, 0.0, &mut proj_out);
                helium_kernels::vec_axpy(1.0, &proj_out, &mut x);
            }
        }

        helium_kernels::rmsnorm_fwd(&x, &self.norm.data, &mut norm_buf, None, rows, dim, cfg.rms_norm_eps);
        let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_embeddings);
        let mut logits = vec![0.0f32; rows * cfg.vocab_size];
        helium_kernels::sgemm(false, true, rows, cfg.vocab_size, dim, 1.0, &norm_buf, &head_w.data, 0.0, &mut logits);
        helium_kernels::cross_entropy_fwd_bwd(&logits, targets, None, rows, cfg.vocab_size, ignore_index)
    }

    /// Full Forward + Analytical Backward pass, accumulating gradients into `grads`.
    /// `grads` must have the exact layout returned by `alloc_grads()`.
    pub fn forward_backward(
        &self,
        tokens: &[i32],
        targets: &[i32],
        batch: usize,
        seq_len: usize,
        ignore_index: i32,
        grads: &mut [Tensor],
    ) -> (f32, usize) {
        let cfg = &self.config;
        let rows = batch * seq_len;
        let dim = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();

        let mut x = vec![0.0f32; rows * dim];
        for (i, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(cfg.vocab_size - 1);
            x[i * dim..(i + 1) * dim]
                .copy_from_slice(&self.tok_embeddings.data[tid * dim..(tid + 1) * dim]);
        }

        let mut acts = Vec::with_capacity(cfg.n_layers);

        for l in &self.layers {
            let x_in = x.clone();
            let mut attn_norm_out = vec![0.0f32; rows * dim];
            let mut attn_inv_rms = vec![0.0f32; rows];
            helium_kernels::rmsnorm_fwd(
                &x_in,
                &l.attn_norm.data,
                &mut attn_norm_out,
                Some(&mut attn_inv_rms),
                rows,
                dim,
                cfg.rms_norm_eps,
            );

            let mut q_raw = vec![0.0f32; rows * q_dim];
            let mut k_raw = vec![0.0f32; rows * kv_dim];
            let mut v = vec![0.0f32; rows * kv_dim];
            helium_kernels::sgemm(false, true, rows, q_dim, dim, 1.0, &attn_norm_out, &l.wq.data, 0.0, &mut q_raw);
            helium_kernels::sgemm(false, true, rows, kv_dim, dim, 1.0, &attn_norm_out, &l.wk.data, 0.0, &mut k_raw);
            helium_kernels::sgemm(false, true, rows, kv_dim, dim, 1.0, &attn_norm_out, &l.wv.data, 0.0, &mut v);

            let mut q_rope = vec![0.0f32; rows * q_dim];
            let mut k_rope = vec![0.0f32; rows * kv_dim];
            let mut q_norm_inv_rms = Vec::new();
            let mut k_norm_inv_rms = Vec::new();

            if let Some(qn) = &l.q_norm {
                q_norm_inv_rms.resize(rows * cfg.n_heads, 0.0);
                helium_kernels::rmsnorm_fwd(
                    &q_raw,
                    &qn.data,
                    &mut q_rope,
                    Some(&mut q_norm_inv_rms),
                    rows * cfg.n_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                );
            } else {
                q_rope.copy_from_slice(&q_raw);
            }

            if let Some(kn) = &l.k_norm {
                k_norm_inv_rms.resize(rows * cfg.n_kv_heads, 0.0);
                helium_kernels::rmsnorm_fwd(
                    &k_raw,
                    &kn.data,
                    &mut k_rope,
                    Some(&mut k_norm_inv_rms),
                    rows * cfg.n_kv_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                );
            } else {
                k_rope.copy_from_slice(&k_raw);
            }

            helium_kernels::rope_fwd(
                &mut q_rope,
                Some(&mut k_rope),
                batch,
                seq_len,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                0,
                cfg.rope_theta,
            );

            let mut attn_out = vec![0.0f32; rows * q_dim];
            let mut lse = vec![0.0f32; batch * cfg.n_heads * seq_len];
            helium_kernels::causal_gqa_fwd(
                &q_rope,
                &k_rope,
                &v,
                &mut attn_out,
                Some(&mut lse),
                batch,
                seq_len,
                seq_len,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                0,
                scale,
            );

            let mut proj_out = vec![0.0f32; rows * dim];
            helium_kernels::sgemm(false, true, rows, dim, q_dim, 1.0, &attn_out, &l.wo.data, 0.0, &mut proj_out);
            let mut x_mid = x_in.clone();
            helium_kernels::vec_axpy(1.0, &proj_out, &mut x_mid);

            let mut ffn_norm_out = vec![0.0f32; rows * dim];
            let mut ffn_inv_rms = vec![0.0f32; rows];
            helium_kernels::rmsnorm_fwd(
                &x_mid,
                &l.ffn_norm.data,
                &mut ffn_norm_out,
                Some(&mut ffn_inv_rms),
                rows,
                dim,
                cfg.rms_norm_eps,
            );

            let mut gate = vec![0.0f32; rows * cfg.hidden_dim];
            let mut up = vec![0.0f32; rows * cfg.hidden_dim];
            helium_kernels::sgemm(false, true, rows, cfg.hidden_dim, dim, 1.0, &ffn_norm_out, &l.w_gate.data, 0.0, &mut gate);
            helium_kernels::sgemm(false, true, rows, cfg.hidden_dim, dim, 1.0, &ffn_norm_out, &l.w_up.data, 0.0, &mut up);

            let mut swiglu_out = vec![0.0f32; rows * cfg.hidden_dim];
            helium_kernels::swiglu_fwd(&gate, &up, &mut swiglu_out);

            let mut ffn_proj = vec![0.0f32; rows * dim];
            helium_kernels::sgemm(false, true, rows, dim, cfg.hidden_dim, 1.0, &swiglu_out, &l.w_down.data, 0.0, &mut ffn_proj);
            x = x_mid.clone();
            helium_kernels::vec_axpy(1.0, &ffn_proj, &mut x);

            acts.push(BlockActivations {
                x_in,
                attn_norm_out,
                attn_inv_rms,
                q_raw,
                k_raw,
                q_norm_inv_rms,
                k_norm_inv_rms,
                q_rope,
                k_rope,
                v,
                attn_out,
                lse,
                x_mid,
                ffn_norm_out,
                ffn_inv_rms,
                gate,
                up,
                swiglu_out,
            });
        }

        // Final norm + logits + cross-entropy
        let mut final_norm_out = vec![0.0f32; rows * dim];
        let mut final_inv_rms = vec![0.0f32; rows];
        helium_kernels::rmsnorm_fwd(
            &x,
            &self.norm.data,
            &mut final_norm_out,
            Some(&mut final_inv_rms),
            rows,
            dim,
            cfg.rms_norm_eps,
        );

        let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_embeddings);
        let mut logits = vec![0.0f32; rows * cfg.vocab_size];
        helium_kernels::sgemm(false, true, rows, cfg.vocab_size, dim, 1.0, &final_norm_out, &head_w.data, 0.0, &mut logits);

        let mut dlogits = vec![0.0f32; rows * cfg.vocab_size];
        let (loss, valid_count) = helium_kernels::cross_entropy_fwd_bwd(
            &logits,
            targets,
            Some(&mut dlogits),
            rows,
            cfg.vocab_size,
            ignore_index,
        );
        if valid_count == 0 {
            return (0.0, 0);
        }

        // Compute parameter index offsets
        let per_layer_params = 9 + if cfg.qk_norm { 2 } else { 0 };
        let norm_grad_idx = 1 + cfg.n_layers * per_layer_params;
        let lm_head_grad_idx = if cfg.tie_word_embeddings { 0 } else { norm_grad_idx + 1 };

        // Backward through lm_head: d_final_norm_out = dlogits @ head_w; d_head_w += dlogits^T @ final_norm_out
        let mut d_final_norm_out = vec![0.0f32; rows * dim];
        helium_kernels::sgemm(false, false, rows, dim, cfg.vocab_size, 1.0, &dlogits, &head_w.data, 0.0, &mut d_final_norm_out);
        helium_kernels::sgemm(true, false, cfg.vocab_size, dim, rows, 1.0, &dlogits, &final_norm_out, 1.0, &mut grads[lm_head_grad_idx].data);

        // Backward through final RMSNorm
        let mut dx = vec![0.0f32; rows * dim];
        helium_kernels::rmsnorm_bwd(
            &d_final_norm_out,
            &x,
            &self.norm.data,
            &final_inv_rms,
            &mut dx,
            &mut grads[norm_grad_idx].data,
            rows,
            dim,
        );

        // Reusable scratch buffers for backward
        let mut d_swiglu = vec![0.0f32; rows * cfg.hidden_dim];
        let mut d_gate = vec![0.0f32; rows * cfg.hidden_dim];
        let mut d_up = vec![0.0f32; rows * cfg.hidden_dim];
        let mut d_ffn_norm_out = vec![0.0f32; rows * dim];
        let mut d_attn_out = vec![0.0f32; rows * q_dim];
        let mut dq_rope = vec![0.0f32; rows * q_dim];
        let mut dk_rope = vec![0.0f32; rows * kv_dim];
        let mut dv = vec![0.0f32; rows * kv_dim];
        let mut dq_raw = vec![0.0f32; rows * q_dim];
        let mut dk_raw = vec![0.0f32; rows * kv_dim];
        let mut d_attn_norm_out = vec![0.0f32; rows * dim];

        for layer_idx in (0..cfg.n_layers).rev() {
            let l = &self.layers[layer_idx];
            let a = &acts[layer_idx];
            let base = 1 + layer_idx * per_layer_params;
            let idx_attn_norm = base;
            let idx_wq = base + 1;
            let idx_wk = base + 2;
            let idx_wv = base + 3;
            let idx_wo = base + 4;
            let (idx_qn, idx_kn, ffn_off) = if cfg.qk_norm {
                (Some(base + 5), Some(base + 6), base + 7)
            } else {
                (None, None, base + 5)
            };
            let idx_ffn_norm = ffn_off;
            let idx_wgate = ffn_off + 1;
            let idx_wup = ffn_off + 2;
            let idx_wdown = ffn_off + 3;

            // FFN backward: dx is gradient wrt x_out (= x_mid + ffn_proj)
            // d_swiglu = dx @ w_down; d_wdown += dx^T @ swiglu_out
            helium_kernels::sgemm(false, false, rows, cfg.hidden_dim, dim, 1.0, &dx, &l.w_down.data, 0.0, &mut d_swiglu);
            helium_kernels::sgemm(true, false, dim, cfg.hidden_dim, rows, 1.0, &dx, &a.swiglu_out, 1.0, &mut grads[idx_wdown].data);

            helium_kernels::swiglu_bwd(&d_swiglu, &a.gate, &a.up, &mut d_gate, &mut d_up);

            // d_ffn_norm_out = d_gate @ w_gate + d_up @ w_up
            helium_kernels::sgemm(false, false, rows, dim, cfg.hidden_dim, 1.0, &d_gate, &l.w_gate.data, 0.0, &mut d_ffn_norm_out);
            helium_kernels::sgemm(false, false, rows, dim, cfg.hidden_dim, 1.0, &d_up, &l.w_up.data, 1.0, &mut d_ffn_norm_out);
            helium_kernels::sgemm(true, false, cfg.hidden_dim, dim, rows, 1.0, &d_gate, &a.ffn_norm_out, 1.0, &mut grads[idx_wgate].data);
            helium_kernels::sgemm(true, false, cfg.hidden_dim, dim, rows, 1.0, &d_up, &a.ffn_norm_out, 1.0, &mut grads[idx_wup].data);

            // Residual into dx_mid (dx already holds residual from x_out -> x_mid)
            let mut dx_mid = dx.clone();
            helium_kernels::rmsnorm_bwd(
                &d_ffn_norm_out,
                &a.x_mid,
                &l.ffn_norm.data,
                &a.ffn_inv_rms,
                &mut dx_mid,
                &mut grads[idx_ffn_norm].data,
                rows,
                dim,
            );

            // Attention backward
            helium_kernels::sgemm(false, false, rows, q_dim, dim, 1.0, &dx_mid, &l.wo.data, 0.0, &mut d_attn_out);
            helium_kernels::sgemm(true, false, dim, q_dim, rows, 1.0, &dx_mid, &a.attn_out, 1.0, &mut grads[idx_wo].data);

            dq_rope.fill(0.0);
            dk_rope.fill(0.0);
            dv.fill(0.0);
            helium_kernels::causal_gqa_bwd(
                &a.q_rope,
                &a.k_rope,
                &a.v,
                &a.attn_out,
                &a.lse,
                &d_attn_out,
                &mut dq_rope,
                &mut dk_rope,
                &mut dv,
                batch,
                seq_len,
                seq_len,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                0,
                scale,
            );

            helium_kernels::rope_bwd(
                &mut dq_rope,
                Some(&mut dk_rope),
                batch,
                seq_len,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                0,
                cfg.rope_theta,
            );

            if let (Some(qn), Some(iqn)) = (&l.q_norm, idx_qn) {
                dq_raw.fill(0.0);
                helium_kernels::rmsnorm_bwd(
                    &dq_rope,
                    &a.q_raw,
                    &qn.data,
                    &a.q_norm_inv_rms,
                    &mut dq_raw,
                    &mut grads[iqn].data,
                    rows * cfg.n_heads,
                    cfg.head_dim,
                );
            } else {
                dq_raw.copy_from_slice(&dq_rope);
            }

            if let (Some(kn), Some(ikn)) = (&l.k_norm, idx_kn) {
                dk_raw.fill(0.0);
                helium_kernels::rmsnorm_bwd(
                    &dk_rope,
                    &a.k_raw,
                    &kn.data,
                    &a.k_norm_inv_rms,
                    &mut dk_raw,
                    &mut grads[ikn].data,
                    rows * cfg.n_kv_heads,
                    cfg.head_dim,
                );
            } else {
                dk_raw.copy_from_slice(&dk_rope);
            }

            // d_attn_norm_out = dq_raw @ wq + dk_raw @ wk + dv @ wv
            helium_kernels::sgemm(false, false, rows, dim, q_dim, 1.0, &dq_raw, &l.wq.data, 0.0, &mut d_attn_norm_out);
            helium_kernels::sgemm(false, false, rows, dim, kv_dim, 1.0, &dk_raw, &l.wk.data, 1.0, &mut d_attn_norm_out);
            helium_kernels::sgemm(false, false, rows, dim, kv_dim, 1.0, &dv, &l.wv.data, 1.0, &mut d_attn_norm_out);

            helium_kernels::sgemm(true, false, q_dim, dim, rows, 1.0, &dq_raw, &a.attn_norm_out, 1.0, &mut grads[idx_wq].data);
            helium_kernels::sgemm(true, false, kv_dim, dim, rows, 1.0, &dk_raw, &a.attn_norm_out, 1.0, &mut grads[idx_wk].data);
            helium_kernels::sgemm(true, false, kv_dim, dim, rows, 1.0, &dv, &a.attn_norm_out, 1.0, &mut grads[idx_wv].data);

            // Residual into dx (= dx_mid + d_attn_norm)
            dx = dx_mid;
            helium_kernels::rmsnorm_bwd(
                &d_attn_norm_out,
                &a.x_in,
                &l.attn_norm.data,
                &a.attn_inv_rms,
                &mut dx,
                &mut grads[idx_attn_norm].data,
                rows,
                dim,
            );
        }

        // Embedding backward scatter-add
        let emb_grad = &mut grads[0].data;
        for (i, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(cfg.vocab_size - 1);
            let dst = &mut emb_grad[tid * dim..(tid + 1) * dim];
            let src = &dx[i * dim..(i + 1) * dim];
            for d in 0..dim {
                dst[d] += src[d];
            }
        }

        (loss, valid_count)
    }

    fn forward_single_layer(
        &self,
        l: &BlockWeights,
        x_in: Vec<f32>,
        batch: usize,
        seq_len: usize,
    ) -> (Vec<f32>, BlockActivations) {
        let cfg = &self.config;
        let rows = batch * seq_len;
        let dim = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();

        let mut attn_norm_out = vec![0.0f32; rows * dim];
        let mut attn_inv_rms = vec![0.0f32; rows];
        helium_kernels::rmsnorm_fwd(
            &x_in,
            &l.attn_norm.data,
            &mut attn_norm_out,
            Some(&mut attn_inv_rms),
            rows,
            dim,
            cfg.rms_norm_eps,
        );

        let mut q_raw = vec![0.0f32; rows * q_dim];
        let mut k_raw = vec![0.0f32; rows * kv_dim];
        let mut v = vec![0.0f32; rows * kv_dim];
        helium_kernels::sgemm(false, true, rows, q_dim, dim, 1.0, &attn_norm_out, &l.wq.data, 0.0, &mut q_raw);
        helium_kernels::sgemm(false, true, rows, kv_dim, dim, 1.0, &attn_norm_out, &l.wk.data, 0.0, &mut k_raw);
        helium_kernels::sgemm(false, true, rows, kv_dim, dim, 1.0, &attn_norm_out, &l.wv.data, 0.0, &mut v);

        let mut q_rope = vec![0.0f32; rows * q_dim];
        let mut k_rope = vec![0.0f32; rows * kv_dim];
        let mut q_norm_inv_rms = Vec::new();
        let mut k_norm_inv_rms = Vec::new();

        if let Some(qn) = &l.q_norm {
            q_norm_inv_rms.resize(rows * cfg.n_heads, 0.0);
            helium_kernels::rmsnorm_fwd(
                &q_raw,
                &qn.data,
                &mut q_rope,
                Some(&mut q_norm_inv_rms),
                rows * cfg.n_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
            );
        } else {
            q_rope.copy_from_slice(&q_raw);
        }

        if let Some(kn) = &l.k_norm {
            k_norm_inv_rms.resize(rows * cfg.n_kv_heads, 0.0);
            helium_kernels::rmsnorm_fwd(
                &k_raw,
                &kn.data,
                &mut k_rope,
                Some(&mut k_norm_inv_rms),
                rows * cfg.n_kv_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
            );
        } else {
            k_rope.copy_from_slice(&k_raw);
        }

        helium_kernels::rope_fwd(
            &mut q_rope,
            Some(&mut k_rope),
            batch,
            seq_len,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            0,
            cfg.rope_theta,
        );

        let mut attn_out = vec![0.0f32; rows * q_dim];
        let mut lse = vec![0.0f32; batch * cfg.n_heads * seq_len];
        helium_kernels::causal_gqa_fwd(
            &q_rope,
            &k_rope,
            &v,
            &mut attn_out,
            Some(&mut lse),
            batch,
            seq_len,
            seq_len,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            0,
            scale,
        );

        let mut proj_out = vec![0.0f32; rows * dim];
        helium_kernels::sgemm(false, true, rows, dim, q_dim, 1.0, &attn_out, &l.wo.data, 0.0, &mut proj_out);
        let mut x_mid = x_in.clone();
        helium_kernels::vec_axpy(1.0, &proj_out, &mut x_mid);

        let mut ffn_norm_out = vec![0.0f32; rows * dim];
        let mut ffn_inv_rms = vec![0.0f32; rows];
        helium_kernels::rmsnorm_fwd(
            &x_mid,
            &l.ffn_norm.data,
            &mut ffn_norm_out,
            Some(&mut ffn_inv_rms),
            rows,
            dim,
            cfg.rms_norm_eps,
        );

        let mut gate = vec![0.0f32; rows * cfg.hidden_dim];
        let mut up = vec![0.0f32; rows * cfg.hidden_dim];
        helium_kernels::sgemm(false, true, rows, cfg.hidden_dim, dim, 1.0, &ffn_norm_out, &l.w_gate.data, 0.0, &mut gate);
        helium_kernels::sgemm(false, true, rows, cfg.hidden_dim, dim, 1.0, &ffn_norm_out, &l.w_up.data, 0.0, &mut up);

        let mut swiglu_out = vec![0.0f32; rows * cfg.hidden_dim];
        helium_kernels::swiglu_fwd(&gate, &up, &mut swiglu_out);

        let mut ffn_proj = vec![0.0f32; rows * dim];
        helium_kernels::sgemm(false, true, rows, dim, cfg.hidden_dim, 1.0, &swiglu_out, &l.w_down.data, 0.0, &mut ffn_proj);
        let mut x_out = x_mid.clone();
        helium_kernels::vec_axpy(1.0, &ffn_proj, &mut x_out);

        let act = BlockActivations {
            x_in,
            attn_norm_out,
            attn_inv_rms,
            q_raw,
            k_raw,
            q_norm_inv_rms,
            k_norm_inv_rms,
            q_rope,
            k_rope,
            v,
            attn_out,
            lse,
            x_mid,
            ffn_norm_out,
            ffn_inv_rms,
            gate,
            up,
            swiglu_out,
        };
        (x_out, act)
    }

    /// Activation-checkpointed forward + backward pass:
    /// Stores only each layer's input `x_in` (`[rows, dim]`) and recomputes layer activations during backward,
    /// reducing peak activation memory by ~10x for long-sequence training.
    pub fn forward_backward_checkpointed(
        &self,
        tokens: &[i32],
        targets: &[i32],
        batch: usize,
        seq_len: usize,
        ignore_index: i32,
        grads: &mut [Tensor],
    ) -> (f32, usize) {
        let cfg = &self.config;
        let rows = batch * seq_len;
        let dim = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();

        let mut x = vec![0.0f32; rows * dim];
        for (i, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(cfg.vocab_size - 1);
            x[i * dim..(i + 1) * dim]
                .copy_from_slice(&self.tok_embeddings.data[tid * dim..(tid + 1) * dim]);
        }

        let mut layer_inputs = Vec::with_capacity(cfg.n_layers);
        for l in &self.layers {
            layer_inputs.push(x.clone());
            let (next_x, _) = self.forward_single_layer(l, x, batch, seq_len);
            x = next_x;
        }

        let mut final_norm_out = vec![0.0f32; rows * dim];
        let mut final_inv_rms = vec![0.0f32; rows];
        helium_kernels::rmsnorm_fwd(
            &x,
            &self.norm.data,
            &mut final_norm_out,
            Some(&mut final_inv_rms),
            rows,
            dim,
            cfg.rms_norm_eps,
        );

        let head_w = self.lm_head.as_ref().unwrap_or(&self.tok_embeddings);
        let mut logits = vec![0.0f32; rows * cfg.vocab_size];
        helium_kernels::sgemm(false, true, rows, cfg.vocab_size, dim, 1.0, &final_norm_out, &head_w.data, 0.0, &mut logits);

        let mut dlogits = vec![0.0f32; rows * cfg.vocab_size];
        let (loss, valid_count) = helium_kernels::cross_entropy_fwd_bwd(
            &logits,
            targets,
            Some(&mut dlogits),
            rows,
            cfg.vocab_size,
            ignore_index,
        );
        if valid_count == 0 {
            return (0.0, 0);
        }

        let per_layer_params = 9 + if cfg.qk_norm { 2 } else { 0 };
        let norm_grad_idx = 1 + cfg.n_layers * per_layer_params;
        let lm_head_grad_idx = if cfg.tie_word_embeddings { 0 } else { norm_grad_idx + 1 };

        let mut d_final_norm_out = vec![0.0f32; rows * dim];
        helium_kernels::sgemm(false, false, rows, dim, cfg.vocab_size, 1.0, &dlogits, &head_w.data, 0.0, &mut d_final_norm_out);
        helium_kernels::sgemm(true, false, cfg.vocab_size, dim, rows, 1.0, &dlogits, &final_norm_out, 1.0, &mut grads[lm_head_grad_idx].data);

        let mut dx = vec![0.0f32; rows * dim];
        helium_kernels::rmsnorm_bwd(
            &d_final_norm_out,
            &x,
            &self.norm.data,
            &final_inv_rms,
            &mut dx,
            &mut grads[norm_grad_idx].data,
            rows,
            dim,
        );

        let mut d_swiglu = vec![0.0f32; rows * cfg.hidden_dim];
        let mut d_gate = vec![0.0f32; rows * cfg.hidden_dim];
        let mut d_up = vec![0.0f32; rows * cfg.hidden_dim];
        let mut d_ffn_norm_out = vec![0.0f32; rows * dim];
        let mut d_attn_out = vec![0.0f32; rows * q_dim];
        let mut dq_rope = vec![0.0f32; rows * q_dim];
        let mut dk_rope = vec![0.0f32; rows * kv_dim];
        let mut dv = vec![0.0f32; rows * kv_dim];
        let mut dq_raw = vec![0.0f32; rows * q_dim];
        let mut dk_raw = vec![0.0f32; rows * kv_dim];
        let mut d_attn_norm_out = vec![0.0f32; rows * dim];

        for layer_idx in (0..cfg.n_layers).rev() {
            let l = &self.layers[layer_idx];
            // Recompute this layer's activations from its checkpointed input
            let x_in = std::mem::take(&mut layer_inputs[layer_idx]);
            let (_, a) = self.forward_single_layer(l, x_in, batch, seq_len);

            let base = 1 + layer_idx * per_layer_params;
            let idx_attn_norm = base;
            let idx_wq = base + 1;
            let idx_wk = base + 2;
            let idx_wv = base + 3;
            let idx_wo = base + 4;
            let (idx_qn, idx_kn, ffn_off) = if cfg.qk_norm {
                (Some(base + 5), Some(base + 6), base + 7)
            } else {
                (None, None, base + 5)
            };
            let idx_ffn_norm = ffn_off;
            let idx_wgate = ffn_off + 1;
            let idx_wup = ffn_off + 2;
            let idx_wdown = ffn_off + 3;

            helium_kernels::sgemm(false, false, rows, cfg.hidden_dim, dim, 1.0, &dx, &l.w_down.data, 0.0, &mut d_swiglu);
            helium_kernels::sgemm(true, false, dim, cfg.hidden_dim, rows, 1.0, &dx, &a.swiglu_out, 1.0, &mut grads[idx_wdown].data);
            helium_kernels::swiglu_bwd(&d_swiglu, &a.gate, &a.up, &mut d_gate, &mut d_up);

            helium_kernels::sgemm(false, false, rows, dim, cfg.hidden_dim, 1.0, &d_gate, &l.w_gate.data, 0.0, &mut d_ffn_norm_out);
            helium_kernels::sgemm(false, false, rows, dim, cfg.hidden_dim, 1.0, &d_up, &l.w_up.data, 1.0, &mut d_ffn_norm_out);
            helium_kernels::sgemm(true, false, cfg.hidden_dim, dim, rows, 1.0, &d_gate, &a.ffn_norm_out, 1.0, &mut grads[idx_wgate].data);
            helium_kernels::sgemm(true, false, cfg.hidden_dim, dim, rows, 1.0, &d_up, &a.ffn_norm_out, 1.0, &mut grads[idx_wup].data);

            let mut dx_mid = dx.clone();
            helium_kernels::rmsnorm_bwd(&d_ffn_norm_out, &a.x_mid, &l.ffn_norm.data, &a.ffn_inv_rms, &mut dx_mid, &mut grads[idx_ffn_norm].data, rows, dim);

            helium_kernels::sgemm(false, false, rows, q_dim, dim, 1.0, &dx_mid, &l.wo.data, 0.0, &mut d_attn_out);
            helium_kernels::sgemm(true, false, dim, q_dim, rows, 1.0, &dx_mid, &a.attn_out, 1.0, &mut grads[idx_wo].data);

            dq_rope.fill(0.0);
            dk_rope.fill(0.0);
            dv.fill(0.0);
            helium_kernels::causal_gqa_bwd(&a.q_rope, &a.k_rope, &a.v, &a.attn_out, &a.lse, &d_attn_out, &mut dq_rope, &mut dk_rope, &mut dv, batch, seq_len, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 0, scale);
            helium_kernels::rope_bwd(&mut dq_rope, Some(&mut dk_rope), batch, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, 0, cfg.rope_theta);

            if let (Some(qn), Some(iqn)) = (&l.q_norm, idx_qn) {
                dq_raw.fill(0.0);
                helium_kernels::rmsnorm_bwd(&dq_rope, &a.q_raw, &qn.data, &a.q_norm_inv_rms, &mut dq_raw, &mut grads[iqn].data, rows * cfg.n_heads, cfg.head_dim);
            } else {
                dq_raw.copy_from_slice(&dq_rope);
            }
            if let (Some(kn), Some(ikn)) = (&l.k_norm, idx_kn) {
                dk_raw.fill(0.0);
                helium_kernels::rmsnorm_bwd(&dk_rope, &a.k_raw, &kn.data, &a.k_norm_inv_rms, &mut dk_raw, &mut grads[ikn].data, rows * cfg.n_kv_heads, cfg.head_dim);
            } else {
                dk_raw.copy_from_slice(&dk_rope);
            }

            helium_kernels::sgemm(false, false, rows, dim, q_dim, 1.0, &dq_raw, &l.wq.data, 0.0, &mut d_attn_norm_out);
            helium_kernels::sgemm(false, false, rows, dim, kv_dim, 1.0, &dk_raw, &l.wk.data, 1.0, &mut d_attn_norm_out);
            helium_kernels::sgemm(false, false, rows, dim, kv_dim, 1.0, &dv, &l.wv.data, 1.0, &mut d_attn_norm_out);
            helium_kernels::sgemm(true, false, q_dim, dim, rows, 1.0, &dq_raw, &a.attn_norm_out, 1.0, &mut grads[idx_wq].data);
            helium_kernels::sgemm(true, false, kv_dim, dim, rows, 1.0, &dk_raw, &a.attn_norm_out, 1.0, &mut grads[idx_wk].data);
            helium_kernels::sgemm(true, false, kv_dim, dim, rows, 1.0, &dv, &a.attn_norm_out, 1.0, &mut grads[idx_wv].data);

            dx = dx_mid;
            helium_kernels::rmsnorm_bwd(&d_attn_norm_out, &a.x_in, &l.attn_norm.data, &a.attn_inv_rms, &mut dx, &mut grads[idx_attn_norm].data, rows, dim);
        }

        let emb_grad = &mut grads[0].data;
        for (i, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(cfg.vocab_size - 1);
            let dst = &mut emb_grad[tid * dim..(tid + 1) * dim];
            let src = &dx[i * dim..(i + 1) * dim];
            for d in 0..dim {
                dst[d] += src[d];
            }
        }

        (loss, valid_count)
    }
}
