//! Q8_0 Quantized Transformer for ~4x smaller memory footprint and fast local inference.

use crate::config::ModelConfig;
use crate::model::{gated_act_fwd, KvCache, Transformer};
use crate::tensor::Tensor;

/// Number of weights per symmetric `Q8_0` quantization block.
pub const Q8_BLOCK_SIZE: usize = 32;

/// Row-wise `Q8_0` quantized linear weight matrix (`q_i8 * scale_f32`).
#[derive(Clone, Debug)]
pub struct Q8Linear {
    /// Signed 8-bit quantized weights `[out_dim, in_dim]`.
    pub q: Vec<i8>,
    /// Per-block FP32 scale factors `[out_dim, ceil(in_dim / Q8_BLOCK_SIZE)]`.
    pub scales: Vec<f32>,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Input feature dimension.
    pub in_dim: usize,
}

impl Q8Linear {
    /// Quantize a 2D FP32 `Tensor` row-by-row into `Q8_0` format.
    pub fn from_tensor(t: &Tensor) -> Self {
        assert_eq!(t.shape.len(), 2);
        let out_dim = t.shape[0];
        let in_dim = t.shape[1];
        let blocks_per_row = (in_dim + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
        let mut q = Vec::with_capacity(out_dim * in_dim);
        let mut scales = Vec::with_capacity(out_dim * blocks_per_row);
        for r in 0..out_dim {
            let row = &t.data[r * in_dim..(r + 1) * in_dim];
            let (rq, rsc) = helium_kernels::quantize_q8_0(row, Q8_BLOCK_SIZE);
            q.extend_from_slice(&rq);
            scales.extend_from_slice(&rsc);
        }
        Self {
            q,
            scales,
            out_dim,
            in_dim,
        }
    }

    /// Compute `out = x @ W^T` using quantized `Q8_0` matrix multiplication.
    pub fn matmul(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        helium_kernels::sgemm_q8_0(
            rows,
            self.out_dim,
            self.in_dim,
            x,
            &self.q,
            &self.scales,
            Q8_BLOCK_SIZE,
            out,
        );
    }

    /// Total memory footprint in bytes of quantized weights and scales.
    pub fn byte_size(&self) -> usize {
        self.q.len() + self.scales.len() * 4
    }
}

/// Quantized Transformer decoder layer (`Q8_0` projections + FP32 norms and biases).
pub struct Q8Block {
    /// Attention pre-RMSNorm weights.
    pub attn_norm: Vec<f32>,
    /// Quantized query projection.
    pub wq: Q8Linear,
    /// Quantized key projection.
    pub wk: Q8Linear,
    /// Quantized value projection.
    pub wv: Q8Linear,
    /// Quantized attention output projection.
    pub wo: Q8Linear,
    /// Optional query bias (Qwen2/2.5/3).
    pub bq: Option<Vec<f32>>,
    /// Optional key bias (Qwen2/2.5/3).
    pub bk: Option<Vec<f32>>,
    /// Optional value bias (Qwen2/2.5/3).
    pub bv: Option<Vec<f32>>,
    /// Optional per-head query RMSNorm.
    pub q_norm: Option<Vec<f32>>,
    /// Optional per-head key RMSNorm.
    pub k_norm: Option<Vec<f32>>,
    /// FFN pre-RMSNorm weights.
    pub ffn_norm: Vec<f32>,
    /// Quantized gated MLP gate projection.
    pub w_gate: Q8Linear,
    /// Quantized gated MLP up projection.
    pub w_up: Q8Linear,
    /// Quantized gated MLP down projection.
    pub w_down: Q8Linear,
}

/// `Q8_0` block-quantized Transformer for fast, low-RAM local inference.
pub struct QuantizedTransformer {
    /// Model architecture configuration.
    pub config: ModelConfig,
    /// FP32 token embedding table `[vocab_size, dim]`.
    pub tok_embeddings: Vec<f32>,
    /// Quantized decoder layers.
    pub layers: Vec<Q8Block>,
    /// Final RMSNorm weights.
    pub norm: Vec<f32>,
    /// Quantized LM head projection `[vocab_size, dim]`.
    pub lm_head: Q8Linear,
}

impl QuantizedTransformer {
    /// Quantize an FP32 `Transformer` into `QuantizedTransformer` (`Q8_0`).
    pub fn from_transformer(m: &Transformer) -> Self {
        let layers = m
            .layers
            .iter()
            .map(|l| Q8Block {
                attn_norm: l.attn_norm.data.clone(),
                wq: Q8Linear::from_tensor(&l.wq),
                wk: Q8Linear::from_tensor(&l.wk),
                wv: Q8Linear::from_tensor(&l.wv),
                wo: Q8Linear::from_tensor(&l.wo),
                bq: l.bq.as_ref().map(|b| b.data.clone()),
                bk: l.bk.as_ref().map(|b| b.data.clone()),
                bv: l.bv.as_ref().map(|b| b.data.clone()),
                q_norm: l.q_norm.as_ref().map(|n| n.data.clone()),
                k_norm: l.k_norm.as_ref().map(|n| n.data.clone()),
                ffn_norm: l.ffn_norm.data.clone(),
                w_gate: Q8Linear::from_tensor(&l.w_gate),
                w_up: Q8Linear::from_tensor(&l.w_up),
                w_down: Q8Linear::from_tensor(&l.w_down),
            })
            .collect();

        let head_t = m.lm_head.as_ref().unwrap_or(&m.tok_embeddings);
        Self {
            config: m.config.clone(),
            tok_embeddings: m.tok_embeddings.data.clone(),
            layers,
            norm: m.norm.data.clone(),
            lm_head: Q8Linear::from_tensor(head_t),
        }
    }

    /// Return total memory footprint in bytes across embeddings, quantized layers, and LM head.
    pub fn memory_bytes(&self) -> usize {
        let mut total = self.tok_embeddings.len() * 4 + self.norm.len() * 4 + self.lm_head.byte_size();
        for l in &self.layers {
            total += l.wq.byte_size()
                + l.wk.byte_size()
                + l.wv.byte_size()
                + l.wo.byte_size()
                + l.w_gate.byte_size()
                + l.w_up.byte_size()
                + l.w_down.byte_size();
        }
        total
    }

    /// Run incremental KV-cached inference on `tokens` and return next-token logits.
    pub fn forward_infer(&self, tokens: &[i32], kv_cache: &mut KvCache) -> Result<Vec<f32>, String> {
        let seq_q = tokens.len();
        if seq_q == 0 {
            return Err("Empty token slice".into());
        }
        let pos_offset = kv_cache.len;
        let seq_kv = pos_offset + seq_q;
        if seq_kv > kv_cache.max_seq_len {
            return Err(format!("Sequence length {seq_kv} exceeds max_seq_len {}", kv_cache.max_seq_len));
        }

        let cfg = &self.config;
        let dim = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();

        let mut x = vec![0.0f32; seq_q * dim];
        let emb_s = if cfg.embed_scale { (dim as f32).sqrt() } else { 1.0 };
        for (t, &tok) in tokens.iter().enumerate() {
            let tid = (tok.max(0) as usize).min(cfg.vocab_size - 1);
            let src = &self.tok_embeddings[tid * dim..(tid + 1) * dim];
            let dst = &mut x[t * dim..(t + 1) * dim];
            if cfg.embed_scale {
                for d in 0..dim {
                    dst[d] = src[d] * emb_s;
                }
            } else {
                dst.copy_from_slice(src);
            }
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
            helium_kernels::rmsnorm_fwd(&x, &l.attn_norm, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
            l.wq.matmul(&norm_buf, seq_q, &mut q);
            l.wk.matmul(&norm_buf, seq_q, &mut k);
            l.wv.matmul(&norm_buf, seq_q, &mut v);

            if let Some(bq) = &l.bq {
                for s in 0..seq_q {
                    for d in 0..q_dim { q[s * q_dim + d] += bq[d]; }
                }
            }
            if let Some(bk) = &l.bk {
                for s in 0..seq_q {
                    for d in 0..kv_dim { k[s * kv_dim + d] += bk[d]; }
                }
            }
            if let Some(bv) = &l.bv {
                for s in 0..seq_q {
                    for d in 0..kv_dim { v[s * kv_dim + d] += bv[d]; }
                }
            }

            if let Some(qn) = &l.q_norm {
                let mut tmp = vec![0.0f32; q.len()];
                helium_kernels::rmsnorm_fwd(&q, qn, &mut tmp, None, seq_q * cfg.n_heads, cfg.head_dim, cfg.rms_norm_eps);
                q.copy_from_slice(&tmp);
            }
            if let Some(kn) = &l.k_norm {
                let mut tmp = vec![0.0f32; k.len()];
                helium_kernels::rmsnorm_fwd(&k, kn, &mut tmp, None, seq_q * cfg.n_kv_heads, cfg.head_dim, cfg.rms_norm_eps);
                k.copy_from_slice(&tmp);
            }

            helium_kernels::rope_fwd(&mut q, Some(&mut k), 1, seq_q, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta);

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

            l.wo.matmul(&attn_out, seq_q, &mut proj_out);
            helium_kernels::vec_axpy(1.0, &proj_out, &mut x);

            helium_kernels::rmsnorm_fwd(&x, &l.ffn_norm, &mut norm_buf, None, seq_q, dim, cfg.rms_norm_eps);
            l.w_gate.matmul(&norm_buf, seq_q, &mut gate);
            l.w_up.matmul(&norm_buf, seq_q, &mut up);
            gated_act_fwd(cfg.act_fn, &gate, &up, &mut swiglu);
            l.w_down.matmul(&swiglu, seq_q, &mut proj_out);
            helium_kernels::vec_axpy(1.0, &proj_out, &mut x);
        }

        kv_cache.len = seq_kv;
        let last_x = &x[(seq_q - 1) * dim..seq_q * dim];
        let mut last_norm = vec![0.0f32; dim];
        helium_kernels::rmsnorm_fwd(last_x, &self.norm, &mut last_norm, None, 1, dim, cfg.rms_norm_eps);

        let mut logits = vec![0.0f32; cfg.vocab_size];
        self.lm_head.matmul(&last_norm, 1, &mut logits);
        Ok(logits)
    }
}
