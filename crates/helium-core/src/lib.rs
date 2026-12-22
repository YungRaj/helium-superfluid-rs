//! Core neural network building blocks for Helium Superfluid:
//! Transformer model, MoE, LoRA, Q8_0 quantization, AdamW/WSD optimizers,
//! SafeTensors & `.hsf` checkpointing, hybrid BM25+dense RAG, and sampling.

/// Binary `.hsf` checkpoint serialization and optimizer-state resume.
pub mod checkpoint;
/// Model architecture presets and HuggingFace family configurations.
pub mod config;
/// Pure-Rust GGUF v2/v3 binary reader and exporter (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`).
pub mod gguf;
/// Minimal zero-dependency JSON parser for Safetensors headers and HF configs.
pub mod json;
/// Low-Rank Adaptation (`HSFLORA1`) save/load/merge primitives.
pub mod lora;
/// Decoder-only Transformer forward, backward, checkpointed, and KV-cache inference.
pub mod model;
/// Sparse Mixture-of-Experts (`MoeLayer`) routing and expert SwiGLU layers.
pub mod moe;
/// AdamW optimizer with cosine and Warmup-Stable-Decay (WSD) schedules.
pub mod optim;
/// Symmetric `Q8_0` and `Q4_0` block quantization for low-memory inference.
pub mod quantized;
/// Hybrid BM25 + signed feature-hashed dense RAG index (`.hsfrag`).
pub mod rag;
/// HuggingFace `config.json` and `model.safetensors` shard loader/exporter.
pub mod safetensors;
/// Token sampling (temperature, top-k, top-p, min-p, repetition penalty).
pub mod sampler;
/// Contiguous FP32 tensor and deterministic xorshift64* PRNG primitives.
pub mod tensor;
/// Pure-Rust Vision / Multimodal (VLM) image decoder, ViT/SigLIP patch encoder, and projector.
pub mod vision;

pub use config::{ActFn, ModelConfig, RopeScaling};
pub use gguf::{export_gguf, load_gguf, load_gguf_tokenizer, GgufQuant, GgufTokenizer};
pub use model::{
    compute_doc_ids, compute_doc_ids_batch, layer_param_indices, splice_visual_embeddings,
    KvCache, LayerParamIndices, Transformer,
};
pub use optim::{newton_schulz_5, AdamW, AdamWConfig, LrSchedule, MuonAdamW, OptimizerKind};
pub use quantized::{Q4Linear, QuantLinear, QuantScheme, QuantizedTransformer};
pub use rag::{RagChunk, RagHit, RagIndex};
pub use sampler::{apply_generation_penalty, sample_token, SamplerConfig};
pub use tensor::{Rng, Tensor};
pub use vision::{
    decode_base64, decode_jpeg, encode_base64, encode_jpeg_minimal, parse_data_uri, DataUri,
    RgbImage, VisionBlock, VisionConfig, VisionEncoder, VisionProjector,
};

/// Common inference interface for FP32 `Transformer` and `Q8_0` `QuantizedTransformer`.
pub trait InferModel {
    /// Return the model's architecture configuration.
    fn config(&self) -> &ModelConfig;
    /// Run an incremental KV-cached forward pass and return next-token logits.
    fn forward_infer(&self, tokens: &[i32], kv_cache: &mut KvCache) -> Result<Vec<f32>, String>;
    /// Run an incremental KV-cached forward pass starting from pre-assembled `[seq_len, dim]` embeddings.
    fn forward_infer_embeddings(
        &self,
        hidden_embeds: &[f32],
        seq_len: usize,
        kv_cache: &mut KvCache,
    ) -> Result<Vec<f32>, String>;
    /// Run Transformer layers + final RMSNorm (skipping `lm_head`), mean-pool across all sequence
    /// positions, and L2-normalize to a unit-norm `[dim]` embedding vector.
    fn forward_hidden_pooled(&self, tokens: &[usize]) -> Result<Vec<f32>, String>;
}

impl InferModel for Transformer {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn forward_infer(&self, tokens: &[i32], kv_cache: &mut KvCache) -> Result<Vec<f32>, String> {
        Transformer::forward_infer(self, tokens, kv_cache)
    }

    fn forward_infer_embeddings(
        &self,
        hidden_embeds: &[f32],
        seq_len: usize,
        kv_cache: &mut KvCache,
    ) -> Result<Vec<f32>, String> {
        Transformer::forward_infer_embeddings(self, hidden_embeds, seq_len, kv_cache)
    }

    fn forward_hidden_pooled(&self, tokens: &[usize]) -> Result<Vec<f32>, String> {
        Transformer::forward_hidden_pooled(self, tokens)
    }
}

impl InferModel for QuantizedTransformer {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn forward_infer(&self, tokens: &[i32], kv_cache: &mut KvCache) -> Result<Vec<f32>, String> {
        QuantizedTransformer::forward_infer(self, tokens, kv_cache)
    }

    fn forward_infer_embeddings(
        &self,
        hidden_embeds: &[f32],
        seq_len: usize,
        kv_cache: &mut KvCache,
    ) -> Result<Vec<f32>, String> {
        QuantizedTransformer::forward_infer_embeddings(self, hidden_embeds, seq_len, kv_cache)
    }

    fn forward_hidden_pooled(&self, tokens: &[usize]) -> Result<Vec<f32>, String> {
        QuantizedTransformer::forward_hidden_pooled(self, tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transformer_grad_and_overfit() {
        let cfg = ModelConfig {
            vocab_size: 32,
            dim: 16,
            hidden_dim: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let mut model = Transformer::new(cfg.clone(), 123).unwrap();
        let tokens = [1, 5, 12, 7, 3, 9];
        let targets = [5, 12, 7, 3, 9, 2];

        let mut grads = model.alloc_grads();
        let (loss0, valid) = model.forward_backward(&tokens, &targets, 1, 6, -100, &mut grads);
        assert_eq!(valid, 6);
        assert!(loss0 > 1.0);

        // Numerical gradient check on a few weights in layer 0 wq
        let eps = 1e-3f32;
        for idx in 0..4 {
            let orig = model.layers[0].wq.data[idx];
            model.layers[0].wq.data[idx] = orig + eps;
            let (lp, _) = model.forward_loss(&tokens, &targets, 1, 6, -100);
            model.layers[0].wq.data[idx] = orig - eps;
            let (lm, _) = model.forward_loss(&tokens, &targets, 1, 6, -100);
            model.layers[0].wq.data[idx] = orig;

            let num_g = (lp - lm) / (2.0 * eps);
            let ana_g = grads[2].data[idx]; // 0=emb, 1=attn_norm, 2=wq
            assert!(
                (num_g - ana_g).abs() < 5e-2,
                "wq[{idx}] num={num_g} vs ana={ana_g}"
            );
        }

        // Verify AdamW can overfit this tiny sequence
        let mut opt = AdamW::new(
            &model,
            AdamWConfig {
                lr: 1e-2,
                warmup_steps: 5,
                total_steps: 40,
                ..Default::default()
            },
        );
        let mut last_loss = loss0;
        for _ in 0..35 {
            for g in &mut grads {
                g.zero_grad();
            }
            let (l, _) = model.forward_backward(&tokens, &targets, 1, 6, -100, &mut grads);
            opt.step(&mut model, &grads);
            last_loss = l;
        }
        assert!(last_loss < loss0 * 0.2, "Expected loss to drop: {loss0} -> {last_loss}");
    }

    #[test]
    fn test_kv_cache_matches_full_forward() {
        let cfg = ModelConfig {
            vocab_size: 32,
            dim: 16,
            hidden_dim: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let model = Transformer::new(cfg.clone(), 99).unwrap();
        let prompt = [2, 8, 15, 4];

        let mut kv1 = KvCache::new(&cfg);
        let logits_full = model.forward_infer(&prompt, &mut kv1).unwrap();

        let mut kv2 = KvCache::new(&cfg);
        let _ = model.forward_infer(&prompt[..3], &mut kv2).unwrap();
        let logits_step = model.forward_infer(&prompt[3..], &mut kv2).unwrap();

        for (a, b) in logits_full.iter().zip(logits_step.iter()) {
            assert!((a - b).abs() < 1e-4, "Mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn test_moe_and_q8_quantized_infer() {
        // Check moe_small preset & NTK-aware RoPE scaling
        let moe_preset = ModelConfig::moe_small(32_000);
        assert_eq!(moe_preset.n_experts, 8);
        assert_eq!(moe_preset.n_experts_per_tok, 2);
        assert!(moe_preset.effective_rope_theta(4.0) > moe_preset.rope_theta);

        // Tiny MoE transformer forward + Q8_0 quantized equivalence
        let cfg = ModelConfig {
            vocab_size: 32,
            dim: 64,
            hidden_dim: 128,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 4,
            n_experts_per_tok: 2,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let model = Transformer::new(cfg.clone(), 77).unwrap();
        assert!(model.layers[0].moe.is_some());

        let mut kv_fp = KvCache::new(&cfg);
        let logits_fp = model.forward_infer(&[1, 5, 9], &mut kv_fp).unwrap();
        assert_eq!(logits_fp.len(), cfg.vocab_size);
        assert!(logits_fp.iter().all(|x| x.is_finite()));

        // Q8_0 quantization check on dense model
        let mut dense_cfg = cfg.clone();
        dense_cfg.n_experts = 1;
        dense_cfg.n_experts_per_tok = 1;
        let dense = Transformer::new(dense_cfg.clone(), 55).unwrap();
        let q_model = quantized::QuantizedTransformer::from_transformer(&dense);
        assert!(q_model.memory_bytes() < dense.config.param_count() * 4);

        let mut kv_d = KvCache::new(&dense_cfg);
        let mut kv_q = KvCache::new(&dense_cfg);
        let l_d = dense.forward_infer(&[2, 7, 11], &mut kv_d).unwrap();
        let l_q = q_model.forward_infer(&[2, 7, 11], &mut kv_q).unwrap();
        let max_diff = l_d
            .iter()
            .zip(l_q.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 0.25, "Q8 logits diverged: max_diff={max_diff}");

        // Standalone LoRA save + load roundtrip check
        let adapter = lora::LoraAdapter::new(&dense, lora::LoraConfig::default(), 42);
        let tmp = std::env::temp_dir().join("helium_test_lora.hsflora");
        adapter.save(&tmp).unwrap();
        let bytes = std::fs::read(&tmp).unwrap();
        assert_eq!(&bytes[..8], b"HSFLORA1");
        let loaded = lora::LoraAdapter::load(&tmp).unwrap();
        assert_eq!(loaded.config.rank, adapter.config.rank);
        assert!((loaded.config.alpha - adapter.config.alpha).abs() < 1e-6);
        assert_eq!(loaded.layers.len(), adapter.layers.len());
        assert_eq!(loaded.layers[0].wq.a.shape, adapter.layers[0].wq.a.shape);
        assert_eq!(loaded.layers[0].wq.a.data, adapter.layers[0].wq.a.data);
        assert_eq!(loaded.layers[0].wo.b.data, adapter.layers[0].wo.b.data);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_qwen_bias_and_gemma_geglu_grads_and_hf_roundtrip() {
        let tokens = [1, 4, 9, 3, 7];
        let targets = [4, 9, 3, 7, 2];
        let eps = 1e-3f32;

        // 1. Qwen2.5-style: QKV biases enabled
        let qwen_cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            hidden_dim: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            max_seq_len: 16,
            rope_theta: 1_000_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-6,
            qk_norm: false,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: true,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let mut qwen = Transformer::new(qwen_cfg.clone(), 314).unwrap();
        qwen.layers[0].bq.as_mut().unwrap().data[0] = 0.15;
        qwen.layers[0].bk.as_mut().unwrap().data[1] = -0.10;
        let mut grads = qwen.alloc_grads();
        let _ = qwen.forward_backward_checkpointed(&tokens, &targets, 1, 5, -100, &mut grads);

        let p0 = layer_param_indices(&qwen_cfg, 0);
        let bq_idx = p0.bq.unwrap();
        for d in 0..3 {
            let orig = qwen.layers[0].bq.as_ref().unwrap().data[d];
            qwen.layers[0].bq.as_mut().unwrap().data[d] = orig + eps;
            let (lp, _) = qwen.forward_loss(&tokens, &targets, 1, 5, -100);
            qwen.layers[0].bq.as_mut().unwrap().data[d] = orig - eps;
            let (lm, _) = qwen.forward_loss(&tokens, &targets, 1, 5, -100);
            qwen.layers[0].bq.as_mut().unwrap().data[d] = orig;
            let num = (lp - lm) / (2.0 * eps);
            let ana = grads[bq_idx].data[d];
            assert!((num - ana).abs() < 5e-2, "bq[{d}] num={num} vs ana={ana}");
        }

        // 2. Gemma-style: GeGLU + sqrt(dim) embed_scale + tied embeddings + HF safetensors roundtrip
        let gemma_cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            hidden_dim: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-6,
            qk_norm: false,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::GeluTanh,
            embed_scale: true,
            gemma: None,
        };
        let mut gemma = Transformer::new(gemma_cfg.clone(), 271).unwrap();
        let mut g_grads = gemma.alloc_grads();
        let _ = gemma.forward_backward(&tokens, &targets, 1, 5, -100, &mut g_grads);
        let gp0 = layer_param_indices(&gemma_cfg, 0);

        // Verify w_gate GeGLU gradient and tied scaled embedding gradient
        for d in 0..3 {
            let orig = gemma.layers[0].w_gate.data[d];
            gemma.layers[0].w_gate.data[d] = orig + eps;
            let (lp, _) = gemma.forward_loss(&tokens, &targets, 1, 5, -100);
            gemma.layers[0].w_gate.data[d] = orig - eps;
            let (lm, _) = gemma.forward_loss(&tokens, &targets, 1, 5, -100);
            gemma.layers[0].w_gate.data[d] = orig;
            let num = (lp - lm) / (2.0 * eps);
            let ana = g_grads[gp0.w_gate].data[d];
            assert!((num - ana).abs() < 5e-2, "gemma w_gate[{d}] num={num} vs ana={ana}");
        }
        let emb_off = 4 * gemma_cfg.dim + 1;
        let orig_e = gemma.tok_embeddings.data[emb_off];
        gemma.tok_embeddings.data[emb_off] = orig_e + eps;
        let (lp, _) = gemma.forward_loss(&tokens, &targets, 1, 5, -100);
        gemma.tok_embeddings.data[emb_off] = orig_e - eps;
        let (lm, _) = gemma.forward_loss(&tokens, &targets, 1, 5, -100);
        gemma.tok_embeddings.data[emb_off] = orig_e;
        let num_e = (lp - lm) / (2.0 * eps);
        let ana_e = g_grads[0].data[emb_off];
        assert!((num_e - ana_e).abs() < 6e-2, "gemma tied emb num={num_e} vs ana={ana_e}");

        // Verify HuggingFace directory save/load roundtrip (including Gemma +1/-1 RMSNorm adjustment)
        let hf_dir = std::env::temp_dir().join("helium_test_gemma_hf_dir");
        let _ = std::fs::remove_dir_all(&hf_dir);
        safetensors::save_hf_dir(&hf_dir, &gemma, false).unwrap();
        let reloaded = safetensors::load_hf_dir(&hf_dir).unwrap();
        let _ = std::fs::remove_dir_all(&hf_dir);
        assert!(reloaded.config.embed_scale);
        assert_eq!(reloaded.config.act_fn, ActFn::GeluTanh);
        let mut kv_a = KvCache::new(&gemma.config);
        let mut kv_b = KvCache::new(&reloaded.config);
        let la = gemma.forward_infer(&[1, 4, 9], &mut kv_a).unwrap();
        let lb = reloaded.forward_infer(&[1, 4, 9], &mut kv_b).unwrap();
        for (a, b) in la.iter().zip(lb.iter()) {
            assert!((a - b).abs() < 1e-4, "HF roundtrip mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn test_gemma2_and_gemma3_dense_grads_hf_and_gguf_roundtrip() {
        use config::GemmaExtraConfig;
        let g2_cfg = ModelConfig {
            vocab_size: 48,
            dim: 32,
            hidden_dim: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            rope_scaling: RopeScaling::Default,
            rms_norm_eps: 1e-6,
            qk_norm: false,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::GeluTanh,
            embed_scale: true,
            gemma: Some(GemmaExtraConfig {
                post_norms: true,
                attn_scale: Some(1.0 / (16.0f32).sqrt()),
                attn_logit_softcapping: Some(50.0),
                final_logit_softcapping: Some(30.0),
                sliding_window: Some(3),
                sliding_window_pattern: 2,
                rope_local_theta: None,
                norm_add_one: true,
            }),
        };
        let mut g2 = Transformer::new(g2_cfg.clone(), 91).unwrap();
        // Perturb post-norms slightly so grads are nontrivial
        for l in &mut g2.layers {
            for (i, w) in l.post_attn_norm.as_mut().unwrap().data.iter_mut().enumerate() {
                *w = 1.0 + 0.05 * ((i % 5) as f32 - 2.0);
            }
            for (i, w) in l.post_ffn_norm.as_mut().unwrap().data.iter_mut().enumerate() {
                *w = 1.0 - 0.04 * ((i % 7) as f32 - 3.0);
            }
        }
        let tokens = vec![1i32, 5, 9, 13, 21];
        let targets = vec![5i32, 9, 13, 21, 3];
        let mut grads = g2.alloc_grads();
        let (loss_a, _) = g2.forward_backward(&tokens, &targets, 1, 5, -100, &mut grads);
        let mut grads_ckpt = g2.alloc_grads();
        let (loss_b, _) = g2.forward_backward_checkpointed(&tokens, &targets, 1, 5, -100, &mut grads_ckpt);
        assert!((loss_a - loss_b).abs() < 1e-5);
        for (ga, gb) in grads.iter().zip(grads_ckpt.iter()) {
            for (&a, &b) in ga.data.iter().zip(gb.data.iter()) {
                assert!((a - b).abs() < 1e-4, "checkpointed grad mismatch: {a} vs {b}");
            }
        }
        // Finite-diff check on post_attn_norm, post_ffn_norm, and wq
        let p0 = layer_param_indices(&g2_cfg, 0);
        let eps = 1e-3f32;
        for &(pidx, label) in &[
            (p0.post_attn_norm.unwrap(), "post_attn_norm"),
            (p0.post_ffn_norm.unwrap(), "post_ffn_norm"),
            (p0.wq, "wq"),
        ] {
            let orig = g2.params()[pidx].data[0];
            g2.params_mut()[pidx].data[0] = orig + eps;
            let (lp, _) = g2.forward_loss(&tokens, &targets, 1, 5, -100);
            g2.params_mut()[pidx].data[0] = orig - eps;
            let (lm, _) = g2.forward_loss(&tokens, &targets, 1, 5, -100);
            g2.params_mut()[pidx].data[0] = orig;
            let num = (lp - lm) / (2.0 * eps);
            let ana = grads[pidx].data[0];
            assert!((num - ana).abs() < 5e-2, "gemma2 {label} num={num} vs ana={ana}");
        }

        // HF safetensors + GGUF (F32 & Q8_0 quantized) roundtrip parity for Gemma 2
        let hf_dir = std::env::temp_dir().join("helium_test_gemma2_hf");
        let gguf_path = std::env::temp_dir().join("helium_test_gemma2.gguf");
        let _ = std::fs::remove_dir_all(&hf_dir);
        let _ = std::fs::remove_file(&gguf_path);
        safetensors::save_hf_dir(&hf_dir, &g2, false).unwrap();
        let g2_hf = safetensors::load_hf_dir(&hf_dir).unwrap();
        gguf::export_gguf(&gguf_path, &g2, None, gguf::GgufQuant::F32, Some("gemma2-test")).unwrap();
        let (g2_gguf, _) = gguf::load_gguf(&gguf_path).unwrap();
        let (g2_qgguf, _) = gguf::load_gguf_quantized(&gguf_path).unwrap();
        let _ = std::fs::remove_dir_all(&hf_dir);
        let _ = std::fs::remove_file(&gguf_path);

        let mut kv_ref = KvCache::new(&g2.config);
        let mut kv_hf = KvCache::new(&g2_hf.config);
        let mut kv_gg = KvCache::new(&g2_gguf.config);
        let mut kv_qg = KvCache::new(&g2_qgguf.config);
        let l_ref = g2.forward_infer(&tokens, &mut kv_ref).unwrap();
        let l_hf = g2_hf.forward_infer(&tokens, &mut kv_hf).unwrap();
        let l_gg = g2_gguf.forward_infer(&tokens, &mut kv_gg).unwrap();
        let l_qg = g2_qgguf.forward_infer(&tokens, &mut kv_qg).unwrap();
        for i in 0..l_ref.len() {
            assert!((l_ref[i] - l_hf[i]).abs() < 1e-4, "gemma2 HF mismatch at {i}");
            assert!((l_ref[i] - l_gg[i]).abs() < 1e-4, "gemma2 GGUF mismatch at {i}");
            assert!((l_ref[i] - l_qg[i]).abs() < 1e-4, "gemma2 QGGUF mismatch at {i}");
        }

        // Gemma 3 (QK-norm + dual local/global RoPE + 4 norms/layer) GGUF & HF roundtrip
        let mut g3_cfg = ModelConfig::gemma3_small(48);
        g3_cfg.dim = 32;
        g3_cfg.hidden_dim = 64;
        g3_cfg.n_layers = 2;
        g3_cfg.n_heads = 4;
        g3_cfg.n_kv_heads = 2;
        g3_cfg.head_dim = 8;
        g3_cfg.max_seq_len = 64;
        if let Some(ref mut g) = g3_cfg.gemma {
            g.sliding_window = Some(3);
            g.sliding_window_pattern = 2;
        }
        let g3 = Transformer::new(g3_cfg, 103).unwrap();
        let hf3 = std::env::temp_dir().join("helium_test_gemma3_hf");
        let gg3 = std::env::temp_dir().join("helium_test_gemma3.gguf");
        let _ = std::fs::remove_dir_all(&hf3);
        let _ = std::fs::remove_file(&gg3);
        safetensors::save_hf_dir(&hf3, &g3, false).unwrap();
        let g3_hf = safetensors::load_hf_dir(&hf3).unwrap();
        gguf::export_gguf(&gg3, &g3, None, gguf::GgufQuant::F32, Some("gemma3-test")).unwrap();
        let (g3_qg, _) = gguf::load_gguf_quantized(&gg3).unwrap();
        let _ = std::fs::remove_dir_all(&hf3);
        let _ = std::fs::remove_file(&gg3);

        let mut kv3a = KvCache::new(&g3.config);
        let mut kv3b = KvCache::new(&g3_hf.config);
        let mut kv3c = KvCache::new(&g3_qg.config);
        let l3a = g3.forward_infer(&tokens, &mut kv3a).unwrap();
        let l3b = g3_hf.forward_infer(&tokens, &mut kv3b).unwrap();
        let l3c = g3_qg.forward_infer(&tokens, &mut kv3c).unwrap();
        for i in 0..l3a.len() {
            assert!((l3a[i] - l3b[i]).abs() < 1e-4, "gemma3 HF mismatch at {i}");
            assert!((l3a[i] - l3c[i]).abs() < 1e-4, "gemma3 QGGUF mismatch at {i}");
        }
    }

    #[test]
    fn test_rag_hybrid_search_and_ic_cpt_ordering() {
        let chunks = vec![
            RagChunk {
                id: 0,
                source: "parser/frame.c".into(),
                kind: "code".into(),
                symbol: "int parse_chunk_header(const uint8_t *buf, size_t len)".into(),
                start_line: 10,
                end_line: 35,
                text: "uint32_t chunk_len = read_u32_le(buf);\nif (chunk_len + 8 < chunk_len) return -EINVAL;".into(),
            },
            RagChunk {
                id: 1,
                source: "ui/theme.ts".into(),
                kind: "code".into(),
                symbol: "function setButtonColor()".into(),
                start_line: 1,
                end_line: 12,
                text: "export function setButtonColor(hex: string) { return hex; }".into(),
            },
            RagChunk {
                id: 2,
                source: "cards/int_wrap.jsonl".into(),
                kind: "card".into(),
                symbol: "u32 length addition wraparound".into(),
                start_line: 1,
                end_line: 1,
                text: "invariant: 32-bit unsigned chunk_len + header_size wraps around before allocation".into(),
            },
        ];
        let idx = RagIndex::from_chunks(chunks);
        let hits = idx.search("chunk_len unsigned wraparound parse_chunk_header", 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].chunk.source, "parser/frame.c");
        assert_eq!(hits[1].chunk.source, "cards/int_wrap.jsonl");

        let rag_path = std::env::temp_dir().join("helium_test_idx.hsfrag");
        idx.save(&rag_path).unwrap();
        let idx2 = RagIndex::load(&rag_path).unwrap();
        let _ = std::fs::remove_file(&rag_path);
        assert_eq!(idx2.chunks.len(), 3);

        let docs = vec![
            ("frame.c".into(), "uint32_t chunk_len = read_u32_le(buf);".into()),
            ("theme.ts".into(), "button color stylesheet css".into()),
            ("frame.h".into(), "struct frame_hdr { uint32_t chunk_len; };".into()),
        ];
        let order = rag::order_documents_by_similarity(&docs);
        // frame.c (0) should immediately be followed by frame.h (2), not theme.ts (1)
        assert_eq!(order, vec![0, 2, 1]);
    }

    #[test]
    fn test_q4_quantized_transformer_memory_and_logits() {
        let cfg = ModelConfig {
            vocab_size: 64,
            dim: 128,
            hidden_dim: 256,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let model = Transformer::new(cfg.clone(), 2026).unwrap();
        let q8 = QuantizedTransformer::from_transformer(&model);
        let q4 = QuantizedTransformer::from_transformer_q4(&model);

        assert_eq!(q8.quant_label(), "q8_0");
        assert_eq!(q4.quant_label(), "q4_0");

        // Quantized projection bytes: Q4_0 uses 20 bytes/32 weights vs Q8_0 36 bytes/32 weights (~0.556x).
        let q8_proj_bytes: usize = q8.layers.iter().map(|l| {
            l.wq.byte_size() + l.wk.byte_size() + l.wv.byte_size() + l.wo.byte_size()
                + l.w_gate.byte_size() + l.w_up.byte_size() + l.w_down.byte_size()
        }).sum::<usize>() + q8.lm_head.byte_size();
        let q4_proj_bytes: usize = q4.layers.iter().map(|l| {
            l.wq.byte_size() + l.wk.byte_size() + l.wv.byte_size() + l.wo.byte_size()
                + l.w_gate.byte_size() + l.w_up.byte_size() + l.w_down.byte_size()
        }).sum::<usize>() + q4.lm_head.byte_size();

        let ratio = q4_proj_bytes as f64 / q8_proj_bytes as f64;
        assert!(
            (0.50..=0.60).contains(&ratio),
            "Expected Q4_0 projection footprint ~55.6% of Q8_0, got {ratio:.3} ({q4_proj_bytes} vs {q8_proj_bytes})"
        );
        assert!(
            q4.memory_bytes() < q8.memory_bytes(),
            "Expected Q4_0 total memory ({}) < Q8_0 ({})",
            q4.memory_bytes(),
            q8.memory_bytes()
        );

        let prompt = [3, 17, 42, 9, 25];
        let mut kv_fp = KvCache::new(&cfg);
        let mut kv_q4_full = KvCache::new(&cfg);
        let logits_fp = model.forward_infer(&prompt, &mut kv_fp).unwrap();
        let logits_q4 = q4.forward_infer(&prompt, &mut kv_q4_full).unwrap();

        assert!(logits_q4.iter().all(|x| x.is_finite()));

        // Verify cosine similarity between FP32 and Q4_0 logits is high.
        let mut dot = 0.0f64;
        let mut n_fp = 0.0f64;
        let mut n_q4 = 0.0f64;
        for (&a, &b) in logits_fp.iter().zip(logits_q4.iter()) {
            dot += (a as f64) * (b as f64);
            n_fp += (a as f64) * (a as f64);
            n_q4 += (b as f64) * (b as f64);
        }
        let cos = dot / (n_fp.sqrt() * n_q4.sqrt()).max(1e-12);
        assert!(cos > 0.95, "Q4_0 logits correlation too low: cos={cos:.4}");

        // Verify incremental KV-cache decode matches full prefill for Q4_0.
        let mut kv_q4_step = KvCache::new(&cfg);
        let _ = q4.forward_infer(&prompt[..4], &mut kv_q4_step).unwrap();
        let logits_q4_step = q4.forward_infer(&prompt[4..], &mut kv_q4_step).unwrap();
        let step_diff = logits_q4
            .iter()
            .zip(logits_q4_step.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(step_diff < 1e-4, "Q4_0 KV-cache decode mismatch: {step_diff}");
    }

    #[test]
    fn test_sampler_greedy_topk_topp_minp_and_repetition_penalty() {
        let logits = vec![-1.5, 0.2, 2.5, 1.0, 2.2, -0.5, 0.0, 0.1];

        // 1. Greedy (temperature <= 0) returns exact argmax (index 2) regardless of history/penalty.
        let greedy_cfg = SamplerConfig {
            temperature: 0.0,
            top_k: 4,
            top_p: 0.9,
            min_p: 0.05,
            repetition_penalty: 2.0,
        };
        let mut rng = Rng::new(42);
        assert_eq!(sample_token(&logits, &[2, 2, 2], &greedy_cfg, &mut rng), 2);

        // 2. top_k == 1 with neutral repetition penalty matches greedy argmax.
        let top1_cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
        };
        for _ in 0..20 {
            assert_eq!(sample_token(&logits, &[], &top1_cfg, &mut rng), 2);
        }

        // 3. repetition_penalty > 1.0 strictly lowers empirical frequency of recently seen token.
        let rep_logits = vec![2.0, 1.8, -1.0, -2.0];
        let base_cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
        };
        let pen_cfg = SamplerConfig {
            repetition_penalty: 3.0,
            ..base_cfg.clone()
        };
        let mut rng_a = Rng::new(777);
        let mut rng_b = Rng::new(777);
        let mut count_0_no_pen = 0usize;
        let mut count_0_with_pen = 0usize;
        for _ in 0..600 {
            if sample_token(&rep_logits, &[0], &base_cfg, &mut rng_a) == 0 {
                count_0_no_pen += 1;
            }
            if sample_token(&rep_logits, &[0], &pen_cfg, &mut rng_b) == 0 {
                count_0_with_pen += 1;
            }
        }
        assert!(
            count_0_with_pen < (count_0_no_pen * 2) / 3,
            "Expected repetition_penalty to sharply lower token 0 frequency: {count_0_no_pen} -> {count_0_with_pen}"
        );

        // 4. top_p and min_p keep sampled tokens within valid vocab bounds and prune tail tokens.
        let peaked = vec![10.0, 9.8, 0.0, -5.0, -5.0, -5.0];
        let filter_cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.9,
            min_p: 0.2,
            repetition_penalty: 1.0,
        };
        let mut rng_f = Rng::new(999);
        for _ in 0..100 {
            let tok = sample_token(&peaked, &[], &filter_cfg, &mut rng_f);
            assert!((0..peaked.len() as i32).contains(&tok));
            assert!(tok == 0 || tok == 1, "Tail token {tok} should have been filtered out");
        }

        // 5. Identical seeds produce identical sampled sequences.
        let seq_cfg = SamplerConfig {
            temperature: 0.8,
            top_k: 6,
            top_p: 0.95,
            min_p: 0.05,
            repetition_penalty: 1.15,
        };
        let mut r1 = Rng::new(12345);
        let mut r2 = Rng::new(12345);
        let mut hist1 = vec![1, 3];
        let mut hist2 = vec![1, 3];
        for _ in 0..32 {
            let t1 = sample_token(&logits, &hist1, &seq_cfg, &mut r1);
            let t2 = sample_token(&logits, &hist2, &seq_cfg, &mut r2);
            assert_eq!(t1, t2);
            assert!((0..logits.len() as i32).contains(&t1));
            hist1.push(t1);
            hist2.push(t2);
        }
    }

    #[test]
    fn test_adamw_wsd_and_cosine_lr_schedules() {
        let cfg = ModelConfig {
            vocab_size: 16,
            dim: 16,
            hidden_dim: 32,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let mut model = Transformer::new(cfg, 42).unwrap();

        // 1. Cosine schedule: linear warmup -> peak -> smooth cosine decay to min_lr.
        let mut cos_opt = AdamW::new(
            &model,
            AdamWConfig {
                lr: 1e-2,
                min_lr: 1e-3,
                warmup_steps: 10,
                total_steps: 100,
                schedule: LrSchedule::Cosine,
                ..Default::default()
            },
        );
        cos_opt.step = 0;
        assert!((cos_opt.current_lr() - 1e-3).abs() < 1e-6); // (0+1)/10 * 1e-2
        let mut prev = 0.0f32;
        for s in 0..10 {
            cos_opt.step = s;
            let lr = cos_opt.current_lr();
            assert!(lr > prev, "Warmup should strictly increase at step {s}: {prev} -> {lr}");
            prev = lr;
        }
        cos_opt.step = 10;
        assert!((cos_opt.current_lr() - 1e-2).abs() < 1e-6, "Peak LR at warmup end");
        cos_opt.step = 55;
        let mid_expected = 0.5 * (1e-2 + 1e-3);
        assert!(
            (cos_opt.current_lr() - mid_expected).abs() < 1e-5,
            "Cosine midpoint mismatch: {}",
            cos_opt.current_lr()
        );
        let mut prev_decay = 1e-2f32;
        for s in 11..=100 {
            cos_opt.step = s;
            let lr = cos_opt.current_lr();
            assert!(lr <= prev_decay + 1e-7, "Cosine decay must be non-increasing at step {s}");
            prev_decay = lr;
        }
        cos_opt.step = 100;
        assert!((cos_opt.current_lr() - 1e-3).abs() < 1e-6, "Cosine must reach min_lr");

        // 2. WSD schedule: linear warmup -> stable peak plateau -> 1-sqrt decay to min_lr.
        let mut wsd_opt = AdamW::new(
            &model,
            AdamWConfig {
                lr: 1e-2,
                min_lr: 1e-3,
                warmup_steps: 10,
                total_steps: 100,
                schedule: LrSchedule::Wsd { decay_fraction: 0.25 },
                ..Default::default()
            },
        );
        wsd_opt.step = 0;
        assert!((wsd_opt.current_lr() - 1e-3).abs() < 1e-6);
        for s in 10..=77 {
            wsd_opt.step = s;
            assert!(
                (wsd_opt.current_lr() - 1e-2).abs() < 1e-6,
                "WSD should hold peak lr during stable plateau at step {s}, got {}",
                wsd_opt.current_lr()
            );
        }
        let mut prev_wsd = 1e-2f32;
        for s in 78..=100 {
            wsd_opt.step = s;
            let lr = wsd_opt.current_lr();
            assert!(lr < prev_wsd, "WSD decay should strictly decrease at step {s}: {prev_wsd} -> {lr}");
            prev_wsd = lr;
        }
        wsd_opt.step = 100;
        assert!((wsd_opt.current_lr() - 1e-3).abs() < 1e-6, "WSD must reach min_lr");

        // 3. Decoupled weight decay shrinks 2D weights under zero gradient, leaving 1D norms intact.
        let mut wd_opt = AdamW::new(
            &model,
            AdamWConfig {
                lr: 1e-1,
                min_lr: 1e-1,
                weight_decay: 0.2,
                warmup_steps: 0,
                total_steps: 10,
                schedule: LrSchedule::Cosine,
                ..Default::default()
            },
        );
        let zero_grads = model.alloc_grads();
        let wq_norm_before: f32 = model.layers[0].wq.data.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_1d_before = model.layers[0].attn_norm.data.clone();
        let (gnorm, _) = wd_opt.step(&mut model, &zero_grads);
        assert_eq!(gnorm, 0.0);
        let wq_norm_after: f32 = model.layers[0].wq.data.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            wq_norm_after < wq_norm_before * 0.99,
            "Expected weight decay to shrink 2D weights: {wq_norm_before} -> {wq_norm_after}"
        );
        assert_eq!(
            model.layers[0].attn_norm.data, norm_1d_before,
            "1D norm weights must not receive weight decay"
        );
    }

    #[test]
    fn test_checkpoint_save_load_preserves_weights_and_optimizer_state() {
        let dir = std::env::temp_dir().join(format!(
            "helium_ckpt_roundtrip_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ckpt_path = dir.join("model_opt.hsf");
        let bad_path = dir.join("bad.hsf");

        let cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            hidden_dim: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let mut model = Transformer::new(cfg, 88).unwrap();
        let opt_cfg = AdamWConfig {
            lr: 5e-3,
            min_lr: 5e-4,
            warmup_steps: 2,
            total_steps: 20,
            ..Default::default()
        };
        let mut opt = AdamW::new(&model, opt_cfg.clone());
        let mut grads = model.alloc_grads();
        let tokens = [1, 4, 9, 12, 5, 7];
        let targets = [4, 9, 12, 5, 7, 2];

        for _ in 0..2 {
            for g in &mut grads {
                g.zero_grad();
            }
            let _ = model.forward_backward(&tokens, &targets, 1, 6, -100, &mut grads);
            opt.step(&mut model, &grads);
        }
        assert_eq!(opt.step, 2);
        assert!(opt.m.iter().any(|buf| buf.iter().any(|&v| v != 0.0)));
        assert!(opt.v.iter().any(|buf| buf.iter().any(|&v| v > 0.0)));

        checkpoint::save_checkpoint(&ckpt_path, &model, Some(&opt)).unwrap();

        let mut opt_loaded = AdamW::new(&model, opt_cfg);
        let (model_loaded, loaded_step) =
            checkpoint::load_checkpoint(&ckpt_path, Some(&mut opt_loaded)).unwrap();

        assert_eq!(loaded_step, 2);
        assert_eq!(opt_loaded.step, 2);

        // Bit-exact parameter roundtrip
        let orig_params = model.params();
        let load_params = model_loaded.params();
        assert_eq!(orig_params.len(), load_params.len());
        for (i, (a, b)) in orig_params.iter().zip(load_params.iter()).enumerate() {
            assert_eq!(a.shape, b.shape, "Param {i} shape mismatch");
            for (j, (&va, &vb)) in a.data.iter().zip(b.data.iter()).enumerate() {
                assert_eq!(
                    va.to_bits(),
                    vb.to_bits(),
                    "Param {i}[{j}] bit mismatch: {va} vs {vb}"
                );
            }
        }

        // Bit-exact optimizer moment (m, v) roundtrip
        assert_eq!(opt.m.len(), opt_loaded.m.len());
        assert_eq!(opt.v.len(), opt_loaded.v.len());
        for (i, (ma, mb)) in opt.m.iter().zip(opt_loaded.m.iter()).enumerate() {
            assert_eq!(ma.len(), mb.len(), "m[{i}] len mismatch");
            for (j, (&va, &vb)) in ma.iter().zip(mb.iter()).enumerate() {
                assert_eq!(va.to_bits(), vb.to_bits(), "m[{i}][{j}] bit mismatch");
            }
        }
        for (i, (va, vb)) in opt.v.iter().zip(opt_loaded.v.iter()).enumerate() {
            assert_eq!(va.len(), vb.len(), "v[{i}] len mismatch");
            for (j, (&xa, &xb)) in va.iter().zip(vb.iter()).enumerate() {
                assert_eq!(xa.to_bits(), xb.to_bits(), "v[{i}][{j}] bit mismatch");
            }
        }

        // Invalid magic returns error
        std::fs::write(&bad_path, b"NOPE12345678").unwrap();
        assert!(checkpoint::load_checkpoint(&bad_path, None).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_newton_schulz_5_orthogonality_and_muon_loss_decrease() {
        let mut rng = Rng::new(2026);

        // 1. Square (16x16), wide (8x16 -> X X^T ≈ I), and tall (16x8 -> X^T X ≈ I)
        for &(rows, cols) in &[(16usize, 16usize), (8, 16), (16, 8)] {
            let g: Vec<f32> = (0..rows * cols).map(|_| rng.next_normal()).collect();
            let x = newton_schulz_5(&g, rows, cols);
            assert_eq!(x.len(), rows * cols);
            assert!(x.iter().all(|v| v.is_finite()));

            if rows <= cols {
                // Verify X X^T ≈ c*I_rows (Muon's quintic NS5 converges singular values into
                // ~[0.7, 1.15], so diagonals of X X^T cluster near ~0.75..1.1 and off-diagonals -> 0).
                let mut max_off = 0.0f32;
                let mut off_sq = 0.0f64;
                let mut off_cnt = 0usize;
                for i in 0..rows {
                    for j in 0..rows {
                        let mut dot = 0.0f32;
                        for k in 0..cols {
                            dot += x[i * cols + k] * x[j * cols + k];
                        }
                        if i == j {
                            assert!(
                                (0.45..=1.35).contains(&dot),
                                "NS5 ({rows}x{cols}) diag[{i}]={dot:.4} out of expected range"
                            );
                        } else {
                            max_off = max_off.max(dot.abs());
                            off_sq += (dot as f64) * (dot as f64);
                            off_cnt += 1;
                        }
                    }
                }
                let rms_off = (off_sq / off_cnt.max(1) as f64).sqrt();
                assert!(
                    rms_off < 0.15 && max_off < 0.35,
                    "NS5 ({rows}x{cols}) X X^T off-diagonals too large: rms_off={rms_off:.4}, max_off={max_off:.4}"
                );
            } else {
                // Verify X^T X ≈ c*I_cols
                let mut max_off = 0.0f32;
                let mut off_sq = 0.0f64;
                let mut off_cnt = 0usize;
                for i in 0..cols {
                    for j in 0..cols {
                        let mut dot = 0.0f32;
                        for k in 0..rows {
                            dot += x[k * cols + i] * x[k * cols + j];
                        }
                        if i == j {
                            assert!(
                                (0.45..=1.35).contains(&dot),
                                "NS5 ({rows}x{cols}) diag[{i}]={dot:.4} out of expected range"
                            );
                        } else {
                            max_off = max_off.max(dot.abs());
                            off_sq += (dot as f64) * (dot as f64);
                            off_cnt += 1;
                        }
                    }
                }
                let rms_off = (off_sq / off_cnt.max(1) as f64).sqrt();
                assert!(
                    rms_off < 0.15 && max_off < 0.35,
                    "NS5 ({rows}x{cols}) X^T X off-diagonals too large: rms_off={rms_off:.4}, max_off={max_off:.4}"
                );
            }
        }

        // 2. Hybrid MuonAdamW decreases loss sharply on a tiny Transformer and applies Muon ONLY
        //    to 2D hidden projections while keeping AdamW on embeddings, lm_head, and 1D norms.
        let cfg = ModelConfig {
            vocab_size: 32,
            dim: 16,
            hidden_dim: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let mut model = Transformer::new(cfg.clone(), 314).unwrap();
        let tokens = [1, 5, 12, 7, 3, 9, 14, 2];
        let targets = [5, 12, 7, 3, 9, 14, 2, 1];
        let mut grads = model.alloc_grads();
        let (loss0, _) = model.forward_loss(&tokens, &targets, 1, tokens.len(), -100);

        let mut opt = MuonAdamW::new(
            &model,
            AdamWConfig {
                lr: 1e-2,
                min_lr: 1e-3,
                muon_lr: 0.02,
                muon_momentum: 0.95,
                weight_decay: 0.01,
                warmup_steps: 3,
                total_steps: 40,
                ..Default::default()
            },
        );
        let mut last_loss = loss0;
        for _ in 0..35 {
            for g in &mut grads {
                g.zero_grad();
            }
            let (l, _) = model.forward_backward(&tokens, &targets, 1, tokens.len(), -100, &mut grads);
            let (gn, _) = opt.step(&mut model, &grads);
            assert!(l.is_finite() && gn.is_finite());
            last_loss = l;
        }
        assert!(
            last_loss < loss0 * 0.25,
            "Expected MuonAdamW loss to drop sharply: {loss0:.4} -> {last_loss:.4}"
        );

        // Verify parameter routing: wq (idx 2) used Muon (m populated, v untouched == 0),
        // while tok_embeddings (idx 0) and untied lm_head (last idx) used AdamW (v > 0).
        let p0 = layer_param_indices(&cfg, 0);
        assert!(opt.inner.m[p0.wq].iter().any(|&v| v != 0.0));
        assert!(opt.inner.v[p0.wq].iter().all(|&v| v == 0.0), "Muon 2D weight should not populate AdamW v");
        assert!(opt.inner.v[0].iter().any(|&v| v > 0.0), "tok_embeddings must use AdamW");
        let last_idx = opt.inner.v.len() - 1;
        assert!(opt.inner.v[last_idx].iter().any(|&v| v > 0.0), "lm_head must use AdamW");
        assert!(opt.inner.v[p0.attn_norm].iter().any(|&v| v > 0.0), "1D norm must use AdamW");
    }

    #[test]
    fn test_document_boundary_attention_masking_zero_leakage() {
        let eos_usize = 2usize;
        let eos_i32 = 2i32;

        // 1. compute_doc_ids increments right after each EOS token
        let doc_ids = compute_doc_ids(&[10, 11, eos_usize, 20, 21, 22, eos_usize, 30], eos_usize);
        assert_eq!(doc_ids, vec![0, 0, 0, 1, 1, 1, 1, 2]);

        let cfg = ModelConfig {
            vocab_size: 32,
            dim: 16,
            hidden_dim: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let mut model = Transformer::new(cfg.clone(), 777).unwrap();

        // Sequence A and Sequence B differ ONLY in doc 1 (positions 0..2); doc 2 (positions 3..6) is identical.
        let seq_a = [5i32, 6, eos_i32, 12, 13, 14];
        let seq_b = [19i32, 23, eos_i32, 12, 13, 14];
        let doc_ids_a = compute_doc_ids_batch(&seq_a, 1, seq_a.len(), eos_i32);
        let doc_ids_b = compute_doc_ids_batch(&seq_b, 1, seq_b.len(), eos_i32);
        assert_eq!(doc_ids_a, vec![0, 0, 0, 1, 1, 1]);
        assert_eq!(doc_ids_a, doc_ids_b);

        // Without doc mask, changing doc 1 changes doc 2 logits.
        let unmasked_a = model.forward_logits_masked(&seq_a, 1, seq_a.len(), None);
        let unmasked_b = model.forward_logits_masked(&seq_b, 1, seq_b.len(), None);
        let unmasked_doc2_diff: f32 = unmasked_a[3 * cfg.vocab_size..]
            .iter()
            .zip(&unmasked_b[3 * cfg.vocab_size..])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            unmasked_doc2_diff > 1e-4,
            "Sanity check: unmasked doc 2 should attend to doc 1, got diff={unmasked_doc2_diff}"
        );

        // With doc mask, changing doc 1 produces EXACT 0.0 change in doc 2 logits!
        let masked_a = model.forward_logits_masked(&seq_a, 1, seq_a.len(), Some(&doc_ids_a));
        let masked_b = model.forward_logits_masked(&seq_b, 1, seq_b.len(), Some(&doc_ids_b));
        let masked_doc2_diff: f32 = masked_a[3 * cfg.vocab_size..]
            .iter()
            .zip(&masked_b[3 * cfg.vocab_size..])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            masked_doc2_diff, 0.0,
            "Doc 2 logits must have ZERO leakage from doc 1 under doc-boundary mask"
        );

        // Zero gradient leakage: supervise ONLY doc 2 targets, verify doc 1 token embeddings receive 0.0 grad!
        let targets_doc2_only = [-100i32, -100, -100, 13, 14, 15];
        let mut grads = model.alloc_grads();
        let (_, valid) = model.forward_train_masked(
            &seq_a,
            &targets_doc2_only,
            1,
            seq_a.len(),
            -100,
            Some(&doc_ids_a),
            &mut grads,
        );
        assert_eq!(valid, 3);
        for &doc1_tok in &[5usize, 6, eos_usize] {
            let row = &grads[0].data[doc1_tok * cfg.dim..(doc1_tok + 1) * cfg.dim];
            let max_g = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            assert_eq!(
                max_g, 0.0,
                "Doc 1 token {doc1_tok} received non-zero gradient {max_g} from doc 2 loss!"
            );
        }

        // Numerical gradient check on layer 0 wq under doc-boundary masking
        let targets_all = [6i32, eos_i32, -100, 13, 14, 15];
        for g in &mut grads {
            g.zero_grad();
        }
        let _ = model.forward_train_masked(
            &seq_a,
            &targets_all,
            1,
            seq_a.len(),
            -100,
            Some(&doc_ids_a),
            &mut grads,
        );
        let p0 = layer_param_indices(&cfg, 0);
        let eps = 1e-3f32;
        for idx in 0..4 {
            let orig = model.layers[0].wq.data[idx];
            model.layers[0].wq.data[idx] = orig + eps;
            let (lp, _) = model.forward_loss_masked(&seq_a, &targets_all, 1, seq_a.len(), -100, Some(&doc_ids_a));
            model.layers[0].wq.data[idx] = orig - eps;
            let (lm, _) = model.forward_loss_masked(&seq_a, &targets_all, 1, seq_a.len(), -100, Some(&doc_ids_a));
            model.layers[0].wq.data[idx] = orig;
            let num_g = (lp - lm) / (2.0 * eps);
            let ana_g = grads[p0.wq].data[idx];
            assert!(
                (num_g - ana_g).abs() < 5e-2,
                "doc-masked wq[{idx}] num={num_g} vs ana={ana_g}"
            );
        }
    }

    #[test]
    fn test_forward_infer_embeddings_and_visual_splicing() {
        let cfg = ModelConfig {
            vocab_size: 48,
            dim: 64,
            hidden_dim: 128,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: ActFn::Silu,
            embed_scale: false,
            gemma: None,
        };
        let model = Transformer::new(cfg.clone(), 42).unwrap();
        let q8 = QuantizedTransformer::from_transformer(&model);
        let q4 = QuantizedTransformer::from_transformer_q4(&model);

        let tokens = [3i32, 11, 27, 5, 19];

        // 1. Bit-exact parity (< 1e-6) between forward_infer and forward_infer_embeddings for FP32, Q8, Q4
        let embeds_fp = model.embed_tokens(&tokens);
        let mut kv_tok = KvCache::new(&cfg);
        let mut kv_emb = KvCache::new(&cfg);
        let logits_tok = model.forward_infer(&tokens, &mut kv_tok).unwrap();
        let logits_emb = model
            .forward_infer_embeddings(&embeds_fp, tokens.len(), &mut kv_emb)
            .unwrap();
        let diff_fp = logits_tok
            .iter()
            .zip(logits_emb.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_fp < 1e-6, "FP32 forward_infer_embeddings parity failed: max_diff={diff_fp}");
        assert_eq!(kv_tok.len, kv_emb.len);

        for qm in [&q8, &q4] {
            let embeds_q = qm.embed_tokens(&tokens);
            let mut kv_qt = KvCache::new(&cfg);
            let mut kv_qe = KvCache::new(&cfg);
            let l_qt = qm.forward_infer(&tokens, &mut kv_qt).unwrap();
            let l_qe = qm
                .forward_infer_embeddings(&embeds_q, tokens.len(), &mut kv_qe)
                .unwrap();
            let diff_q = l_qt
                .iter()
                .zip(l_qe.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff_q < 1e-6,
                "{} forward_infer_embeddings parity failed: max_diff={diff_q}",
                qm.quant_label()
            );
        }

        // 2. Visual embedding splicing with VisionEncoder: two different images must yield different logits
        let vcfg = VisionConfig::tiny_fixture(); // lm_hidden_size = 64 == cfg.dim, num_visual_tokens = 4
        let vision = VisionEncoder::new(vcfg.clone(), 99).unwrap();
        let img_red = RgbImage::new(8, 8, [255u8, 0, 0].repeat(64)).unwrap();
        let img_blue = RgbImage::new(8, 8, [0u8, 0, 255].repeat(64)).unwrap();
        let vis_red = vision.encode_image(&img_red).unwrap();
        let vis_blue = vision.encode_image(&img_blue).unwrap();
        assert_eq!(vis_red.shape, vec![4, 64]);

        const IMAGE_PAD: usize = 47;
        let mm_tokens = [1usize, 4, IMAGE_PAD, 9, 12]; // 4 text tokens + 1 image pad -> 4 + 4 = 8 positions
        let (emb_red, seq_red) = model
            .build_multimodal_embeddings(&mm_tokens, IMAGE_PAD, &[&vis_red.data])
            .unwrap();
        let (emb_blue, seq_blue) = model
            .build_multimodal_embeddings(&mm_tokens, IMAGE_PAD, &[&vis_blue.data])
            .unwrap();
        assert_eq!(seq_red, 8);
        assert_eq!(seq_blue, 8);

        let mut kv_r = KvCache::new(&cfg);
        let mut kv_b = KvCache::new(&cfg);
        let logits_r = model.forward_infer_embeddings(&emb_red, seq_red, &mut kv_r).unwrap();
        let logits_b = model.forward_infer_embeddings(&emb_blue, seq_blue, &mut kv_b).unwrap();
        let vis_logit_diff = logits_r
            .iter()
            .zip(logits_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            vis_logit_diff > 1e-4,
            "Expected distinct images to produce distinct logits, got max_diff={vis_logit_diff}"
        );

        // Also verify QuantizedTransformer multimodal splicing produces distinct finite logits
        let (qemb_r, qseq_r) = q8
            .build_multimodal_embeddings(&mm_tokens, IMAGE_PAD, &[&vis_red.data])
            .unwrap();
        let (qemb_b, qseq_b) = q8
            .build_multimodal_embeddings(&mm_tokens, IMAGE_PAD, &[&vis_blue.data])
            .unwrap();
        let mut qkv_r = KvCache::new(&cfg);
        let mut qkv_b = KvCache::new(&cfg);
        let ql_r = q8.forward_infer_embeddings(&qemb_r, qseq_r, &mut qkv_r).unwrap();
        let ql_b = q8.forward_infer_embeddings(&qemb_b, qseq_b, &mut qkv_b).unwrap();
        let q_diff = ql_r
            .iter()
            .zip(ql_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            q_diff > 1e-4,
            "Expected Q8 multimodal logits to change with image content, got max_diff={q_diff}"
        );
    }
}
