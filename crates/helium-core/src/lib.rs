pub mod checkpoint;
pub mod config;
pub mod json;
pub mod lora;
pub mod model;
pub mod moe;
pub mod optim;
pub mod quantized;
pub mod safetensors;
pub mod sampler;
pub mod tensor;

pub use config::ModelConfig;
pub use model::{KvCache, Transformer};
pub use optim::{AdamW, AdamWConfig};
pub use quantized::QuantizedTransformer;
pub use sampler::{sample_token, SamplerConfig};
pub use tensor::{Rng, Tensor};

/// Common inference interface for FP32 `Transformer` and `Q8_0` `QuantizedTransformer`.
pub trait InferModel {
    fn config(&self) -> &ModelConfig;
    fn forward_infer(&self, tokens: &[i32], kv_cache: &mut KvCache) -> Result<Vec<f32>, String>;
}

impl InferModel for Transformer {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn forward_infer(&self, tokens: &[i32], kv_cache: &mut KvCache) -> Result<Vec<f32>, String> {
        Transformer::forward_infer(self, tokens, kv_cache)
    }
}

impl InferModel for QuantizedTransformer {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn forward_infer(&self, tokens: &[i32], kv_cache: &mut KvCache) -> Result<Vec<f32>, String> {
        QuantizedTransformer::forward_infer(self, tokens, kv_cache)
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
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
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
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: true,
            n_experts: 1,
            n_experts_per_tok: 1,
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
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 4,
            n_experts_per_tok: 2,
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

        // Standalone LoRA save check
        let adapter = lora::LoraAdapter::new(&dense, lora::LoraConfig::default(), 42);
        let tmp = std::env::temp_dir().join("helium_test_lora.hsflora");
        adapter.save(&tmp).unwrap();
        let bytes = std::fs::read(&tmp).unwrap();
        assert_eq!(&bytes[..8], b"HSFLORA1");
        let _ = std::fs::remove_file(&tmp);
    }
}
