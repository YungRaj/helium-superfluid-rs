pub mod checkpoint;
pub mod config;
pub mod json;
pub mod lora;
pub mod model;
pub mod moe;
pub mod optim;
pub mod safetensors;
pub mod sampler;
pub mod tensor;

pub use config::ModelConfig;
pub use model::{KvCache, Transformer};
pub use optim::{AdamW, AdamWConfig};
pub use sampler::{sample_token, SamplerConfig};
pub use tensor::{Rng, Tensor};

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
}
