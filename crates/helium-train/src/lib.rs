//! Pretraining, Continual Pre-Training (CPT), & Agentic Supervised Fine-Tuning (SFT) pipeline for Helium Superfluid.

pub mod cpt;
pub mod dataset;
pub mod pretrain;
pub mod rl;
pub mod sft;

pub use cpt::{
    format_causal_jsonl_record, mask_eos_boundaries, normalize_hex_runs, pack_cpt_corpus,
    train_cpt, BoundaryMaskedSource, CptConfig, CptPackConfig, MixtureComponent, MixtureDataset,
};
pub use dataset::{
    collect_corpus_text, collect_corpus_text_balanced, BatchSource, MmapTokenDataset, SftDataset,
    SftExample, ShardedMmapDataset, TokenDataset, IGNORE_INDEX,
};
pub use pretrain::{cuda_attn_bench, cuda_attn_selftest, cuda_selftest, train_pretrain};
pub use rl::{train_dpo, train_grpo};
pub use sft::{train_lora, train_lora_adapter, train_sft};

use helium_core::LrSchedule;
use std::path::PathBuf;

/// Hyperparameters and I/O configuration shared across pretraining, SFT, and LoRA runs.
#[derive(Clone, Debug)]
pub struct TrainConfig {
    /// Micro-batch size per forward/backward pass.
    pub batch_size: usize,
    /// Sequence length in tokens.
    pub seq_len: usize,
    /// Number of micro-batches accumulated before each optimizer step.
    pub grad_accum_steps: usize,
    /// Total optimizer steps to execute.
    pub steps: usize,
    /// Peak learning rate.
    pub lr: f32,
    /// Minimum cosine/WSD decay learning rate.
    pub min_lr: f32,
    /// Linear warmup steps before decay.
    pub warmup_steps: usize,
    /// AdamW decoupled weight decay coefficient.
    pub weight_decay: f32,
    /// Global gradient norm clipping threshold.
    pub grad_clip: f32,
    /// Step interval for console loss/speed logging.
    pub log_every: usize,
    /// Step interval for validation evaluation (0 disables).
    pub eval_every: usize,
    /// Step interval for intermediate checkpoint saves (0 saves only at end).
    pub save_every: usize,
    /// Output `.hsf` checkpoint path.
    pub checkpoint_out: PathBuf,
    /// Optional checkpoint path to resume weights and step counter from.
    pub resume_from: Option<PathBuf>,
    /// Recompute layer activations during backward to reduce memory usage.
    pub grad_checkpoint: bool,
    /// Deterministic PRNG seed for batch sampling and initialization.
    pub seed: u64,
    /// Number of validation batches averaged per validation domain at each evaluation.
    pub eval_batches: usize,
    /// Learning-rate schedule used by pretraining (`Cosine` or `Wsd`).
    pub schedule: LrSchedule,
    /// CUDA device IDs to train on (default: `[0]`; multiple IDs enable multi-GPU DDP).
    pub devices: Vec<usize>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            batch_size: 4,
            seq_len: 128,
            grad_accum_steps: 1,
            steps: 200,
            lr: 6e-4,
            min_lr: 6e-5,
            warmup_steps: 20,
            weight_decay: 0.1,
            grad_clip: 1.0,
            log_every: 10,
            eval_every: 50,
            save_every: 100,
            checkpoint_out: PathBuf::from("checkpoints/helium_latest.hsf"),
            resume_from: None,
            grad_checkpoint: false,
            seed: 42,
            eval_batches: 4,
            schedule: LrSchedule::Cosine,
            devices: vec![0],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helium_core::{ModelConfig, Transformer};
    use helium_tokenizer::EOS_ID;

    #[test]
    fn test_cpt_mixture_wsd_freeze_and_causal_packer() {
        // 1. Symbolic hex run normalizer
        let raw_hex = "payload = \"\\x41\\x41\\x41\\x41\\x41\\x41\\x41\\x41\\x41\\x41\"";
        let norm_hex = normalize_hex_runs(raw_hex);
        assert!(norm_hex.contains("(b\"\\x41\" * 0xa)"), "Got: {norm_hex}");

        // 2. Causal JSONL pack ordering: Context -> Diagnostics -> Root-Cause -> Verification -> Resolution
        let rec = helium_core::json::parse_json(
            r#"{"id":"bug_42","fix_diff":"- len + 4\n+ len.checked_add(4)","pre_code":"uint32_t total = len + 4;","diagnostics":"ASAN: heap-buffer-overflow","analysis":"32-bit wraparound when len >= 0xfffffffc","trigger":"struct.pack('<I', 0xfffffffd)"}"#,
        )
        .unwrap();
        let (_, body) = format_causal_jsonl_record(&rec, true).unwrap();
        let p_ctx = body.find("### Context").unwrap();
        let p_diag = body.find("### Diagnostics").unwrap();
        let p_ana = body.find("### Root-Cause Analysis").unwrap();
        let p_trig = body.find("### Verification Test").unwrap();
        let p_res = body.find("### Resolution").unwrap();
        assert!(p_ctx < p_diag && p_diag < p_ana && p_ana < p_trig && p_trig < p_res);

        // 3. EOS boundary masking + MixtureDataset + CPT with frozen embeddings & L2-SP
        let mut t_in = vec![10, EOS_ID, 20, 21];
        let mut t_tg = vec![EOS_ID, 20, 21, 22];
        mask_eos_boundaries(&t_in, &mut t_tg, EOS_ID);
        assert_eq!(t_tg, vec![EOS_ID, IGNORE_INDEX, 21, 22]);
        t_in.clear();

        let ds_domain = TokenDataset { tokens: vec![5, 6, 7, 8, EOS_ID, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24] };
        let ds_replay = TokenDataset { tokens: vec![11, 12, 13, 14, EOS_ID, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30] };
        let mix = MixtureDataset::new(
            vec![
                MixtureComponent { name: "domain".into(), weight: 0.7, source: Box::new(ds_domain) },
                MixtureComponent { name: "replay".into(), weight: 0.3, source: Box::new(ds_replay) },
            ],
            Some(EOS_ID),
        )
        .unwrap();

        let mut cfg = ModelConfig::gemma_small(32);
        cfg.dim = 16;
        cfg.hidden_dim = 32;
        cfg.n_layers = 2;
        cfg.n_heads = 4;
        cfg.n_kv_heads = 2;
        cfg.head_dim = 4;
        cfg.max_seq_len = 16;
        cfg.tie_word_embeddings = false; // test freezing input embeddings independently
        let base_model = Transformer::new(cfg, 99).unwrap();
        let orig_emb = base_model.tok_embeddings.data.clone();

        let ckpt_tmp = std::env::temp_dir().join("helium_test_cpt_out.hsf");
        let tcfg = TrainConfig {
            batch_size: 2,
            seq_len: 8,
            steps: 12,
            lr: 5e-3,
            min_lr: 5e-4,
            warmup_steps: 2,
            eval_every: 6,
            save_every: 0,
            checkpoint_out: ckpt_tmp.clone(),
            ..Default::default()
        };
        let ccfg = CptConfig {
            schedule: LrSchedule::Wsd { decay_fraction: 0.25 },
            freeze_embeddings: true,
            l2sp_alpha: 1e-3,
            eos_id: Some(EOS_ID),
        };

        let adapted = train_cpt(base_model, tcfg, ccfg, &mix, Some(&mix)).unwrap();
        assert_eq!(adapted.tok_embeddings.data, orig_emb, "Embeddings should remain frozen");
        let _ = std::fs::remove_file(&ckpt_tmp);
        let _ = std::fs::remove_file(ckpt_tmp.with_extension("best.hsf"));
        let _ = std::fs::remove_file(ckpt_tmp.with_extension("cpt_metrics.jsonl"));
    }
}
