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
    batch_doc_ids, collect_corpus_text, collect_corpus_text_balanced, restore_rng_state,
    snapshot_rng_state, BatchSource, DatasetCursor, MmapTokenDataset, SftDataset, SftExample,
    ShardedMmapDataset, TokenDataset, IGNORE_INDEX,
};
pub use pretrain::{
    cuda_attn_bench, cuda_attn_selftest, cuda_selftest, train_pretrain, Zero1DdpCoordinator,
};
pub use rl::{train_dpo, train_grpo};
pub use sft::{train_lora, train_lora_adapter, train_sft};

use helium_core::{LrSchedule, OptimizerKind};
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
    /// Optimizer algorithm (`OptimizerKind::AdamW` or hybrid `OptimizerKind::Muon`).
    pub optimizer: OptimizerKind,
    /// Peak learning rate for Muon 2D hidden projection matrices (default `0.02`).
    pub muon_lr: f32,
    /// Nesterov momentum coefficient for Muon (default `0.95`).
    pub muon_momentum: f32,
    /// Enable document-boundary attention masking so packed sequences never cross-attend across `eos_id`.
    pub doc_mask: bool,
    /// End-of-sequence token ID used to split packed documents when `doc_mask` is enabled.
    pub eos_id: i32,
    /// ZeRO optimizer sharding stage (`0` = standard DDP, `1` = ZeRO-1 optimizer state sharding).
    pub zero_stage: u8,
    /// Auxiliary logit z-loss coefficient (`z_loss * lse^2`) for BF16/FP8 pretraining stability (`0.0` disables; typical `1e-4`).
    pub z_loss: f32,
    /// Skip optimizer updates when `grad_norm > spike_mult * ema_grad_norm` after warmup (`0.0` disables; typical `10.0`).
    pub spike_mult: f32,
    /// Exponential moving average weight decay during the final training phase (`0.0` disables; typical `0.99`).
    pub ema_decay: f32,
    /// Enable FP8 (E4M3) mixed-precision GEMMs via cuBLASLt on Ada/Hopper/Blackwell (`sm_89+`).
    pub fp8: bool,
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
            optimizer: OptimizerKind::AdamW,
            muon_lr: 0.02,
            muon_momentum: 0.95,
            doc_mask: false,
            eos_id: helium_tokenizer::EOS_ID,
            zero_stage: 0,
            z_loss: 0.0,
            spike_mult: 0.0,
            ema_decay: 0.0,
            fp8: false,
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

    fn tiny_e2e_model_cfg(vocab_size: usize) -> ModelConfig {
        ModelConfig {
            vocab_size,
            dim: 32,
            hidden_dim: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rope_scaling: Default::default(),
            rms_norm_eps: 1e-5,
            qk_norm: true,
            tie_word_embeddings: false,
            n_experts: 1,
            n_experts_per_tok: 1,
            qkv_bias: false,
            act_fn: helium_core::ActFn::Silu,
            embed_scale: false,
            gemma: None,
        }
    }

    #[test]
    fn test_pretrain_e2e_loss_drops_and_writes_artifacts() {
        let dir = std::env::temp_dir().join(format!(
            "helium_pretrain_e2e_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ckpt_path = dir.join("tiny_pretrain.hsf");

        let cfg = tiny_e2e_model_cfg(64);
        let pattern: [i32; 12] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47];
        let mut tokens = Vec::with_capacity(pattern.len() * 40);
        for _ in 0..40 {
            tokens.extend_from_slice(&pattern);
        }
        let ds = TokenDataset { tokens };

        let seq_len = 12usize;
        let eval_in: Vec<i32> = ds.tokens[..seq_len].to_vec();
        let eval_tg: Vec<i32> = ds.tokens[1..seq_len + 1].to_vec();

        let seed = 42u64;
        let init_model = Transformer::new(cfg.clone(), seed).unwrap();
        let (loss_before, valid_before) =
            init_model.forward_loss(&eval_in, &eval_tg, 1, seq_len, IGNORE_INDEX);
        assert_eq!(valid_before, seq_len);
        assert!(loss_before.is_finite() && loss_before > 1.0);

        let tcfg = TrainConfig {
            batch_size: 2,
            seq_len,
            grad_accum_steps: 1,
            steps: 14,
            lr: 1e-2,
            min_lr: 1e-3,
            warmup_steps: 2,
            weight_decay: 0.01,
            grad_clip: 1.0,
            log_every: 14,
            eval_every: 4,
            eval_batches: 2,
            save_every: 0,
            checkpoint_out: ckpt_path.clone(),
            resume_from: None,
            grad_checkpoint: false,
            seed,
            schedule: LrSchedule::Cosine,
            devices: vec![0],
            ..Default::default()
        };

        let trained = train_pretrain(cfg.clone(), tcfg, &ds).unwrap();
        let (loss_after, _) =
            trained.forward_loss(&eval_in, &eval_tg, 1, seq_len, IGNORE_INDEX);
        assert!(
            loss_after < loss_before * 0.5,
            "Expected pretrain loss to drop >50%: {loss_before:.4} -> {loss_after:.4}"
        );

        // Verify artifacts (.hsf, .best.hsf, .metrics.jsonl)
        let metrics_path = ckpt_path.with_extension("metrics.jsonl");
        let best_path = ckpt_path.with_extension("best.hsf");
        assert!(ckpt_path.is_file(), "Missing final checkpoint: {}", ckpt_path.display());
        assert!(best_path.is_file(), "Missing best checkpoint: {}", best_path.display());
        assert!(metrics_path.is_file(), "Missing metrics log: {}", metrics_path.display());

        let metrics_txt = std::fs::read_to_string(&metrics_path).unwrap();
        let lines: Vec<&str> = metrics_txt.lines().filter(|l| !l.trim().is_empty()).collect();
        assert!(
            lines.len() >= 4,
            "Expected at least 4 eval metric entries (steps 4,8,12,14), got {}",
            lines.len()
        );
        for line in &lines {
            let obj = helium_core::json::parse_json(line).unwrap();
            assert!(obj.get("step").is_some(), "Missing step in {line}");
            assert!(obj.get("train_loss").is_some(), "Missing train_loss in {line}");
            assert!(obj.get("val_loss").is_some(), "Missing val_loss in {line}");
        }

        // Reload checkpoint and verify bit-exact weights
        let (reloaded, step) = helium_core::checkpoint::load_checkpoint(&ckpt_path, None).unwrap();
        assert_eq!(step, 14);
        let p_orig = trained.params();
        let p_load = reloaded.params();
        assert_eq!(p_orig.len(), p_load.len());
        for (idx, (a, b)) in p_orig.iter().zip(p_load.iter()).enumerate() {
            assert_eq!(a.shape, b.shape, "Param {idx} shape mismatch");
            assert_eq!(a.data, b.data, "Param {idx} weights changed across save/load");
        }
        let (loss_reloaded, _) =
            reloaded.forward_loss(&eval_in, &eval_tg, 1, seq_len, IGNORE_INDEX);
        assert!((loss_reloaded - loss_after).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sft_and_lora_e2e_loss_drops() {
        let dir = std::env::temp_dir().join(format!(
            "helium_sft_lora_e2e_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cfg = tiny_e2e_model_cfg(64);

        // Empty SFT dataset must return an error for both train_sft and train_lora_adapter.
        let empty_ds = SftDataset { examples: Vec::new() };
        let err_cfg = TrainConfig {
            steps: 2,
            checkpoint_out: dir.join("unused.hsf"),
            ..Default::default()
        };
        assert!(train_sft(cfg.clone(), err_cfg.clone(), &empty_ds).is_err());
        let base_for_err = Transformer::new(cfg.clone(), 7).unwrap();
        assert!(
            train_lora_adapter(
                base_for_err,
                helium_core::lora::LoraConfig { rank: 4, alpha: 8.0 },
                err_cfg,
                &empty_ds,
            )
            .is_err()
        );

        // Masked SFT examples: prompt tokens masked with IGNORE_INDEX, assistant tokens supervised.
        let ex_tokens = vec![2, 5, 6, 7, 10, 12, 14, 16, 18, 20, 22, 24];
        let ex_targets = vec![
            IGNORE_INDEX,
            IGNORE_INDEX,
            IGNORE_INDEX,
            10,
            12,
            14,
            16,
            18,
            20,
            22,
            24,
            EOS_ID,
        ];
        let sft_ds = SftDataset {
            examples: vec![
                SftExample { tokens: ex_tokens.clone(), targets: ex_targets.clone() },
                SftExample { tokens: ex_tokens.clone(), targets: ex_targets.clone() },
            ],
        };
        let seq_len = ex_tokens.len();

        // 1. Full SFT
        let sft_ckpt = dir.join("tiny_sft.hsf");
        let sft_seed = 101u64;
        let init_sft = Transformer::new(cfg.clone(), sft_seed).unwrap();
        let (sft_loss_before, valid_sft) =
            init_sft.forward_loss(&ex_tokens, &ex_targets, 1, seq_len, IGNORE_INDEX);
        assert_eq!(valid_sft, 9);

        let sft_cfg = TrainConfig {
            batch_size: 2,
            seq_len,
            grad_accum_steps: 1,
            steps: 14,
            lr: 1e-2,
            min_lr: 1e-3,
            warmup_steps: 2,
            weight_decay: 0.01,
            grad_clip: 1.0,
            log_every: 14,
            eval_every: 0,
            save_every: 0,
            checkpoint_out: sft_ckpt.clone(),
            seed: sft_seed,
            ..Default::default()
        };
        let sft_model = train_sft(cfg.clone(), sft_cfg, &sft_ds).unwrap();
        let (sft_loss_after, _) =
            sft_model.forward_loss(&ex_tokens, &ex_targets, 1, seq_len, IGNORE_INDEX);
        assert!(
            sft_loss_after < sft_loss_before * 0.5,
            "Expected SFT loss to drop >50%: {sft_loss_before:.4} -> {sft_loss_after:.4}"
        );
        assert!(sft_ckpt.is_file());
        let (_, loaded_step) = helium_core::checkpoint::load_checkpoint(&sft_ckpt, None).unwrap();
        assert_eq!(loaded_step, 14);

        // 2. LoRA adapter fine-tuning + save/load/merge roundtrip
        let lora_ckpt = dir.join("tiny_lora.hsf");
        let lora_adapter_path = dir.join("tiny_adapter.hsflora");
        let lora_seed = 202u64;
        let base_model = Transformer::new(cfg.clone(), lora_seed).unwrap();
        let base_clone = base_model.clone();
        let (lora_loss_before, _) =
            base_model.forward_loss(&ex_tokens, &ex_targets, 1, seq_len, IGNORE_INDEX);

        let lora_cfg = helium_core::lora::LoraConfig {
            rank: 8,
            alpha: 16.0,
        };
        let lora_tcfg = TrainConfig {
            batch_size: 2,
            seq_len,
            grad_accum_steps: 1,
            steps: 25,
            lr: 3e-2,
            min_lr: 3e-3,
            warmup_steps: 2,
            log_every: 25,
            eval_every: 0,
            save_every: 0,
            checkpoint_out: lora_ckpt.clone(),
            seed: lora_seed,
            ..Default::default()
        };
        let (merged_model, adapter) =
            train_lora_adapter(base_model, lora_cfg, lora_tcfg, &sft_ds).unwrap();
        let (lora_loss_after, _) =
            merged_model.forward_loss(&ex_tokens, &ex_targets, 1, seq_len, IGNORE_INDEX);
        assert!(
            lora_loss_after < lora_loss_before - 0.3,
            "Expected LoRA loss to drop significantly: {lora_loss_before:.4} -> {lora_loss_after:.4}"
        );

        // Save/load adapter and verify identical merge into a fresh base model
        adapter.save(&lora_adapter_path).unwrap();
        let reloaded_adapter = helium_core::lora::LoraAdapter::load(&lora_adapter_path).unwrap();
        assert_eq!(reloaded_adapter.config.rank, 8);
        assert!((reloaded_adapter.config.alpha - 16.0).abs() < 1e-6);
        assert_eq!(reloaded_adapter.layers.len(), cfg.n_layers);
        for (a, b) in adapter.layers.iter().zip(reloaded_adapter.layers.iter()) {
            assert_eq!(a.wq.a.data, b.wq.a.data);
            assert_eq!(a.wq.b.data, b.wq.b.data);
            assert_eq!(a.wv.a.data, b.wv.a.data);
            assert_eq!(a.wv.b.data, b.wv.b.data);
            assert_eq!(a.wo.a.data, b.wo.a.data);
            assert_eq!(a.wo.b.data, b.wo.b.data);
        }
        let mut remerged = base_clone;
        reloaded_adapter.merge_into(&mut remerged);
        let (remerged_loss, _) =
            remerged.forward_loss(&ex_tokens, &ex_targets, 1, seq_len, IGNORE_INDEX);
        assert!(
            (remerged_loss - lora_loss_after).abs() < 1e-4,
            "Remerged LoRA loss mismatch: {remerged_loss} vs {lora_loss_after}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_dpo_e2e_margin_increases() {
        let dir = std::env::temp_dir().join(format!(
            "helium_dpo_e2e_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dpo_ckpt = dir.join("tiny_dpo.hsf");

        let tok = helium_tokenizer::Tokenizer::Helium(helium_tokenizer::BpeTokenizer::byte_level());
        let cfg = tiny_e2e_model_cfg(tok.vocab_size());

        // Empty pairs must return an error.
        let err_model = Transformer::new(cfg.clone(), 11).unwrap();
        assert!(train_dpo(err_model, &tok, &[], 2.0, 2, 1e-3, &dpo_ckpt).is_err());

        let pairs = vec![
            ("Q: 2+2=".to_string(), " 4!".to_string(), " 9?".to_string()),
            ("Q: ok?".to_string(), " yes".to_string(), " no!".to_string()),
        ];

        let eval_margin = |m: &Transformer| -> f32 {
            let mut total_margin = 0.0f32;
            for (prompt, chosen, rejected) in &pairs {
                let p_ids = tok.encode(prompt);
                let mut c_ids = p_ids.clone();
                c_ids.extend(tok.encode(chosen));
                let mut r_ids = p_ids.clone();
                r_ids.extend(tok.encode(rejected));

                let c_len = (c_ids.len() - 1).min(m.config.max_seq_len);
                let r_len = (r_ids.len() - 1).min(m.config.max_seq_len);
                let mut c_tgt = vec![IGNORE_INDEX; c_len];
                for t in p_ids.len().saturating_sub(1)..c_len {
                    c_tgt[t] = c_ids[t + 1];
                }
                let mut r_tgt = vec![IGNORE_INDEX; r_len];
                for t in p_ids.len().saturating_sub(1)..r_len {
                    r_tgt[t] = r_ids[t + 1];
                }
                let (loss_c, _) = m.forward_loss(&c_ids[..c_len], &c_tgt, 1, c_len, IGNORE_INDEX);
                let (loss_r, _) = m.forward_loss(&r_ids[..r_len], &r_tgt, 1, r_len, IGNORE_INDEX);
                // Positive margin means lower NLL (higher probability) for chosen than rejected.
                total_margin += loss_r - loss_c;
            }
            total_margin / pairs.len() as f32
        };

        let base_model = Transformer::new(cfg, 303).unwrap();
        let margin_before = eval_margin(&base_model);

        let aligned = train_dpo(base_model, &tok, &pairs, 2.0, 20, 1e-2, &dpo_ckpt).unwrap();
        let margin_after = eval_margin(&aligned);

        assert!(
            margin_after > margin_before + 0.5 && margin_after > 0.0,
            "Expected DPO preference margin (loss_r - loss_c) to increase: {margin_before:.4} -> {margin_after:.4}"
        );
        assert!(dpo_ckpt.is_file(), "DPO checkpoint not written");
        let (_, step) = helium_core::checkpoint::load_checkpoint(&dpo_ckpt, None).unwrap();
        assert_eq!(step, 20);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_pretrain_muon_doc_mask_and_cursor_resume() {
        let dir = std::env::temp_dir().join(format!(
            "helium_muon_cursor_resume_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let shard_dir = dir.join("shards");
        std::fs::create_dir_all(&shard_dir).unwrap();

        // Create two domain shards with EOS boundaries separating packed repeating documents
        let mut toks_a = Vec::new();
        let mut toks_b = Vec::new();
        for _ in 0..400 {
            toks_a.extend_from_slice(&[3, 5, 7, 9, 11, EOS_ID]);
            toks_b.extend_from_slice(&[13, 15, 17, 19, 21, EOS_ID]);
        }
        TokenDataset { tokens: toks_a }
            .save_bin(&shard_dir.join("code.bin"))
            .unwrap();
        TokenDataset { tokens: toks_b }
            .save_bin(&shard_dir.join("math.bin"))
            .unwrap();

        let ds = ShardedMmapDataset::open_dir(&shard_dir).unwrap();
        let cfg = tiny_e2e_model_cfg(64);
        let ckpt = dir.join("muon_run.hsf");
        let cursor_path = ckpt.with_extension("cursor.json");

        // Phase 1: train 5 steps with Muon + doc_mask
        let tcfg1 = TrainConfig {
            batch_size: 2,
            seq_len: 12,
            grad_accum_steps: 1,
            steps: 5,
            lr: 5e-3,
            min_lr: 5e-4,
            warmup_steps: 1,
            weight_decay: 0.01,
            grad_clip: 1.0,
            log_every: 5,
            eval_every: 5,
            eval_batches: 1,
            save_every: 0,
            checkpoint_out: ckpt.clone(),
            resume_from: None,
            grad_checkpoint: false,
            seed: 42,
            schedule: LrSchedule::Cosine,
            devices: vec![0],
            optimizer: OptimizerKind::Muon,
            muon_lr: 0.04,
            muon_momentum: 0.95,
            doc_mask: true,
            eos_id: EOS_ID,
            zero_stage: 0,
            z_loss: 0.0,
            spike_mult: 0.0,
            ema_decay: 0.0,
            fp8: false,
        };
        let _m1 = train_pretrain(cfg.clone(), tcfg1.clone(), &ds).unwrap();
        assert!(ckpt.is_file(), "Checkpoint not written");
        assert!(cursor_path.is_file(), "Cursor JSON not written alongside checkpoint");
        let cur1 = DatasetCursor::load(&cursor_path).unwrap();
        assert_eq!(cur1.step, 5);
        assert_eq!(cur1.shard_offsets.len(), 2);

        // Phase 2: resume from step 5 to step 10 on a fresh ShardedMmapDataset (uses cursor restore)
        let ds2 = ShardedMmapDataset::open_dir(&shard_dir).unwrap();
        let mut tcfg2 = tcfg1;
        tcfg2.steps = 10;
        tcfg2.resume_from = Some(ckpt.clone());
        let _m2 = train_pretrain(cfg, tcfg2, &ds2).unwrap();
        let cur2 = DatasetCursor::load(&cursor_path).unwrap();
        assert_eq!(cur2.step, 10);
        let total_off1: usize = cur1.shard_offsets.iter().sum();
        let total_off2: usize = cur2.shard_offsets.iter().sum();
        assert!(
            total_off2 > total_off1,
            "Cursor offsets should advance after resume: {total_off1} -> {total_off2}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
