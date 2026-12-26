use super::*;
use crate::gpu::HostBackend;

    fn tiny_v3_cfg() -> DeepSeekV3Config {
        DeepSeekV3Config {
            model_type: "deepseek_v3".into(),
            vocab_size: 128,
            hidden_size: 64,
            num_hidden_layers: 2,
            intermediate_size: 64,
            moe_intermediate_size: 64,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            q_lora_rank: Some(64),
            kv_lora_rank: 64,
            qk_nope_head_dim: 16,
            qk_rope_head_dim: 8,
            v_head_dim: 16,
            n_routed_experts: 4,
            n_shared_experts: 1,
            num_experts_per_tok: 2,
            first_k_dense_replace: 1,
            routed_scaling_factor: 2.5,
            n_group: 2,
            topk_group: 1,
            scoring_func: ScoringFunc::Sigmoid,
            norm_topk_prob: true,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_yarn_factor: 1.0,
            rope_orig_max_pos: 0,
            rope_beta_fast: 32.0,
            rope_beta_slow: 1.0,
            rope_mscale: 1.0,
            rope_mscale_all_dim: 0.0,
            max_position_embeddings: 512,
            tie_word_embeddings: false,
            index_head_dim: 0,
            index_n_heads: 0,
            index_topk: 0,
        }
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt() + 1e-12)) as f32
    }

    #[test]
    fn deepseek_v3_hsfq_nf4_and_mxfp4_parity_and_qlora_sft() {
        let cfg = tiny_v3_cfg();
        let fp32 = DeepSeekV3Model::random_tiny(cfg, 11);
        let dir = std::env::temp_dir().join(format!("helium_dsv3_gpu_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        fp32.save_hf_dir(&dir, Dtype::F32).unwrap();

        let tokens = [3u32, 9, 14, 2, 7];
        let targets = [9i32, 14, 2, 7, 11];
        let ref_logits = fp32.forward(&tokens, None);

        for fmt in [LinearFormat::Nf4, LinearFormat::MxFp4] {
            let hsfq = dir.join(format!("v3_{}.hsfq", fmt.name()));
            let bytes = convert_deepseek_v3_to_hsfq(&dir, &hsfq, fmt).unwrap();
            assert!(bytes > 0);
            let info = inspect_deepseek_hsfq(&hsfq).unwrap();
            assert_eq!(info.linear_format, fmt);
            assert_eq!(detect_hsfq_model_type(&hsfq).as_deref(), Some("deepseek_v3"));

            let mut runner = DeepSeekV3BackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
            assert!(runner.quantized_linear_count() > 10, "V3 {} should have device-quantized linears", fmt.name());
            let q_logits = runner.forward(&tokens).unwrap();
            let sim = cosine_sim(&ref_logits, &q_logits);
            assert!(sim > 0.90, "V3 {} cosine sim too low: {sim}", fmt.name());

            // Cached decode parity
            let mut cache = MlaKvCache::new(&runner.cfg);
            let mut c_out = runner.forward_with_cache(&tokens[..3], &mut cache).unwrap();
            c_out.extend_from_slice(&runner.forward_with_cache(&tokens[3..], &mut cache).unwrap());
            let max_err = c_out.iter().zip(q_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "V3 {} cache parity err {max_err}", fmt.name());

            // QLoRA SFT loss decreases
            runner.init_lora(4, 8.0, 21);
            let loss0 = runner.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            let mut last_loss = loss0;
            for _ in 0..5 {
                last_loss = runner.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            }
            assert!(last_loss < loss0, "V3 {} QLoRA loss did not decrease: {loss0} -> {last_loss}", fmt.name());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v4_hsfq_nf4_and_mxfp4_parity_and_qlora_sft() {
        let mut cfg = DeepSeekV4Config::tiny_fixture();
        // Make moe_intermediate_size=64 so both NF4 (64) and MXFP4 (32) quantize experts on device
        cfg.moe_intermediate_size = 64;
        let fp32 = DeepSeekV4Model::init_random(cfg, 33);
        let dir = std::env::temp_dir().join(format!("helium_dsv4_gpu_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        fp32.save_hf_dir(&dir, Dtype::F32).unwrap();

        let tokens = [4u32, 12, 8, 19, 5];
        let targets = [12i32, 8, 19, 5, 22];
        let ref_logits = fp32.forward(&tokens, None);

        for fmt in [LinearFormat::Nf4, LinearFormat::MxFp4] {
            let hsfq = dir.join(format!("v4_{}.hsfq", fmt.name()));
            let bytes = convert_deepseek_v4_to_hsfq(&dir, &hsfq, fmt).unwrap();
            assert!(bytes > 0);
            let info = inspect_deepseek_hsfq(&hsfq).unwrap();
            assert_eq!(info.linear_format, fmt);
            assert_eq!(detect_hsfq_model_type(&hsfq).as_deref(), Some("deepseek_v4"));

            let mut runner = DeepSeekV4BackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
            assert!(runner.quantized_linear_count() > 0, "V4 {} should have device-quantized linears", fmt.name());
            let q_logits = runner.forward(&tokens).unwrap();
            let sim = cosine_sim(&ref_logits, &q_logits);
            assert!(sim > 0.88, "V4 {} cosine sim too low: {sim}", fmt.name());

            // Cached decode parity
            let mut cache = CsaKvCache::new(&runner.cfg);
            let mut c_out = runner.forward_with_cache(&tokens[..3], &mut cache).unwrap();
            c_out.extend_from_slice(&runner.forward_with_cache(&tokens[3..], &mut cache).unwrap());
            let max_err = c_out.iter().zip(q_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "V4 {} cache parity err {max_err}", fmt.name());

            // QLoRA SFT loss decreases
            runner.init_lora(4, 8.0, 44);
            let loss0 = runner.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            let mut last_loss = loss0;
            for _ in 0..5 {
                last_loss = runner.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            }
            assert!(last_loss < loss0, "V4 {} QLoRA loss did not decrease: {loss0} -> {last_loss}", fmt.name());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v3_gpipe_2stage_matches_single_device_fwd_bwd_and_sft() {
        let cfg = tiny_v3_cfg();
        let fp32 = DeepSeekV3Model::random_tiny(cfg, 19);
        let dir = std::env::temp_dir().join(format!("helium_dsv3_gpipe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        fp32.save_hf_dir(&dir, Dtype::F32).unwrap();

        let hsfq = dir.join("v3_nf4.hsfq");
        convert_deepseek_v3_to_hsfq(&dir, &hsfq, LinearFormat::Nf4).unwrap();

        let mut single = DeepSeekV3BackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
        let mut pipe = DeepSeekV3PipeRunner::from_hsfq_sharded(
            &hsfq,
            vec![HostBackend::new(1), HostBackend::new(1)],
            0,
            0.0,
        )
        .unwrap();
        assert_eq!(pipe.stage_ranges(), vec![0..1, 1..2]);
        assert_eq!(pipe.quantized_linear_count(), single.quantized_linear_count());

        let tokens = [3u32, 9, 14, 2, 7];
        let targets = [-100i32, 14, 2, 7, 11];

        // Forward logits & logprobs parity
        let (l_single, lp_single) = single.forward_logits_and_logprobs(&tokens, &targets).unwrap();
        let (l_pipe, lp_pipe) = pipe.forward_logits_and_logprobs(&tokens, &targets).unwrap();
        let max_fwd_diff = l_single
            .iter()
            .zip(l_pipe.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_fwd_diff < 1e-4, "V3 GPipe forward max_diff {max_fwd_diff}");
        let max_lp_diff = lp_single
            .iter()
            .zip(lp_pipe.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_lp_diff < 1e-4, "V3 GPipe logprobs max_diff {max_lp_diff}");

        // SFT parity + loss decrease
        single.init_lora(4, 8.0, 77);
        pipe.init_lora(4, 8.0, 77);
        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 0..6 {
            let ls = single.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            let lp = pipe.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            assert!((ls - lp).abs() < 1e-4, "V3 GPipe SFT step {step} loss mismatch: {ls} vs {lp}");
            if step == 0 {
                first_loss = lp;
            }
            last_loss = lp;
        }
        assert!(last_loss < first_loss, "V3 GPipe SFT loss did not decrease: {first_loss} -> {last_loss}");

        // Post-SFT forward logits parity
        let l_single_after = single.forward(&tokens).unwrap();
        let l_pipe_after = pipe.forward(&tokens).unwrap();
        let max_after_diff = l_single_after
            .iter()
            .zip(l_pipe_after.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_after_diff < 1e-4, "V3 GPipe post-SFT max_diff {max_after_diff}");

        // Save/load LoRA round-trip parity
        let lora_path = dir.join("v3_lora.safetensors");
        pipe.save_lora(&lora_path).unwrap();
        let mut pipe2 = DeepSeekV3PipeRunner::from_hsfq_sharded(
            &hsfq,
            vec![HostBackend::new(1), HostBackend::new(1)],
            0,
            0.0,
        )
        .unwrap();
        pipe2.load_lora(&lora_path).unwrap();
        let l_reloaded = pipe2.forward(&tokens).unwrap();
        let max_reload_diff = l_pipe_after
            .iter()
            .zip(l_reloaded.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_reload_diff < 1e-5, "V3 LoRA reload max_diff {max_reload_diff}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v4_gpipe_2stage_matches_single_device_fwd_bwd_dpo_and_grpo() {
        let mut cfg = DeepSeekV4Config::tiny_fixture();
        cfg.moe_intermediate_size = 64;
        let fp32 = DeepSeekV4Model::init_random(cfg, 51);
        let dir = std::env::temp_dir().join(format!("helium_dsv4_gpipe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        fp32.save_hf_dir(&dir, Dtype::F32).unwrap();

        let hsfq = dir.join("v4_mxfp4.hsfq");
        convert_deepseek_v4_to_hsfq(&dir, &hsfq, LinearFormat::MxFp4).unwrap();

        let mut single = DeepSeekV4BackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
        let mut pipe = DeepSeekV4PipeRunner::from_hsfq_sharded(
            &hsfq,
            vec![HostBackend::new(1), HostBackend::new(1)],
            0,
            0.0,
        )
        .unwrap();
        assert_eq!(pipe.stage_ranges().len(), 2);
        assert_eq!(pipe.stage_ranges()[0].end, pipe.stage_ranges()[1].start);
        assert_eq!(pipe.stage_ranges()[1].end, single.cfg.num_hidden_layers);
        assert_eq!(pipe.quantized_linear_count(), single.quantized_linear_count());

        let tokens = [4u32, 12, 8, 19, 5];
        let targets = [-100i32, -100, 19, 5, 22];

        // 1. Forward logits parity (mHC streams across stage boundary)
        let l_single = single.forward(&tokens).unwrap();
        let l_pipe = pipe.forward(&tokens).unwrap();
        let max_fwd_diff = l_single
            .iter()
            .zip(l_pipe.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_fwd_diff < 1e-4, "V4 GPipe forward max_diff {max_fwd_diff}");

        // 2. SFT parity + loss drop
        single.init_lora(4, 8.0, 88);
        pipe.init_lora(4, 8.0, 88);
        let mut sft0 = 0.0f32;
        let mut sft_last = 0.0f32;
        for step in 0..5 {
            let ls = single.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            let lp = pipe.sft_step(&tokens, &targets, 2e-2, 0.0).unwrap();
            assert!((ls - lp).abs() < 1e-4, "V4 GPipe SFT step {step} mismatch: {ls} vs {lp}");
            if step == 0 {
                sft0 = lp;
            }
            sft_last = lp;
        }
        assert!(sft_last < sft0, "V4 GPipe SFT loss did not drop: {sft0} -> {sft_last}");

        let sft_diff = single
            .forward(&tokens)
            .unwrap()
            .iter()
            .zip(pipe.forward(&tokens).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(sft_diff < 1e-4, "V4 GPipe post-SFT logits max_diff {sft_diff}");

        // 3. DPO parity + margin increase
        single.init_lora(4, 8.0, 99);
        pipe.init_lora(4, 8.0, 99);
        let c_toks = [4u32, 12, 8, 19, 5];
        let c_tgs = [-100i32, -100, 19, 5, 22];
        let r_toks = [4u32, 12, 8, 3, 7];
        let r_tgs = [-100i32, -100, 3, 7, 15];
        let ref_c: f64 = single
            .forward_logits_and_logprobs(&c_toks, &c_tgs)
            .unwrap()
            .1
            .iter()
            .map(|&x| x as f64)
            .sum();
        let ref_r: f64 = single
            .forward_logits_and_logprobs(&r_toks, &r_tgs)
            .unwrap()
            .1
            .iter()
            .map(|&x| x as f64)
            .sum();

        let mut margin0 = 0.0f64;
        let mut margin_last = 0.0f64;
        for step in 0..6 {
            let ds = single
                .dpo_step(&c_toks, &c_tgs, &r_toks, &r_tgs, ref_c, ref_r, 0.2, 0.0, 2e-2, 0.0)
                .unwrap();
            let dp = pipe
                .dpo_step(&c_toks, &c_tgs, &r_toks, &r_tgs, ref_c, ref_r, 0.2, 0.0, 2e-2, 0.0)
                .unwrap();
            assert!(
                (ds.loss - dp.loss).abs() < 1e-4 && (ds.margin - dp.margin).abs() < 1e-4,
                "V4 GPipe DPO step {step} mismatch: {ds:?} vs {dp:?}"
            );
            if step == 0 {
                margin0 = dp.margin;
            }
            margin_last = dp.margin;
        }
        assert!(margin0.abs() < 1e-3, "initial DPO margin should be ~0, got {margin0}");
        assert!(margin_last > 0.05, "V4 GPipe DPO margin did not increase: {margin0} -> {margin_last}");

        let dpo_diff = single
            .forward(&c_toks)
            .unwrap()
            .iter()
            .zip(pipe.forward(&c_toks).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(dpo_diff < 1e-4, "V4 GPipe post-DPO logits max_diff {dpo_diff}");

        // 4. GRPO parity (with -100 prompt masking + KL penalty)
        single.init_lora(4, 8.0, 105);
        pipe.init_lora(4, 8.0, 105);
        let (_, ref_lp_c) = single.forward_logits_and_logprobs(&c_toks, &c_tgs).unwrap();
        let (_, ref_lp_r) = single.forward_logits_and_logprobs(&r_toks, &r_tgs).unwrap();
        let samples = [
            DeepSeekGrpoSample {
                tokens: &c_toks,
                targets: &c_tgs,
                advantage: 1.0,
                old_logprobs: Some(&ref_lp_c),
                ref_logprobs: Some(&ref_lp_c),
            },
            DeepSeekGrpoSample {
                tokens: &r_toks,
                targets: &r_tgs,
                advantage: -1.0,
                old_logprobs: Some(&ref_lp_r),
                ref_logprobs: Some(&ref_lp_r),
            },
        ];
        for step in 0..3 {
            let gs = single.grpo_step(&samples, 0.2, 0.2, 0.02, false, 2e-2, 0.0).unwrap();
            let gp = pipe.grpo_step(&samples, 0.2, 0.2, 0.02, false, 2e-2, 0.0).unwrap();
            assert!(
                (gs.loss - gp.loss).abs() < 1e-4 && (gs.kl_mean - gp.kl_mean).abs() < 1e-4,
                "V4 GPipe GRPO step {step} mismatch: {gs:?} vs {gp:?}"
            );
            assert_eq!(gs.tokens, 6);
            assert_eq!(gp.tokens, 6);
        }
        let grpo_diff = single
            .forward(&c_toks)
            .unwrap()
            .iter()
            .zip(pipe.forward(&c_toks).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(grpo_diff < 1e-4, "V4 GPipe post-GRPO logits max_diff {grpo_diff}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v3_and_v4_backend_ops_match_fp32_cpu_ref_below_1e4() {
        let dir = std::env::temp_dir().join(format!("helium_ds_be_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        // 1. DeepSeek-V3 FP32 parity (single-device + 2-stage GPipe vs DeepSeekV3Model)
        let v3_dir = dir.join("v3");
        let v3_cfg = tiny_v3_cfg();
        let v3_ref = DeepSeekV3Model::random_tiny(v3_cfg, 101);
        v3_ref.save_hf_dir(&v3_dir, Dtype::F32).unwrap();

        let v3_tokens = [3u32, 9, 14, 2, 7, 11];
        let v3_ref_logits = v3_ref.forward(&v3_tokens, None);
        let mut v3_single = DeepSeekV3BackendRunner::load_hf_dir(HostBackend::new(1), &v3_dir, LinearFormat::F32).unwrap();
        let mut v3_pipe = DeepSeekV3PipeRunner::from_hf_dir_sharded(
            &v3_dir,
            LinearFormat::F32,
            vec![HostBackend::new(1), HostBackend::new(1)],
            0,
            0.0,
        )
        .unwrap();
        let v3_s_logits = v3_single.forward(&v3_tokens).unwrap();
        let v3_p_logits = v3_pipe.forward(&v3_tokens).unwrap();
        let v3_s_err = v3_ref_logits
            .iter()
            .zip(v3_s_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let v3_p_err = v3_ref_logits
            .iter()
            .zip(v3_p_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(v3_s_err < 1e-4, "V3 single-device vs FP32 CPU ref max_err {v3_s_err}");
        assert!(v3_p_err < 1e-4, "V3 2-stage GPipe vs FP32 CPU ref max_err {v3_p_err}");

        // 2. DeepSeek-V4 FP32 parity (mHC Sinkhorn, hash + sqrtsoftplus routing, sparse CSA index_topk=3 < seq=6)
        let v4_dir = dir.join("v4");
        let mut v4_cfg = DeepSeekV4Config::tiny_fixture();
        v4_cfg.index_topk = 3; // force sparse Lightning Indexer path (seq=6 > 3)
        v4_cfg.num_hash_layers = 1; // exercise both tid2eid hash routing (layer 0) and sqrtsoftplus routing (layer 1)
        let v4_ref = DeepSeekV4Model::init_random(v4_cfg, 202);
        v4_ref.save_hf_dir(&v4_dir, Dtype::F32).unwrap();

        let v4_tokens = [4u32, 12, 8, 19, 5, 15];
        let v4_ref_logits = v4_ref.forward(&v4_tokens, None);
        let mut v4_single = DeepSeekV4BackendRunner::load_hf_dir(HostBackend::new(1), &v4_dir, LinearFormat::F32).unwrap();
        let mut v4_pipe = DeepSeekV4PipeRunner::from_hf_dir_sharded(
            &v4_dir,
            LinearFormat::F32,
            vec![HostBackend::new(1), HostBackend::new(1)],
            0,
            0.0,
        )
        .unwrap();
        let v4_s_logits = v4_single.forward(&v4_tokens).unwrap();
        let v4_p_logits = v4_pipe.forward(&v4_tokens).unwrap();
        let v4_s_err = v4_ref_logits
            .iter()
            .zip(v4_s_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let v4_p_err = v4_ref_logits
            .iter()
            .zip(v4_p_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(v4_s_err < 1e-4, "V4 single-device vs FP32 CPU ref max_err {v4_s_err}");
        assert!(v4_p_err < 1e-4, "V4 2-stage GPipe vs FP32 CPU ref max_err {v4_p_err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v3_and_v4_prefix_cache_multiturn_bit_exact_parity() {
        let dir = std::env::temp_dir().join(format!("helium_ds_prefix_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let greedy = SamplerConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
        };

        // 1. DeepSeek-V3 multi-turn + sibling-branch + exact-repeat prefix cache parity
        let v3_dir = dir.join("v3");
        let v3_cfg = tiny_v3_cfg();
        let v3_ref = DeepSeekV3Model::random_tiny(v3_cfg, 303);
        v3_ref.save_hf_dir(&v3_dir, Dtype::F32).unwrap();
        let mut v3 = DeepSeekV3BackendRunner::load_hf_dir(HostBackend::new(1), &v3_dir, LinearFormat::F32).unwrap();
        v3.set_prefix_cache_mb(32);

        let turn1 = vec![2u32, 5, 9, 13];
        let mut t1_cold_logits = Vec::new();
        let t1_cold = v3
            .generate_with_sampler(&turn1, 4, &greedy, 7, &[], Some(&mut |l| t1_cold_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        let mut t1_cached_logits = Vec::new();
        let t1_cached = v3
            .generate_with_prefix_cache(&turn1, 4, &greedy, 7, &[], Some(&mut |l| t1_cached_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(t1_cold, t1_cached);
        assert_eq!(t1_cold_logits, t1_cached_logits);
        let st1 = v3.prefix_cache_stats();
        assert_eq!(st1.misses, 1);
        assert_eq!(st1.hits, 0);

        // Turn 2: multi-turn continuation (turn1 + turn1's generated tokens + new user suffix)
        let mut turn2 = turn1.clone();
        turn2.extend_from_slice(&t1_cached);
        turn2.extend_from_slice(&[4, 8]);
        let mut t2_cold_logits = Vec::new();
        let t2_cold = v3
            .generate_with_sampler(&turn2, 3, &greedy, 11, &[], Some(&mut |l| t2_cold_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        let mut t2_cached_logits = Vec::new();
        let t2_cached = v3
            .generate_with_prefix_cache(&turn2, 3, &greedy, 11, &[], Some(&mut |l| t2_cached_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(t2_cold, t2_cached, "V3 multi-turn tokens mismatch");
        let v3_t2_diff = t2_cold_logits
            .iter()
            .zip(t2_cached_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(v3_t2_diff < 1e-5, "V3 multi-turn logits diff {v3_t2_diff}");
        let st2 = v3.prefix_cache_stats();
        assert_eq!(st2.hits, 1);
        assert!(st2.saved_prefill_tokens >= turn1.len() as u64, "expected saved_prefill_tokens >= {}, got {}", turn1.len(), st2.saved_prefill_tokens);

        // Turn 3: exact repeat of turn1 -> hits cached prompt with exact logits (0 prefill tokens)
        let mut t3_cached_logits = Vec::new();
        let t3_cached = v3
            .generate_with_prefix_cache(&turn1, 4, &greedy, 7, &[], Some(&mut |l| t3_cached_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(t1_cold, t3_cached);
        assert_eq!(t1_cold_logits, t3_cached_logits);
        let st3 = v3.prefix_cache_stats();
        assert_eq!(st3.hits, 2);
        assert!(st3.saved_prefill_tokens >= st2.saved_prefill_tokens + turn1.len() as u64);

        // 2. DeepSeek-V4 multi-turn prefix cache parity (CSA + mHC + hash/sqrtsoftplus routing)
        let v4_dir = dir.join("v4");
        let mut v4_cfg = DeepSeekV4Config::tiny_fixture();
        v4_cfg.num_hash_layers = 1;
        let v4_ref = DeepSeekV4Model::init_random(v4_cfg, 404);
        v4_ref.save_hf_dir(&v4_dir, Dtype::F32).unwrap();
        let mut v4 = DeepSeekV4BackendRunner::load_hf_dir(HostBackend::new(1), &v4_dir, LinearFormat::F32).unwrap();
        v4.set_prefix_cache_mb(32);

        let v4_t1 = vec![3u32, 7, 11, 15];
        let mut v4_t1_cold_logits = Vec::new();
        let v4_t1_cold = v4
            .generate_with_sampler(&v4_t1, 4, &greedy, 19, &[], Some(&mut |l| v4_t1_cold_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        let mut v4_t1_cached_logits = Vec::new();
        let v4_t1_cached = v4
            .generate_with_prefix_cache(&v4_t1, 4, &greedy, 19, &[], Some(&mut |l| v4_t1_cached_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(v4_t1_cold, v4_t1_cached);
        assert_eq!(v4_t1_cold_logits, v4_t1_cached_logits);

        // Multi-turn continuation on V4
        let mut v4_t2 = v4_t1.clone();
        v4_t2.extend_from_slice(&v4_t1_cached);
        v4_t2.extend_from_slice(&[6, 10]);
        let mut v4_t2_cold_logits = Vec::new();
        let v4_t2_cold = v4
            .generate_with_sampler(&v4_t2, 3, &greedy, 23, &[], Some(&mut |l| v4_t2_cold_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        let mut v4_t2_cached_logits = Vec::new();
        let v4_t2_cached = v4
            .generate_with_prefix_cache(&v4_t2, 3, &greedy, 23, &[], Some(&mut |l| v4_t2_cached_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(v4_t2_cold, v4_t2_cached, "V4 multi-turn tokens mismatch");
        let v4_t2_diff = v4_t2_cold_logits
            .iter()
            .zip(v4_t2_cached_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(v4_t2_diff < 1e-5, "V4 multi-turn logits diff {v4_t2_diff}");
        let v4_st = v4.prefix_cache_stats();
        assert!(v4_st.hits >= 1);
        assert!(v4_st.saved_prefill_tokens >= v4_t1.len() as u64);

        // 3. Direct LRU eviction test on DeepSeekPrefixCache
        let mut lru = DeepSeekPrefixCache::new(2, 1024 * 1024);
        let mk_v3 = |len: usize| {
            let mut c = MlaKvCache::new(&tiny_v3_cfg());
            let d = c.entry_dim();
            for l in &mut c.layers {
                l.resize(len * d, 0.0);
            }
            c.seq_len = len;
            DeepSeekPrefixState::V3(c)
        };
        lru.insert(vec![1, 2], mk_v3(2), vec![0.0; 4]);
        lru.insert(vec![3, 4], mk_v3(2), vec![0.0; 4]);
        // Touch [1, 2] so [3, 4] becomes LRU
        assert!(lru.longest_prefix_match(&[1, 2, 9]).is_some());
        // Insert [5, 6] -> must evict [3, 4], keeping [1, 2] and [5, 6]
        lru.insert(vec![5, 6], mk_v3(2), vec![0.0; 4]);
        assert_eq!(lru.stats().entries, 2);
        assert!(lru.longest_prefix_match(&[3, 4, 9]).is_none());
        assert!(lru.longest_prefix_match(&[1, 2, 9]).is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v3_and_v4_multi_lora_hot_swap_and_prefix_cache_isolation() {
        let dir = std::env::temp_dir().join(format!("helium_ds_multi_lora_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let greedy = SamplerConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
        };

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let l2_norm = |v: &[f32]| -> f32 {
            v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32
        };

        // 1. DeepSeek-V3 single-device + 2-stage GPipe Multi-LoRA hot-swap, prefix cache isolation, & forward_hidden_pooled
        let v3_dir = dir.join("v3_hf");
        let v3_cfg = tiny_v3_cfg();
        let v3_ref = DeepSeekV3Model::random_tiny(v3_cfg.clone(), 505);
        v3_ref.save_hf_dir(&v3_dir, Dtype::F32).unwrap();
        let v3_a_path = dir.join("v3_a.safetensors");
        let v3_b_path = dir.join("v3_b.safetensors");
        {
            let make_v3_lora = |seed: u64, scale: f32, out: &Path| {
                let mut rng = Rng::new(seed);
                let mut set = DeepSeekLoraSet::init(&v3_cfg, 4, 8.0, &mut rng);
                for l in &mut set.layers {
                    for opt in [&mut l.q_a, &mut l.q_b, &mut l.q_proj, &mut l.kv_a, &mut l.kv_b, &mut l.o_proj] {
                        if let Some(ad) = opt.as_mut() {
                            for x in &mut ad.b {
                                *x = (rng.next_f32() * 2.0 - 1.0) * scale;
                            }
                        }
                    }
                }
                save_v3_lora_file(out, &v3_cfg, set.r, set.alpha, &set.layers).unwrap();
            };
            make_v3_lora(111, 0.4, &v3_a_path);
            make_v3_lora(222, 0.4, &v3_b_path);
        }

        let mut v3 = DeepSeekV3BackendRunner::load_hf_dir(HostBackend::new(1), &v3_dir, LinearFormat::F32).unwrap();
        v3.set_prefix_cache_mb(32);
        let v3_id_a = v3.register_lora_adapter("a", &v3_a_path).unwrap();
        let v3_id_b = v3.register_lora_adapter("b", &v3_b_path).unwrap();
        assert_ne!(v3_id_a, 0);
        assert_ne!(v3_id_b, 0);
        assert_ne!(v3_id_a, v3_id_b);
        assert_eq!(v3.registered_adapters(), vec!["a".to_string(), "b".to_string()]);

        let prompt_v3 = vec![2u32, 5, 9, 13];
        // Base (None)
        assert_eq!(v3.select_lora_adapter(None).unwrap(), 0);
        assert_eq!(v3.active_adapter_id(), 0);
        let mut v3_base_logits = Vec::new();
        let v3_base_toks = v3
            .generate_with_prefix_cache(&prompt_v3, 3, &greedy, 7, &[], Some(&mut |l| v3_base_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        // Adapter "a"
        assert_eq!(v3.select_lora_adapter(Some("a")).unwrap(), v3_id_a);
        assert_eq!(v3.active_adapter_id(), v3_id_a);
        let mut v3_a_logits_1 = Vec::new();
        let v3_a_toks_1 = v3
            .generate_with_prefix_cache(&prompt_v3, 3, &greedy, 7, &[], Some(&mut |l| v3_a_logits_1.extend_from_slice(l)), |_| {})
            .unwrap();
        // Adapter "b"
        assert_eq!(v3.select_lora_adapter(Some("b")).unwrap(), v3_id_b);
        let mut v3_b_logits = Vec::new();
        let _v3_b_toks = v3
            .generate_with_prefix_cache(&prompt_v3, 3, &greedy, 7, &[], Some(&mut |l| v3_b_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        // Back to "a" -> prefix cache HIT for adapter "a", bit-exact repeatability, zero leakage from "b"
        let hits_before_a2 = v3.prefix_cache_stats().hits;
        assert_eq!(v3.select_lora_adapter(Some("a")).unwrap(), v3_id_a);
        let mut v3_a_logits_2 = Vec::new();
        let v3_a_toks_2 = v3
            .generate_with_prefix_cache(&prompt_v3, 3, &greedy, 7, &[], Some(&mut |l| v3_a_logits_2.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(v3_a_toks_1, v3_a_toks_2);
        assert_eq!(v3_a_logits_1, v3_a_logits_2);
        assert!(v3.prefix_cache_stats().hits > hits_before_a2, "returning to adapter 'a' should hit prefix cache");
        assert!(max_diff(&v3_base_logits, &v3_a_logits_1) > 1e-3, "V3 base vs adapter 'a' must differ");
        assert!(max_diff(&v3_base_logits, &v3_b_logits) > 1e-3, "V3 base vs adapter 'b' must differ");
        assert!(max_diff(&v3_a_logits_1, &v3_b_logits) > 1e-3, "V3 adapter 'a' vs 'b' must differ");
        // Back to "base" -> prefix cache HIT for base (adapter_id = 0)
        assert_eq!(v3.select_lora_adapter(Some("base")).unwrap(), 0);
        let mut v3_base_logits_2 = Vec::new();
        let v3_base_toks_2 = v3
            .generate_with_prefix_cache(&prompt_v3, 3, &greedy, 7, &[], Some(&mut |l| v3_base_logits_2.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(v3_base_toks, v3_base_toks_2);
        assert_eq!(v3_base_logits, v3_base_logits_2);

        // V3 forward_hidden_pooled unit-norm check
        let v3_emb = v3.forward_hidden_pooled(&prompt_v3).unwrap();
        assert_eq!(v3_emb.len(), v3_cfg.hidden_size);
        assert!(v3_emb.iter().all(|x| x.is_finite()));
        assert!((l2_norm(&v3_emb) - 1.0).abs() < 1e-5, "V3 pooled embedding not unit norm: {}", l2_norm(&v3_emb));

        // V3 2-stage PipeRunner hot-swap parity with single-device
        let mut v3_pipe = DeepSeekV3PipeRunner::from_hf_dir_sharded(
            &v3_dir,
            LinearFormat::F32,
            vec![HostBackend::new(1), HostBackend::new(1)],
            0,
            0.0,
        )
        .unwrap();
        v3_pipe.register_lora_adapter("a", &v3_a_path).unwrap();
        v3_pipe.register_lora_adapter("b", &v3_b_path).unwrap();
        v3_pipe.select_lora_adapter(Some("a")).unwrap();
        let mut v3_pipe_a_logits = Vec::new();
        v3_pipe
            .generate_with_prefix_cache(&prompt_v3, 3, &greedy, 7, &[], Some(&mut |l| v3_pipe_a_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        assert!(max_diff(&v3_pipe_a_logits, &v3_a_logits_1) < 1e-4, "V3 pipe adapter 'a' diverged from single-device");

        // 2. DeepSeek-V4 single-device + 2-stage GPipe Multi-LoRA hot-swap, prefix cache isolation, & forward_hidden_pooled
        let v4_dir = dir.join("v4_hf");
        let mut v4_cfg = DeepSeekV4Config::tiny_fixture();
        v4_cfg.num_hash_layers = 1;
        let v4_ref = DeepSeekV4Model::init_random(v4_cfg.clone(), 606);
        v4_ref.save_hf_dir(&v4_dir, Dtype::F32).unwrap();
        let v4_hsfq = dir.join("v4.hsfq");
        convert_deepseek_v4_to_hsfq(&v4_dir, &v4_hsfq, LinearFormat::MxFp4).unwrap();

        let v4_a_path = dir.join("v4_a.safetensors");
        let v4_b_path = dir.join("v4_b.safetensors");
        {
            let make_v4_lora = |seed: u64, scale: f32, out: &Path| {
                let mut rng = Rng::new(seed);
                let mut set = DeepSeekV4Lora::init(&v4_cfg, 4, 8.0, &mut rng);
                for l in &mut set.layers {
                    for opt in [&mut l.q_a, &mut l.q_b, &mut l.kv_a, &mut l.o_b] {
                        if let Some(ad) = opt.as_mut() {
                            for x in &mut ad.b {
                                *x = (rng.next_f32() * 2.0 - 1.0) * scale;
                            }
                        }
                    }
                }
                save_v4_lora_file(out, &v4_cfg, set.r, set.alpha, &set.layers).unwrap();
            };
            make_v4_lora(333, 0.45, &v4_a_path);
            make_v4_lora(444, 0.45, &v4_b_path);
        }

        let mut v4 = DeepSeekV4BackendRunner::load_hsfq(HostBackend::new(1), &v4_hsfq).unwrap();
        v4.set_prefix_cache_mb(32);
        let v4_id_a = v4.register_lora_adapter("a", &v4_a_path).unwrap();
        let v4_id_b = v4.register_lora_adapter("b", &v4_b_path).unwrap();
        assert_eq!(v4.registered_adapters(), vec!["a".to_string(), "b".to_string()]);

        let prompt_v4 = vec![3u32, 7, 11, 15];
        assert_eq!(v4.select_lora_adapter(None).unwrap(), 0);
        let mut v4_base_logits = Vec::new();
        let v4_base_toks = v4
            .generate_with_prefix_cache(&prompt_v4, 3, &greedy, 13, &[], Some(&mut |l| v4_base_logits.extend_from_slice(l)), |_| {})
            .unwrap();

        assert_eq!(v4.select_lora_adapter(Some("a")).unwrap(), v4_id_a);
        let mut v4_a_logits_1 = Vec::new();
        let v4_a_toks_1 = v4
            .generate_with_prefix_cache(&prompt_v4, 3, &greedy, 13, &[], Some(&mut |l| v4_a_logits_1.extend_from_slice(l)), |_| {})
            .unwrap();

        assert_eq!(v4.select_lora_adapter(Some("b")).unwrap(), v4_id_b);
        let mut v4_b_logits = Vec::new();
        let _v4_b_toks = v4
            .generate_with_prefix_cache(&prompt_v4, 3, &greedy, 13, &[], Some(&mut |l| v4_b_logits.extend_from_slice(l)), |_| {})
            .unwrap();

        let v4_hits_before_a2 = v4.prefix_cache_stats().hits;
        assert_eq!(v4.select_lora_adapter(Some("a")).unwrap(), v4_id_a);
        let mut v4_a_logits_2 = Vec::new();
        let v4_a_toks_2 = v4
            .generate_with_prefix_cache(&prompt_v4, 3, &greedy, 13, &[], Some(&mut |l| v4_a_logits_2.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(v4_a_toks_1, v4_a_toks_2);
        assert_eq!(v4_a_logits_1, v4_a_logits_2);
        assert!(v4.prefix_cache_stats().hits > v4_hits_before_a2, "V4 returning to adapter 'a' should hit prefix cache");
        assert!(max_diff(&v4_base_logits, &v4_a_logits_1) > 1e-3, "V4 base vs adapter 'a' must differ");
        assert!(max_diff(&v4_base_logits, &v4_b_logits) > 1e-3, "V4 base vs adapter 'b' must differ");
        assert!(max_diff(&v4_a_logits_1, &v4_b_logits) > 1e-3, "V4 adapter 'a' vs 'b' must differ");

        assert_eq!(v4.select_lora_adapter(Some("base")).unwrap(), 0);
        let mut v4_base_logits_2 = Vec::new();
        let v4_base_toks_2 = v4
            .generate_with_prefix_cache(&prompt_v4, 3, &greedy, 13, &[], Some(&mut |l| v4_base_logits_2.extend_from_slice(l)), |_| {})
            .unwrap();
        assert_eq!(v4_base_toks, v4_base_toks_2);
        assert_eq!(v4_base_logits, v4_base_logits_2);

        // V4 forward_hidden_pooled unit-norm check
        let v4_emb = v4.forward_hidden_pooled(&prompt_v4).unwrap();
        assert_eq!(v4_emb.len(), v4_cfg.hidden_size);
        assert!(v4_emb.iter().all(|x| x.is_finite()));
        assert!((l2_norm(&v4_emb) - 1.0).abs() < 1e-5, "V4 pooled embedding not unit norm: {}", l2_norm(&v4_emb));

        // V4 2-stage PipeRunner hot-swap parity with single-device
        let mut v4_pipe = DeepSeekV4PipeRunner::from_hsfq_sharded(
            &v4_hsfq,
            vec![HostBackend::new(1), HostBackend::new(1)],
            0,
            0.0,
        )
        .unwrap();
        v4_pipe.register_lora_adapter("a", &v4_a_path).unwrap();
        v4_pipe.register_lora_adapter("b", &v4_b_path).unwrap();
        v4_pipe.select_lora_adapter(Some("b")).unwrap();
        let mut v4_pipe_b_logits = Vec::new();
        v4_pipe
            .generate_with_prefix_cache(&prompt_v4, 3, &greedy, 13, &[], Some(&mut |l| v4_pipe_b_logits.extend_from_slice(l)), |_| {})
            .unwrap();
        assert!(max_diff(&v4_pipe_b_logits, &v4_b_logits) < 1e-4, "V4 pipe adapter 'b' diverged from single-device");

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn verify_pass4a_ops<B: Backend>(be: &B) {
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let mut sc = DevScratch::new();
        let (n_tok, nh, nope, rd, start_pos) = (5usize, 3usize, 12usize, 8usize, 7usize);
        let hd = nope + rd;
        let inv: Vec<f32> = (0..rd / 2).map(|i| 10000.0f32.powf(-(2.0 * i as f32) / rd as f32)).collect();
        let src: Vec<f32> = (0..n_tok * nh * hd).map(|i| ((i as f32) * 0.137).sin()).collect();

        // 1. ds_rope_interleaved_split (rotated + plain split)
        let d_src = sc.upload_slot(be, 0, &src).unwrap();
        let d_inv = sc.upload_slot(be, 1, &inv).unwrap();
        let d_no = sc.slot(be, 2, n_tok * nh * nope * 4).unwrap();
        let d_ro = sc.slot(be, 3, n_tok * nh * rd * 4).unwrap();
        be.ds_rope_interleaved_split(d_src, d_inv, d_no, d_ro, n_tok, nh, nope, rd, start_pos).unwrap();
        let got_no: Vec<f32> = download(be, d_no, n_tok * nh * nope).unwrap();
        let got_ro: Vec<f32> = download(be, d_ro, n_tok * nh * rd).unwrap();
        let mut ref_no = Vec::with_capacity(got_no.len());
        let mut ref_ro = Vec::with_capacity(got_ro.len());
        let mut cos = vec![0.0f32; rd / 2];
        let mut sin = vec![0.0f32; rd / 2];
        for t in 0..n_tok {
            rope_cs(&inv, start_pos + t, &mut cos, &mut sin);
            for h in 0..nh {
                let row = &src[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                ref_no.extend_from_slice(&row[..nope]);
                let mut r = row[nope..].to_vec();
                rope_apply_interleaved(&mut r, &cos, &sin);
                ref_ro.extend_from_slice(&r);
            }
        }
        assert!(max_diff(&got_no, &ref_no) < 1e-6);
        assert!(max_diff(&got_ro, &ref_ro) < 1e-5);

        // 2. ds_attn_sink_rope_bwd
        let lse: Vec<f32> = (0..n_tok * nh).map(|i| if i == 2 { f32::NEG_INFINITY } else { -1.5 + 0.4 * i as f32 }).collect();
        let sink: Vec<f32> = vec![-0.25, 0.5, 1.25];
        let d_ctx = sc.upload_slot(be, 4, &src).unwrap();
        let d_lse = sc.upload_slot(be, 5, &lse).unwrap();
        let d_sink = sc.upload_slot(be, 6, &sink).unwrap();
        be.ds_attn_sink_rope_bwd(d_ctx, d_lse, d_sink, d_inv, n_tok, nh, nope, rd, start_pos).unwrap();
        let got_ctx: Vec<f32> = download(be, d_ctx, src.len()).unwrap();
        let mut ref_ctx = src.clone();
        let mut ref_lse = lse.clone();
        v4_apply_attn_sink_fwd(&mut ref_ctx, &mut ref_lse, &sink, n_tok, nh, hd);
        for t in 0..n_tok {
            rope_cs(&inv, start_pos + t, &mut cos, &mut sin);
            for h in 0..nh {
                rope_apply_interleaved_bwd(&mut ref_ctx[(t * nh + h) * hd + nope..(t * nh + h + 1) * hd], &cos, &sin);
            }
        }
        assert!(max_diff(&got_ctx, &ref_ctx) < 1e-5);

        // 3. ds_copy_2d (including interior offset on last column group)
        let (rows, cols, ss, ds) = (4usize, 3usize, 6usize, 5usize);
        let mat: Vec<f32> = (0..rows * ss).map(|i| i as f32 + 1.0).collect();
        let d_m = sc.upload_slot(be, 7, &mat).unwrap();
        let d_dst = sc.zero_slot(be, 8, rows * ds * 4).unwrap();
        be.ds_copy_2d(d_m + (3 * 4) as u64, d_dst + (2 * 4) as u64, rows, cols, ss, ds).unwrap();
        let got_m: Vec<f32> = download(be, d_dst, rows * ds).unwrap();
        let mut ref_m = vec![0.0f32; rows * ds];
        for r in 0..rows {
            ref_m[r * ds + 2..r * ds + 5].copy_from_slice(&mat[r * ss + 3..r * ss + 6]);
        }
        assert_eq!(got_m, ref_m);

        // 4. ds_gather_rows, ds_scatter_add_rows, ds_row_dot_gather
        let (n_src, dim) = (4usize, 17usize);
        let table: Vec<f32> = (0..n_src * dim).map(|i| ((i as f32) * 0.21).cos()).collect();
        let idx = vec![2i32, 0, 2, 3, 1, 2];
        let w = vec![0.3f32, 0.7, 0.5, 1.0, 0.2, 0.2];
        let d_tbl = sc.upload_slot(be, 9, &table).unwrap();
        let d_idx = sc.upload_slot(be, 10, &idx).unwrap();
        let d_w = sc.upload_slot(be, 11, &w).unwrap();
        let d_g = sc.slot(be, 12, idx.len() * dim * 4).unwrap();
        be.ds_gather_rows(d_tbl, d_idx, d_w, d_g, idx.len(), dim).unwrap();
        let got_g: Vec<f32> = download(be, d_g, idx.len() * dim).unwrap();
        let mut ref_g = vec![0.0f32; idx.len() * dim];
        for i in 0..idx.len() {
            for d in 0..dim {
                ref_g[i * dim + d] = w[i] * table[idx[i] as usize * dim + d];
            }
        }
        assert!(max_diff(&got_g, &ref_g) < 1e-6);

        let d_sc = sc.zero_slot(be, 13, n_src * dim * 4).unwrap();
        be.ds_scatter_add_rows(d_g, d_idx, 0, d_sc, idx.len(), dim).unwrap();
        let got_sc: Vec<f32> = download(be, d_sc, n_src * dim).unwrap();
        let mut ref_sc = vec![0.0f32; n_src * dim];
        for i in 0..idx.len() {
            for d in 0..dim {
                ref_sc[idx[i] as usize * dim + d] += ref_g[i * dim + d];
            }
        }
        assert!(max_diff(&got_sc, &ref_sc) < 1e-5);

        let b_rows: Vec<f32> = (0..idx.len() * dim).map(|i| ((i as f32) * 0.37).sin()).collect();
        let d_b = sc.upload_slot(be, 14, &b_rows).unwrap();
        let d_dot = sc.slot(be, 15, idx.len() * 4).unwrap();
        be.ds_row_dot_gather(d_tbl, d_idx, d_b, d_dot, idx.len(), dim).unwrap();
        let got_dot: Vec<f32> = download(be, d_dot, idx.len()).unwrap();
        let ref_dot: Vec<f32> = (0..idx.len())
            .map(|i| (0..dim).map(|d| table[idx[i] as usize * dim + d] * b_rows[i * dim + d]).sum())
            .collect();
        assert!(max_diff(&got_dot, &ref_dot) < 1e-4);

        // 5. ds_mhc_mix vs HyperConnection
        let (mt, mm, mh) = (3usize, 4usize, 11usize);
        let pdim = HyperConnection::param_dim(mm);
        let hc = HyperConnection {
            hc_mult: mm,
            hidden_size: mh,
            norm_eps: 1e-6,
            hc_eps: 1e-4,
            hc_sinkhorn_iters: 5,
            base: (0..pdim).map(|i| 0.05 * i as f32 - 0.3).collect(),
            fn_weight: (0..pdim * mm * mh).map(|i| ((i as f32) * 0.07).sin() * 0.1).collect(),
            scale: [0.2, 0.3, 0.4],
        };
        let st_in: Vec<f32> = (0..mt * mm * mh).map(|i| ((i as f32) * 0.19).cos()).collect();
        let y_in: Vec<f32> = (0..mt * mh).map(|i| ((i as f32) * 0.31).sin()).collect();
        let (ref_sub, _hp, ref_post, ref_res) = hc.pre_forward(&st_in, mt);
        let ref_so = hc.post_forward(&st_in, &y_in, &ref_post, &ref_res, mt);
        let d_st = sc.upload_slot(be, 16, &st_in).unwrap();
        let d_norm = sc.slot(be, 17, st_in.len() * 4).unwrap();
        let d_ones = sc.ones(be, mm * mh).unwrap();
        be.rmsnorm_fwd(d_st, d_ones, d_norm, mt, mm * mh, hc.norm_eps).unwrap();
        let norm_h: Vec<f32> = download(be, d_norm, st_in.len()).unwrap();
        let mut proj = vec![0.0f32; mt * pdim];
        sgemm(false, true, mt, pdim, mm * mh, 1.0, &norm_h, &hc.fn_weight, 0.0, &mut proj);
        let (gp, gpo, gr) = hc.compute_gates(&proj, mt);
        let d_gp = sc.upload_slot(be, 18, &gp).unwrap();
        let d_gpo = sc.upload_slot(be, 19, &gpo).unwrap();
        let d_gr = sc.upload_slot(be, 20, &gr).unwrap();
        let d_y = sc.upload_slot(be, 21, &y_in).unwrap();
        let d_sub = sc.slot(be, 22, mt * mh * 4).unwrap();
        let d_so = sc.slot(be, 23, st_in.len() * 4).unwrap();
        be.ds_mhc_mix(d_st, d_gp, 0, 0, 0, d_sub, 0, mt, mm, mh).unwrap();
        be.ds_mhc_mix(d_st, 0, d_gpo, d_gr, d_y, 0, d_so, mt, mm, mh).unwrap();
        let got_sub: Vec<f32> = download(be, d_sub, mt * mh).unwrap();
        let got_so: Vec<f32> = download(be, d_so, st_in.len()).unwrap();
        assert!(max_diff(&got_sub, &ref_sub) < 1e-4);
        assert!(max_diff(&got_so, &ref_so) < 1e-4);

        // 6. ds_indexer_q_prep + ds_indexer_scores vs CPU v4_select_indexer_topk_prefill (qsim=true, id=32)
        let (it, icr, iih, iid, ird, itopk, ioff) = (16usize, 2usize, 4usize, 32usize, 8usize, 3usize, 100usize);
        let imax_comp = it / icr;
        let iinv: Vec<f32> = (0..ird / 2).map(|k| 1000.0f32.powf(-(2.0 * k as f32) / ird as f32)).collect();
        let qi_raw: Vec<f32> = (0..it * iih * iid).map(|k| ((k as f32) * 0.173).sin()).collect();
        let wi_raw: Vec<f32> = (0..it * iih).map(|k| ((k as f32) * 0.291).cos() + 0.5).collect();
        let ki_raw: Vec<f32> = (0..imax_comp * iid).map(|k| ((k as f32) * 0.419).sin()).collect();
        let iwscale = (iid as f32).sqrt().recip() * (iih as f32).sqrt().recip();
        let mut qi_ref = qi_raw.clone();
        let mut icos = vec![0.0f32; ird / 2];
        let mut isin = vec![0.0f32; ird / 2];
        for t in 0..it {
            rope_cs(&iinv, t, &mut icos, &mut isin);
            for h in 0..iih {
                let row = &mut qi_ref[(t * iih + h) * iid..(t * iih + h + 1) * iid];
                rope_apply_interleaved(&mut row[iid - ird..], &icos, &isin);
                hadamard_transform(row);
            }
        }
        fake_quant_fp4_e2m1_ue8m0(&mut qi_ref);
        let wi_ref: Vec<f32> = wi_raw.iter().map(|&v| v * iwscale).collect();
        let mut ref_sels = vec![Vec::new(); it];
        v4_select_indexer_topk_prefill(&qi_ref, &wi_ref, &ki_raw, icr, iih, iid, itopk, ioff, &mut ref_sels);

        let it_start = (itopk + 1) * icr - 1;
        let in_act = it - it_start;
        let d_iinv = sc.upload_slot(be, 24, &iinv).unwrap();
        let d_qi = sc.upload_slot(be, 25, &qi_raw[it_start * iih * iid..]).unwrap();
        be.ds_indexer_q_prep(d_qi, d_iinv, in_act, iih, iid, ird, it_start, true).unwrap();
        let got_qi: Vec<f32> = download(be, d_qi, in_act * iih * iid).unwrap();
        assert!(max_diff(&got_qi, &qi_ref[it_start * iih * iid..]) < 1e-4);
        let d_wi = sc.upload_slot(be, 26, &wi_raw[it_start * iih..]).unwrap();
        let d_ki = sc.upload_slot(be, 27, &ki_raw).unwrap();
        let d_isc = sc.slot(be, 28, in_act * imax_comp * 4).unwrap();
        be.ds_indexer_scores(d_qi, d_wi, d_ki, d_isc, it_start, it, icr, iih, iid, imax_comp, iwscale).unwrap();
        let got_isc: Vec<f32> = download(be, d_isc, in_act * imax_comp).unwrap();
        let mut got_sels = vec![Vec::new(); it];
        v4_select_indexer_topk_from_scores(&got_isc, it_start, icr, imax_comp, itopk, ioff, &mut got_sels);
        assert_eq!(got_sels, ref_sels);

        // 7. ds_mhc_bwd_mix + ds_rope_interleaved_merge (Pass 4C) vs CPU ref
        let (mt, mm, mh) = (5usize, 4usize, 37usize);
        let mst: Vec<f32> = (0..mt * mm * mh).map(|i| ((i as f32) * 0.13).sin()).collect();
        let my: Vec<f32> = (0..mt * mh).map(|i| ((i as f32) * 0.17).cos()).collect();
        let mdso: Vec<f32> = (0..mt * mm * mh).map(|i| ((i as f32) * 0.19).sin()).collect();
        let mdsub: Vec<f32> = (0..mt * mh).map(|i| ((i as f32) * 0.23).cos()).collect();
        let mhp: Vec<f32> = (0..mt * mm).map(|i| 0.2 + 0.1 * ((i as f32) * 0.31).sin()).collect();
        let mhr: Vec<f32> = (0..mt * mm * mm).map(|i| 0.15 + 0.05 * ((i as f32) * 0.29).cos()).collect();
        let mut ref_dsi = vec![0.0f32; mt * mm * mh];
        let mut ref_dhp = vec![0.0f32; mt * mm];
        let mut ref_dhpo = vec![0.0f32; mt * mm];
        let mut ref_dhr = vec![0.0f32; mt * mm * mm];
        for t in 0..mt {
            for j in 0..mm {
                for d in 0..mh {
                    let mut v = mhp[t * mm + j] * mdsub[t * mh + d];
                    for i in 0..mm {
                        v += mhr[t * mm * mm + j * mm + i] * mdso[(t * mm + i) * mh + d];
                    }
                    ref_dsi[(t * mm + j) * mh + d] = v;
                    ref_dhp[t * mm + j] += mdsub[t * mh + d] * mst[(t * mm + j) * mh + d];
                }
            }
            for i in 0..mm {
                for d in 0..mh {
                    ref_dhpo[t * mm + i] += mdso[(t * mm + i) * mh + d] * my[t * mh + d];
                }
                for j in 0..mm {
                    for d in 0..mh {
                        ref_dhr[t * mm * mm + j * mm + i] += mdso[(t * mm + i) * mh + d] * mst[(t * mm + j) * mh + d];
                    }
                }
            }
        }
        let d_mst = sc.upload_slot(be, 30, &mst).unwrap();
        let d_my = sc.upload_slot(be, 31, &my).unwrap();
        let d_mdso = sc.upload_slot(be, 32, &mdso).unwrap();
        let d_mdsub = sc.upload_slot(be, 33, &mdsub).unwrap();
        let d_mhp = sc.upload_slot(be, 34, &mhp).unwrap();
        let d_mhr = sc.upload_slot(be, 35, &mhr).unwrap();
        let d_mdsi = sc.slot(be, 36, ref_dsi.len() * 4).unwrap();
        let d_mdhp = sc.slot(be, 37, ref_dhp.len() * 4).unwrap();
        let d_mdhpo = sc.slot(be, 38, ref_dhpo.len() * 4).unwrap();
        let d_mdhr = sc.slot(be, 39, ref_dhr.len() * 4).unwrap();
        be.ds_mhc_bwd_mix(d_mst, d_my, d_mdso, d_mdsub, d_mhp, d_mhr, d_mdsi, d_mdhp, d_mdhpo, d_mdhr, mt, mm, mh).unwrap();
        assert!(max_diff(&download::<B, f32>(be, d_mdsi, ref_dsi.len()).unwrap(), &ref_dsi) < 1e-4);
        assert!(max_diff(&download::<B, f32>(be, d_mdhp, ref_dhp.len()).unwrap(), &ref_dhp) < 1e-4);
        assert!(max_diff(&download::<B, f32>(be, d_mdhpo, ref_dhpo.len()).unwrap(), &ref_dhpo) < 1e-4);
        assert!(max_diff(&download::<B, f32>(be, d_mdhr, ref_dhr.len()).unwrap(), &ref_dhr) < 1e-4);

        let (rt, rnh, rnope, rrd, rsp) = (4usize, 3usize, 12usize, 8usize, 7usize);
        let rhd = rnope + rrd;
        let rinv: Vec<f32> = (0..rrd / 2).map(|i| 10000.0f32.powf(-((2 * i) as f32) / rrd as f32)).collect();
        let rnp: Vec<f32> = (0..rt * rnh * rnope).map(|i| ((i as f32) * 0.11).sin()).collect();
        let rrp: Vec<f32> = (0..rt * rnh * rrd).map(|i| ((i as f32) * 0.21).cos()).collect();
        let rbase: Vec<f32> = (0..rt * rnh * rhd).map(|i| ((i as f32) * 0.07).sin()).collect();
        let mut ref_m = rbase.clone();
        let (mut rcos, mut rsin) = (vec![0.0f32; rrd / 2], vec![0.0f32; rrd / 2]);
        for t in 0..rt {
            rope_cs(&rinv, rsp + t, &mut rcos, &mut rsin);
            for head in 0..rnh {
                let row = t * rnh + head;
                for d in 0..rnope { ref_m[row * rhd + d] += rnp[row * rnope + d]; }
                let mut tmp = rrp[row * rrd..(row + 1) * rrd].to_vec();
                rope_apply_interleaved_bwd(&mut tmp, &rcos, &rsin);
                for d in 0..rrd { ref_m[row * rhd + rnope + d] += tmp[d]; }
            }
        }
        let d_rinv = sc.upload_slot(be, 40, &rinv).unwrap();
        let d_rnp = sc.upload_slot(be, 41, &rnp).unwrap();
        let d_rrp = sc.upload_slot(be, 42, &rrp).unwrap();
        let d_rdst = sc.upload_slot(be, 43, &rbase).unwrap();
        be.ds_rope_interleaved_merge(d_rnp, d_rrp, d_rinv, d_rdst, rt, rnh, rnope, rrd, rsp, true, true).unwrap();
        assert!(max_diff(&download::<B, f32>(be, d_rdst, ref_m.len()).unwrap(), &ref_m) < 1e-4);

        // In-place forward RoPE
        let mut ref_ip = rbase.clone();
        for t in 0..rt {
            rope_cs(&rinv, rsp + t, &mut rcos, &mut rsin);
            for head in 0..rnh {
                let row = t * rnh + head;
                rope_apply_interleaved(&mut ref_ip[row * rhd + rnope..(row + 1) * rhd], &rcos, &rsin);
            }
        }
        let d_rip = sc.upload_slot(be, 44, &rbase).unwrap();
        be.ds_rope_interleaved_merge(0, 0, d_rinv, d_rip, rt, rnh, rnope, rrd, rsp, false, false).unwrap();
        assert!(max_diff(&download::<B, f32>(be, d_rip, ref_ip.len()).unwrap(), &ref_ip) < 1e-4);

        sc.free_all(be);
    }

    #[test]
    fn deepseek_v4_pass4a_ops_match_cpu_ref() {
        verify_pass4a_ops(&HostBackend::new(1));
        #[cfg(feature = "cuda")]
        if let Ok(be) = crate::gpu::cuda::CudaBackend::new() {
            verify_pass4a_ops(&be);
        }
    }

    fn verify_head_ce_helpers<B: Backend>(be: &B, tol: f32) {
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        be.set_device(0).unwrap();
        let (n_tok, h, vocab) = (6usize, 64usize, 128usize);
        let x: Vec<f32> = (0..n_tok * h).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
        let w: Vec<f32> = (0..vocab * h).map(|i| ((i as f32) * 0.07).cos() * 0.3).collect();
        let targets: Vec<i32> = vec![-100, 3, 17, -100, 127, 0];

        // CPU FP32 reference
        let mut logits_ref = vec![0.0f32; n_tok * vocab];
        sgemm(false, true, n_tok, vocab, h, 1.0, &x, &w, 0.0, &mut logits_ref);
        let lp_ref = logprobs_from_logits(&logits_ref, &targets, vocab);
        let (loss_ref, dlogits_sft) = cross_entropy(&logits_ref, &targets, vocab, -100);
        let mut dh_sft_ref = vec![0.0f32; n_tok * h];
        sgemm(false, false, n_tok, h, vocab, 1.0, &dlogits_sft, &w, 0.0, &mut dh_sft_ref);

        let dpo_w: Vec<f32> = vec![0.0, -0.05, 0.08, 0.0, -0.05, 0.02];
        let dlogits_dpo = dlogits_from_dlogp(&logits_ref, &targets, &dpo_w, vocab);
        let mut dh_dpo_ref = vec![0.0f32; n_tok * h];
        sgemm(false, false, n_tok, h, vocab, 1.0, &dlogits_dpo, &w, 0.0, &mut dh_dpo_ref);

        let mut allocs = Vec::new();
        let mut sc = DevScratch::new();
        let dev_lm = DevLinear::from_f32_dense(be, &w, vocab, h, true, &mut allocs).unwrap();
        let d_x = sc.upload_slot(be, 71, &x).unwrap();
        let d_dh = sc.slot(be, 72, n_tok * h * 4).unwrap();

        // 1. head_logprobs_dev parity
        let lp_dev = head_logprobs_dev(be, &mut sc, d_x, &dev_lm, &targets, n_tok, h, vocab).unwrap();
        assert!(max_diff(&lp_dev, &lp_ref) < tol, "logprobs diff={}", max_diff(&lp_dev, &lp_ref));

        // 2. SFT head_weighted_ce_bwd_dev parity (scale=1.0 -> weights = -1/n_valid)
        let n_valid = targets.iter().filter(|&&t| t >= 0 && (t as usize) < vocab).count();
        let sft_w = vec![-1.0 / (n_valid as f32); n_tok];
        let lp_sft = head_weighted_ce_bwd_dev(be, &mut sc, d_x, &dev_lm, &targets, &sft_w, n_tok, h, vocab, d_dh).unwrap();
        let loss_dev = -lp_sft.iter().map(|&v| v as f64).sum::<f64>() as f32 / (n_valid as f32);
        let dh_sft_dev: Vec<f32> = download(be, d_dh, n_tok * h).unwrap();
        assert!((loss_dev - loss_ref).abs() < tol, "sft loss diff={}", (loss_dev - loss_ref).abs());
        assert!(max_diff(&dh_sft_dev, &dh_sft_ref) < tol, "sft dh diff={}", max_diff(&dh_sft_dev, &dh_sft_ref));

        // 3. DPO weighted head_weighted_ce_bwd_dev parity (arbitrary signed per-row weights)
        let _ = head_weighted_ce_bwd_dev(be, &mut sc, d_x, &dev_lm, &targets, &dpo_w, n_tok, h, vocab, d_dh).unwrap();
        let dh_dpo_dev: Vec<f32> = download(be, d_dh, n_tok * h).unwrap();
        assert!(max_diff(&dh_dpo_dev, &dh_dpo_ref) < tol, "dpo dh diff={}", max_diff(&dh_dpo_dev, &dh_dpo_ref));

        sc.free_all(be);
        for p in allocs {
            be.free(p);
        }
    }

    #[test]
    fn head_chunked_ce_and_logprobs_match_cpu_ref() {
        // BF16 weights on HostBackend & CudaBackend have ~1e-2 max elementwise rounding vs FP32.
        verify_head_ce_helpers(&HostBackend::new(1), 2e-2);
        #[cfg(feature = "cuda")]
        if let Ok(be) = crate::gpu::cuda::CudaBackend::new() {
            verify_head_ce_helpers(&be, 2e-2);
        }
    }

    #[test]
    fn v3_speculative_and_batch_match_greedy() {
        let cfg = tiny_v3_cfg();
        let fp32 = DeepSeekV3Model::random_tiny(cfg, 77);
        let dir = std::env::temp_dir().join(format!("helium_v3_spec_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        fp32.save_hf_dir(&dir, Dtype::F32).unwrap();
        let hsfq = dir.join("model.hsfq");
        convert_deepseek_v3_to_hsfq(&dir, &hsfq, LinearFormat::MxFp4).unwrap();

        let prompt = [1u32, 4, 9, 13];
        let greedy = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };

        let mut target = DeepSeekV3BackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
        let mut draft = DeepSeekV3BackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
        let ref_toks = target.generate_with_sampler(&prompt, 8, &greedy, 1, &[], None, |_| {}).unwrap();
        let (spec_toks, stats) = target.generate_speculative(&mut draft, &prompt, 8, 3, &greedy, 1, &[], |_| {}).unwrap();
        assert_eq!(spec_toks, ref_toks, "DeepSeek-V3 speculative greedy mismatch");
        assert!(stats.acceptance_rate > 0.99);
        let batch = target.generate_batch(&[&prompt[..], &[2u32, 6, 8][..]], 4, &greedy, 1, &[]).unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].len(), 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn v3_cuda_graph_decode_and_lora_parity() {
        let Ok(be) = crate::gpu::cuda::CudaBackend::new() else { return };
        let cfg = tiny_v3_cfg();
        let fp32 = DeepSeekV3Model::random_tiny(cfg, 88);
        let dir = std::env::temp_dir().join(format!("helium_v3_cuda_graph_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        fp32.save_hf_dir(&dir, Dtype::F32).unwrap();
        let hsfq = dir.join("model.hsfq");
        convert_deepseek_v3_to_hsfq(&dir, &hsfq, LinearFormat::MxFp4).unwrap();

        let prompt = [1u32, 5, 11, 17];
        let greedy = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
        let mut runner = DeepSeekV3BackendRunner::load_hsfq(be, &hsfq).unwrap();
        let g_graph = runner.generate_with_sampler(&prompt, 8, &greedy, 1, &[], None, |_| {}).unwrap();
        assert!(runner.decode_graph_greedy.is_some() && !runner.graph_failed, "DeepSeek-V3 CUDA graph did not capture");
        runner.clear_decode_graphs();
        runner.graph_failed = true;
        let g_eager = runner.generate_with_sampler(&prompt, 8, &greedy, 1, &[], None, |_| {}).unwrap();
        assert_eq!(g_graph, g_eager, "DeepSeek-V3 CUDA graph greedy mismatch vs eager");

        // LoRA-active CUDA Graph decode
        runner.graph_failed = false;
        runner.init_lora(4, 8.0, 55);
        if let Some(ref mut lset) = runner.lora {
            for l in &mut lset.layers {
                if let Some(ref mut o) = l.o_proj {
                    for x in &mut o.b { *x = 0.05; }
                }
            }
        }
        runner.invalidate_lora_dev();
        let g_lora_graph = runner.generate_with_sampler(&prompt, 8, &greedy, 1, &[], None, |_| {}).unwrap();
        assert!(runner.decode_graph_greedy.is_some() && !runner.graph_failed, "DeepSeek-V3 LoRA CUDA graph did not capture");
        runner.clear_decode_graphs();
        runner.graph_failed = true;
        let g_lora_eager = runner.generate_with_sampler(&prompt, 8, &greedy, 1, &[], None, |_| {}).unwrap();
        assert_eq!(g_lora_graph, g_lora_eager, "DeepSeek-V3 LoRA CUDA graph greedy mismatch vs eager");
        let _ = std::fs::remove_dir_all(&dir);
    }
