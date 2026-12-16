//! Host-emulated tests of the GPU trainer: orchestration, recomputation, pipeline split and device plumbing
//! vs the CPU reference; memory estimator vs actual allocations.

use super::host::HostBackend;
use super::plan::{self, Geometry};
use super::selftest::{gpu_tiny_weights, run_selftest, test_lora, SelftestOptions};
use super::{Backend, GpuOptions, GpuQwen3Moe};

fn run(o: SelftestOptions, devices: usize) {
    let be = HostBackend::new(devices);
    let rep = run_selftest(be, &o).unwrap();
    println!("{}", rep.format());
    assert!(rep.passed(), "{}", rep.format());
}

#[test]
fn host_selftest_single_device() {
    run(SelftestOptions::default(), 1);
}

#[test]
fn host_selftest_two_devices_tied_bias_hd128() {
    run(SelftestOptions { devices: vec![0, 1], split: Some(vec![1, 3]), variant: 1, seq: 40, lm_chunk: 7, ..Default::default() }, 2);
}

#[test]
fn host_selftest_forced_split_same_device() {
    run(SelftestOptions { devices: vec![0, 0], split: Some(vec![2, 2]), seq: 65, ..Default::default() }, 1);
}

#[test]
fn host_selftest_three_way_split_batch1() {
    run(SelftestOptions { devices: vec![1, 0, 1], split: Some(vec![1, 2, 1]), batch: 1, seq: 33, lm_chunk: 64, ..Default::default() }, 2);
}

#[test]
fn estimator_matches_allocations() {
    for (variant, devices, split) in [(0u32, vec![0usize, 1], vec![2usize, 2]), (1, vec![0, 1], vec![3, 1]), (1, vec![0, 0], vec![2, 2]), (0, vec![0], vec![4])] {
        let w = gpu_tiny_weights(variant, 3).unwrap();
        let lora = test_lora(&w.config, 4);
        let ndev = devices.iter().max().unwrap() + 1;
        let be = HostBackend::new(ndev);
        let opts = GpuOptions { devices: devices.clone(), split: Some(split.clone()), max_batch: 2, max_seq: 48, lm_chunk: 0, capacities: None, micro_batches: 1 };
        let g = GpuQwen3Moe::with_backend(be, &w, &lora, &opts).unwrap();
        let geo = Geometry::new(&w.config, 2, 48, 0);
        let est = plan::estimate(&w.config, &lora.config, &geo, &devices, &split).unwrap();
        for d in 0..ndev {
            let want: u64 = est.iter().filter(|p| p.device == d).map(|p| p.total()).sum();
            assert_eq!(g.backend().used_bytes(d) - g.moe_cache_bytes(d), want, "variant {variant} devices {devices:?} split {split:?} device {d}");
        }
    }
}

#[test]
fn auto_split_respects_capacities_and_oom_is_reported() {
    let w = gpu_tiny_weights(0, 5).unwrap();
    let lora = test_lora(&w.config, 6);
    let geo = Geometry::new(&w.config, 1, 32, 0);
    // Capacity = footprint of the larger half of an even 2-way split + runtime overhead + 1 MiB margin, so a
    // fitting split exists by construction (no dependence on rounding at the fit boundary).
    let one = plan::estimate(&w.config, &lora.config, &geo, &[0], &[4]).unwrap()[0].total();
    let halves = plan::estimate(&w.config, &lora.config, &geo, &[0, 1], &[2, 2]).unwrap();
    let cap = plan::RUNTIME_OVERHEAD + halves.iter().map(|p| p.total()).max().unwrap() + (1 << 20);
    let caps = vec![cap, cap];
    let split = plan::auto_split(&w.config, &lora.config, &geo, &caps).unwrap();
    assert_eq!(split.len(), 2);
    assert!(split.iter().all(|&c| c >= 1));
    let be = HostBackend::with_capacities(vec![cap - plan::RUNTIME_OVERHEAD, cap - plan::RUNTIME_OVERHEAD]);
    let opts = GpuOptions { devices: vec![0, 1], split: None, max_batch: 1, max_seq: 32, lm_chunk: 0, capacities: Some(caps), micro_batches: 1 };
    let g = GpuQwen3Moe::with_backend(be, &w, &lora, &opts).unwrap();
    assert_eq!(g.partitions().iter().map(|p| p.1.len()).collect::<Vec<_>>(), split);
    // a device that is far too small fails cleanly
    let be = HostBackend::with_capacities(vec![one / 4]);
    let opts = GpuOptions { devices: vec![0], split: Some(vec![4]), max_batch: 1, max_seq: 32, lm_chunk: 0, capacities: None, micro_batches: 1 };
    let e = GpuQwen3Moe::with_backend(be, &w, &lora, &opts).err().expect("must fail");
    assert!(e.contains("out of memory"), "{e}");
}

#[test]
fn host_backend_rejects_wrong_device_pointers() {
    let be = HostBackend::new(2);
    be.set_device(0).unwrap();
    let a = be.alloc(256).unwrap();
    be.set_device(1).unwrap();
    let b = be.alloc(256).unwrap();
    assert!(be.rmsnorm_fwd(a, b, b, 1, 64, 1e-6).is_err());
    assert!(be.copy_peer(a, 1, b, 0, 64).is_err());
    assert!(be.copy_peer(a, 0, b, 1, 64).is_ok());
    assert!(be.copy_d2d(b, b + 128, 256).is_err(), "overrun must be caught");
}

#[test]
fn expert_lora_structure_and_bad_shapes() {
    let w = gpu_tiny_weights(0, 9).unwrap();
    let mut lc = test_lora(&w.config, 1).config;
    lc.targets.experts = true;
    let set = crate::lora::LoraSet::new(&w.config, lc, 1);
    let opts = GpuOptions::new(vec![0], 1, 16);
    // expert LoRA is supported now; a set whose structure does not match the config is rejected
    assert!(GpuQwen3Moe::with_backend(HostBackend::new(1), &w, &set, &opts).is_ok());
    let mut bad = set.clone();
    bad.layers[1].experts.pop();
    let e = GpuQwen3Moe::with_backend(HostBackend::new(1), &w, &bad, &opts).err().unwrap();
    assert!(e.contains("expert adapter"), "{e}");
    let lora = test_lora(&w.config, 1);
    let mut g = GpuQwen3Moe::with_backend(HostBackend::new(1), &w, &lora, &opts).unwrap();
    assert!(g.forward_logits(super::Input::Tokens(&[1; 17]), 1, 17).is_err(), "seq beyond max_seq");
    assert!(g.lm_loss(&[1; 4], &[1, 2, 999, -100], 1, 4).is_err(), "target out of range");
    // the CPU tiny fixture (head_dim 16) is not GPU-compatible
    let cfg = crate::Qwen3MoeConfig::from_json_str(&crate::fixture::tiny_config_json(0)).unwrap();
    assert!(super::check_supported(&cfg).is_err());
}

#[test]
fn hsfq_streaming_feed_matches_in_memory_load() {
    use crate::fixture::{write_tiny_checkpoint, TinyCheckpointOpts};
    use crate::weights::{convert_hf_to_hsfq, LinearFormat, Qwen3MoeWeights};
    for variant in [0u32, 1] {
        let tmp = std::env::temp_dir().join(format!("helium_gpu_hsfq_{}_{variant}", std::process::id()));
        let hf = tmp.join("hf");
        write_tiny_checkpoint(&hf, &super::selftest::gpu_tiny_config_json(variant), &TinyCheckpointOpts { seed: 11, ..Default::default() }).unwrap();
        let out = tmp.join("m.hsfq");
        convert_hf_to_hsfq(&hf, &out, LinearFormat::Nf4).unwrap();
        let w = Qwen3MoeWeights::load_hf_dir(&hf, LinearFormat::Nf4).unwrap();
        let lora = test_lora(&w.config, 2);
        let opts = GpuOptions { devices: vec![0, 1], split: Some(vec![2, 2]), max_batch: 1, max_seq: 24, lm_chunk: 0, capacities: None, micro_batches: 1 };
        let toks: Vec<u32> = (0..24).map(|i| (i * 37 % 384) as u32).collect();
        let mut a = GpuQwen3Moe::with_backend(HostBackend::new(2), &w, &lora, &opts).unwrap();
        let mut feed = super::HsfqFeed::open(&out).unwrap();
        let mut b = GpuQwen3Moe::with_feed(HostBackend::new(2), &mut feed, &lora, &opts).unwrap();
        let la = a.forward_logits(super::Input::Tokens(&toks), 1, 24).unwrap();
        let lb = b.forward_logits(super::Input::Tokens(&toks), 1, 24).unwrap();
        assert_eq!(la, lb, "variant {variant}");
        assert_eq!(a.backend().used_bytes(0) + a.backend().used_bytes(1), b.backend().used_bytes(0) + b.backend().used_bytes(1));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

// ------------------------------------------------------------------------------------- generation

fn cpu_logprobs(w: &crate::Qwen3MoeWeights, lora: Option<&crate::LoraSet>, prompt: &[i32], gtoks: &[i32], t: f32) -> Vec<f32> {
    let all: Vec<u32> = prompt.iter().chain(gtoks).map(|&x| x as u32).collect();
    let m = crate::Qwen3MoeModel::new(w, lora);
    let f = m.forward(&all, 1, all.len(), false).unwrap();
    let v = w.config.vocab_size;
    gtoks.iter()
        .enumerate()
        .map(|(i, &tok)| {
            let row = &f.logits[(prompt.len() + i - 1) * v..(prompt.len() + i) * v];
            let z: Vec<f32> = row.iter().map(|&x| x / t).collect();
            let mx = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let s: f64 = z.iter().map(|&x| ((x - mx) as f64).exp()).sum();
            ((z[tok as usize] - mx) as f64 - s.ln()) as f32
        })
        .collect()
}

fn gen_case(variant: u32, devices: Vec<usize>, split: Vec<usize>, max_batch: usize, max_seq: usize, page: usize, lora_on: bool) {
    let w = gpu_tiny_weights(variant, 21).unwrap();
    let lora = test_lora(&w.config, 22);
    let ndev = devices.iter().max().unwrap() + 1;
    let opts = GpuOptions { devices, split: Some(split), max_batch, max_seq, lm_chunk: 2, capacities: None, micro_batches: 1 };
    let mut g = GpuQwen3Moe::with_backend(HostBackend::new(ndev), &w, &lora, &opts).unwrap();
    g.set_gen_options(super::GenOptions { page_size: page, kv_f32: true, ..Default::default() }).unwrap();
    g.set_lora_enabled(lora_on);
    let prompts: Vec<Vec<i32>> = vec![(0..9).map(|i| (i * 31 + 5) % 384).collect(), vec![7], (0..20).map(|i| (i * 17 + 3) % 384).collect()];
    let greedy = helium_core::SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
    let max_new = 10;
    let outs = g.generate_batch(&prompts, max_new, &greedy, 1, &[]).unwrap();
    let lref = if lora_on { Some(&lora) } else { None };
    let cpu = crate::Qwen3MoeModel::new(&w, lref);
    for (p, o) in prompts.iter().zip(&outs) {
        let pu: Vec<u32> = p.iter().map(|&x| x as u32).collect();
        let want: Vec<i32> = cpu.generate(&pu, max_new, &greedy, 1, &[]).unwrap().into_iter().map(|x| x as i32).collect();
        assert_eq!(o.tokens, want, "greedy tokens differ from the CPU KV-cache generation (prompt len {})", p.len());
        assert!(!o.finished);
        let lp = cpu_logprobs(&w, lref, p, &o.tokens, 1.0);
        for (a, b) in o.logprobs.iter().zip(&lp) {
            assert!((a - b).abs() < 1e-4, "logprob {a} vs full-forward {b}");
        }
    }
    // stop token: cut the third sequence at its 4th generated token
    let stop_tok = outs[2].tokens[3];
    let first_hit = outs[2].tokens.iter().position(|&t| t == stop_tok).unwrap();
    let o2 = g.generate_batch(&prompts, max_new, &greedy, 1, &[stop_tok]).unwrap();
    assert_eq!(o2[2].tokens, outs[2].tokens[..=first_hit].to_vec());
    assert!(o2[2].finished);
    // GRPO group: n completions sharing the prompt KV; greedy -> all equal to the single-sequence result
    let gn = g.generate_n(&prompts[2], 3, max_new, &greedy, 5, &[]).unwrap();
    for o in &gn {
        assert_eq!(o.tokens, outs[2].tokens);
    }
    // sampled group: deterministic for a seed, policy logprobs = log softmax(logits / T) of the full forward
    let samp = helium_core::SamplerConfig { temperature: 2.5, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
    let s1 = g.generate_n(&prompts[0], 4, 6, &samp, 99, &[]).unwrap();
    let s2 = g.generate_n(&prompts[0], 4, 6, &samp, 99, &[]).unwrap();
    assert_eq!(s1, s2);
    // (the tied-embedding variant is extremely peaked: every stream picks the same tokens)
    if !w.config.tie_word_embeddings {
        assert!(s1.iter().any(|o| o.tokens != s1[0].tokens), "different streams should diverge");
    }
    for o in &s1 {
        let lp = cpu_logprobs(&w, lref, &prompts[0], &o.tokens, 2.5);
        for (a, b) in o.logprobs.iter().zip(&lp) {
            assert!((a - b).abs() < 1e-4, "sampled logprob {a} vs {b}");
        }
    }
}

#[test]
fn generate_greedy_matches_cpu_single_device() {
    gen_case(0, vec![0], vec![4], 2, 32, 16, true);
}

#[test]
fn generate_two_partitions_two_devices_small_pages_chunked_prefill() {
    // max tokens 8 -> prompts of 9 / 20 tokens are prefilled in several chunks; page 4 -> partial-page forks
    gen_case(1, vec![0, 1], vec![1, 3], 1, 8, 4, true);
}

#[test]
fn generate_lora_disabled_same_device_split() {
    gen_case(0, vec![0, 0], vec![2, 2], 4, 8, 8, false);
}

#[test]
fn generate_bf16_kv_close_to_cpu() {
    let w = gpu_tiny_weights(0, 31).unwrap();
    let lora = test_lora(&w.config, 32);
    let opts = GpuOptions { devices: vec![0], split: None, max_batch: 1, max_seq: 64, lm_chunk: 0, capacities: None, micro_batches: 1 };
    let mut g = GpuQwen3Moe::with_backend(HostBackend::new(1), &w, &lora, &opts).unwrap();
    let greedy = helium_core::SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
    let p: Vec<i32> = (0..12).map(|i| (i * 7 + 1) % 384).collect();
    let o = g.generate_batch(&[p.clone()], 8, &greedy, 0, &[]).unwrap();
    assert!(g.kv_cache_bytes() > 0);
    let lp = cpu_logprobs(&w, Some(&lora), &p, &o[0].tokens, 1.0);
    for (a, b) in o[0].logprobs.iter().zip(&lp) {
        assert!((a - b).abs() < 5e-2, "bf16 KV logprob {a} vs {b}");
    }
}

#[test]
fn generate_fp8_kv_close_to_cpu() {
    let w = gpu_tiny_weights(0, 31).unwrap();
    let lora = test_lora(&w.config, 32);
    let opts = GpuOptions { devices: vec![0], split: None, max_batch: 2, max_seq: 64, lm_chunk: 0, capacities: None, micro_batches: 1 };
    let mut g_bf16 = GpuQwen3Moe::with_backend(HostBackend::new(1), &w, &lora, &opts).unwrap();
    let mut g_fp8 = GpuQwen3Moe::with_backend(HostBackend::new(1), &w, &lora, &opts).unwrap();
    g_fp8.set_gen_options(super::GenOptions { kv_fp8: true, ..Default::default() }).unwrap();
    assert!(g_fp8.set_gen_options(super::GenOptions { kv_f32: true, kv_fp8: true, ..Default::default() }).is_err());
    let greedy = helium_core::SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
    let p: Vec<i32> = (0..12).map(|i| (i * 7 + 1) % 384).collect();
    let _ = g_bf16.generate_batch(&[p.clone()], 8, &greedy, 0, &[]).unwrap();
    let o = g_fp8.generate_batch(&[p.clone()], 8, &greedy, 0, &[]).unwrap();
    assert!(g_fp8.kv_cache_bytes() > 0);
    assert_eq!(g_fp8.kv_cache_bytes() * 2, g_bf16.kv_cache_bytes(), "FP8 KV cache must use half the bytes of BF16");
    let lp = cpu_logprobs(&w, Some(&lora), &p, &o[0].tokens, 1.0);
    for (a, b) in o[0].logprobs.iter().zip(&lp) {
        assert!((a - b).abs() < 2.5e-1, "fp8 KV logprob {a} vs {b}");
    }
    // Verify prefix-sharing page copy (`kv_copy_pages`) with 1-byte FP8 pages.
    let gn = g_fp8.generate_n(&p, 2, 8, &greedy, 0, &[]).unwrap();
    assert_eq!(gn[0].tokens, o[0].tokens);
    assert_eq!(gn[1].tokens, o[0].tokens);
}

// ------------------------------------------------------------------------------------- expert LoRA

#[test]
fn host_selftest_expert_lora_two_devices() {
    run(SelftestOptions { devices: vec![0, 1], split: Some(vec![2, 2]), expert_lora: true, ..Default::default() }, 2);
}

#[test]
fn host_selftest_expert_lora_variant1_same_device_split() {
    run(SelftestOptions { devices: vec![0, 0], split: Some(vec![3, 1]), variant: 1, seq: 40, expert_lora: true, ..Default::default() }, 1);
}

#[test]
fn estimator_matches_allocations_expert_lora() {
    for variant in [0u32, 1] {
        let w = gpu_tiny_weights(variant, 41).unwrap();
        let lora = super::selftest::test_lora_with(&w.config, 42, true);
        let opts = GpuOptions { devices: vec![0, 1], split: Some(vec![1, 3]), max_batch: 2, max_seq: 24, lm_chunk: 0, capacities: None, micro_batches: 1 };
        let g = GpuQwen3Moe::with_backend(HostBackend::new(2), &w, &lora, &opts).unwrap();
        let geo = Geometry::new(&w.config, 2, 24, 0);
        let est = plan::estimate(&w.config, &lora.config, &geo, &[0, 1], &[1, 3]).unwrap();
        for d in 0..2 {
            assert_eq!(g.backend().used_bytes(d), est[d].total(), "variant {variant} device {d}");
        }
        // adapters round-trip through the device arena (incl. all expert adapters)
        assert_eq!(g.lora().unwrap(), lora);
    }
}

#[test]
fn generate_with_expert_lora_matches_cpu() {
    let w = gpu_tiny_weights(0, 51).unwrap();
    let lora = super::selftest::test_lora_with(&w.config, 52, true);
    let opts = GpuOptions { devices: vec![0, 1], split: Some(vec![2, 2]), max_batch: 1, max_seq: 16, lm_chunk: 0, capacities: None, micro_batches: 1 };
    let mut g = GpuQwen3Moe::with_backend(HostBackend::new(2), &w, &lora, &opts).unwrap();
    g.set_gen_options(super::GenOptions { kv_f32: true, ..Default::default() }).unwrap();
    let greedy = helium_core::SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
    let p: Vec<i32> = (0..11).map(|i| (i * 13 + 2) % 384).collect();
    let o = g.generate_batch(&[p.clone()], 9, &greedy, 0, &[]).unwrap();
    let pu: Vec<u32> = p.iter().map(|&x| x as u32).collect();
    let want: Vec<i32> = crate::Qwen3MoeModel::new(&w, Some(&lora)).generate(&pu, 9, &greedy, 0, &[]).unwrap().into_iter().map(|x| x as i32).collect();
    assert_eq!(o[0].tokens, want);
}

// ------------------------------------------------------------------- forced routing (selftest hook)

#[test]
fn cpu_forced_routing_hook() {
    let w = gpu_tiny_weights(0, 61).unwrap();
    let lora = super::selftest::test_lora_with(&w.config, 62, true);
    let (b, t) = (1, 20);
    let tokens: Vec<u32> = (0..t as u32).map(|i| (i * 29 + 4) % 384).collect();
    let targets: Vec<i32> = (0..t).map(|i| if i + 1 < t { tokens[i + 1] as i32 } else { -100 }).collect();
    let m = crate::Qwen3MoeModel::new(&w, Some(&lora));
    let nat = m.forward(&tokens, b, t, false).unwrap();
    let trace = m.routing_trace();
    assert!(trace.iter().filter(|x| x.is_some()).count() == 3, "3 sparse layers in variant 0");
    // forcing the natural routing reproduces the model exactly
    let same = crate::Qwen3MoeModel::new(&w, Some(&lora)).with_forced_routing(&trace).forward(&tokens, b, t, false).unwrap();
    assert_eq!(same.logits, nat.logits);
    // a different routing is honoured (and traced), changes the output, and has consistent gradients
    let mut alt = trace.clone();
    let k = w.config.num_experts_per_tok;
    for x in alt.iter_mut().flatten() {
        for tok in 0..t {
            let s = &mut x[tok * k..(tok + 1) * k];
            let used: Vec<usize> = s.to_vec();
            let other = (0..w.config.num_experts).find(|e| !used.contains(e)).unwrap();
            s[k - 1] = other;
        }
    }
    let fm = crate::Qwen3MoeModel::new(&w, Some(&lora)).with_forced_routing(&alt);
    let out = fm.forward(&tokens, b, t, false).unwrap();
    assert_eq!(fm.routing_trace(), alt);
    assert!(super::selftest::rel_rms(&out.logits, &nat.logits) > 1e-3);
    assert!(super::selftest::routing_agreement(&alt, &trace, k) < 0.01);
    let tr = fm.lm_loss_and_grads(&tokens, &targets, b, t).unwrap();
    let g = tr.grads.unwrap();
    for module in ["model.layers.3.mlp.experts.1.down_proj", "model.layers.2.self_attn.q_proj"] {
        let ga = g.get(module).unwrap().b.clone();
        let idx = ga.iter().enumerate().max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap()).unwrap().0;
        let h = 1e-2f32;
        let loss_at = |d: f32| {
            let mut l2 = lora.clone();
            l2.get_mut(module).unwrap().b[idx] += d;
            crate::Qwen3MoeModel::new(&w, Some(&l2)).with_forced_routing(&alt).lm_loss(&tokens, &targets, b, t).unwrap() as f64
        };
        let fd = (loss_at(h) - loss_at(-h)) / (2.0 * h as f64);
        let an = ga[idx] as f64;
        assert!((fd - an).abs() <= 2e-2 * an.abs().max(1e-3), "{module}: FD {fd} vs analytic {an}");
    }
}

// ------------------------------------------------------------------------------- pipeline schedule

fn pipe_model(variant: u32, experts: bool, be: HostBackend, devices: Vec<usize>, split: Vec<usize>, mb: usize) -> (crate::Qwen3MoeWeights, GpuQwen3Moe<HostBackend>) {
    let w = gpu_tiny_weights(variant, 71).unwrap();
    let lora = super::selftest::test_lora_with(&w.config, 72, experts);
    let opts = GpuOptions { devices, split: Some(split), max_batch: 1, max_seq: 24, lm_chunk: 7, capacities: None, micro_batches: mb };
    let g = GpuQwen3Moe::with_backend(be, &w, &lora, &opts).unwrap();
    (w, g)
}

fn micro_data(nm: usize, v: usize) -> Vec<(Vec<u32>, Vec<i32>, usize)> {
    (0..nm)
        .map(|m| {
            let t = 24 - 3 * (m % 3); // different lengths per micro-batch
            let tk: Vec<u32> = (0..t).map(|i| ((i * 37 + m * 101 + 5) % v) as u32).collect();
            let tg: Vec<i32> = (0..t).map(|i| if i + 1 < t && (i + m) % 5 != 2 { tk[i + 1] as i32 } else { -100 }).collect();
            (tk, tg, t)
        })
        .collect()
}

fn batches(d: &[(Vec<u32>, Vec<i32>, usize)]) -> Vec<super::Batch<'_>> {
    d.iter().map(|(tk, tg, t)| super::Batch { tokens: tk, targets: tg, batch: 1, seq: *t, doc_ids: None }).collect()
}

#[test]
fn doc_ids_isolates_packed_documents_and_matches_fd() {
    let (w, mut m) = pipe_model(0, false, HostBackend::new(2), vec![0, 1], vec![2, 2], 2);
    let v = w.config.vocab_size;
    let doc_a: Vec<u32> = (0..5).map(|i| ((i * 11 + 3) % v) as u32).collect();
    let doc_x: Vec<u32> = (0..5).map(|i| ((i * 29 + 17) % v) as u32).collect();
    let doc_b: Vec<u32> = (0..5).map(|i| ((i * 19 + 7) % v) as u32).collect();
    let mut seq1 = doc_a.clone();
    seq1.extend_from_slice(&doc_b);
    let mut seq2 = doc_x.clone();
    seq2.extend_from_slice(&doc_b);
    let doc_ids = vec![0i32, 0, 0, 0, 0, 1, 1, 1, 1, 1];

    // 1. With doc_ids: Doc B logits are invariant to replacing Doc A with completely different Doc X.
    let logits1 = m.forward_logits_with_doc_ids(super::Input::Tokens(&seq1), Some(&doc_ids), 1, 10).unwrap();
    let logits2 = m.forward_logits_with_doc_ids(super::Input::Tokens(&seq2), Some(&doc_ids), 1, 10).unwrap();
    let b_diff = super::selftest::rel_rms(&logits1[5 * v..], &logits2[5 * v..]);
    assert!(b_diff < 1e-5, "doc_ids must isolate Doc B logits from Doc A (rel_rms={b_diff})");

    // 2. Without doc_ids: changing Doc A -> Doc X DOES change Doc B logits (sanity check against vacuous test).
    let raw1 = m.forward_logits(super::Input::Tokens(&seq1), 1, 10).unwrap();
    let raw2 = m.forward_logits(super::Input::Tokens(&seq2), 1, 10).unwrap();
    let raw_diff = super::selftest::rel_rms(&raw1[5 * v..], &raw2[5 * v..]);
    assert!(raw_diff > 1e-3, "unmasked packed sequences should leak across doc boundary (rel_rms={raw_diff})");

    // 3. With targets only on Doc B, LoRA gradients through GPipe train_step/pipelined are also invariant.
    let mut targets = vec![-100i32; 10];
    for i in 5..9 {
        targets[i] = seq1[i + 1] as i32;
    }
    m.zero_grad().unwrap();
    let b1 = [super::Batch { tokens: &seq1, targets: &targets, batch: 1, seq: 10, doc_ids: Some(&doc_ids) }];
    m.forward_backward_pipelined(&b1, super::PipeLoss::CrossEntropy).unwrap();
    let g1 = m.lora_grads().unwrap().flatten();

    m.zero_grad().unwrap();
    let b2 = [super::Batch { tokens: &seq2, targets: &targets, batch: 1, seq: 10, doc_ids: Some(&doc_ids) }];
    m.forward_backward_pipelined(&b2, super::PipeLoss::CrossEntropy).unwrap();
    let g2 = m.lora_grads().unwrap().flatten();
    let g_diff = super::selftest::rel_rms(&g1, &g2);
    assert!(g_diff < 1e-5, "doc_ids must isolate Doc B LoRA gradients from Doc A (rel_rms={g_diff})");

    // 4. Finite-difference gradient check with doc_ids active on multi-doc targets.
    let mut full_tg = vec![-100i32; 10];
    for i in 0..4 {
        full_tg[i] = seq1[i + 1] as i32;
    }
    for i in 5..9 {
        full_tg[i] = seq1[i + 1] as i32;
    }
    m.zero_grad().unwrap();
    m.forward_backward_with_doc_ids(
        super::Input::Tokens(&seq1),
        Some(&full_tg),
        Some(&doc_ids),
        1,
        10,
        super::TokenLoss::CrossEntropy,
        false,
    )
    .unwrap();
    let analytic = m.lora_grads().unwrap().flatten();
    let base_lora = m.lora().unwrap();
    let flat = base_lora.flatten();
    // Pick a non-zero analytic gradient index (first index with |g| > 1e-4).
    let (idx, &ag) = analytic
        .iter()
        .enumerate()
        .find(|(_, g)| g.abs() > 1e-4)
        .expect("expected non-zero LoRA gradient");
    let eps = 5e-3f32;
    let mut eval_at = |val: f32| -> f64 {
        let mut f = flat.clone();
        f[idx] = val;
        let mut ls = base_lora.zeros_like();
        let mut pos = 0usize;
        ls.for_each_mut(|_, a| {
            let al = a.a.len();
            a.a.copy_from_slice(&f[pos..pos + al]);
            pos += al;
            let bl = a.b.len();
            a.b.copy_from_slice(&f[pos..pos + bl]);
            pos += bl;
        });
        m.set_lora(&ls).unwrap();
        let lp = m.forward_logprobs_with_doc_ids(super::Input::Tokens(&seq1), &full_tg, Some(&doc_ids), 1, 10).unwrap();
        let valid = full_tg.iter().filter(|&&t| t != -100).count() as f64;
        let s: f64 = lp.iter().zip(&full_tg).filter(|(_, t)| **t != -100).map(|(l, _)| -(*l as f64)).sum();
        s / valid
    };
    let fd = ((eval_at(flat[idx] + eps) - eval_at(flat[idx] - eps)) / (2.0 * eps as f64)) as f32;
    let rel = (ag - fd).abs() / ag.abs().max(fd.abs()).max(1e-6);
    assert!(rel < 2e-2, "doc_ids analytic grad ({ag}) vs FD ({fd}), rel={rel}");
}

#[test]
fn scaled_rope_llama3_and_yarn_match_cpu_and_f64_reference() {
    use crate::config::RopeScaling;
    use crate::reference::RefModel;
    use crate::Qwen3MoeModel;

    for (label, scaling) in [
        (
            "llama3",
            RopeScaling::Llama3 { factor: 8.0, low_freq_factor: 1.0, high_freq_factor: 4.0, original_max_position_embeddings: 8192 },
        ),
        (
            "yarn",
            RopeScaling::Yarn { factor: 4.0, original_max_position_embeddings: 64, beta_fast: 32.0, beta_slow: 1.0, attention_factor: 0.1 * 4.0_f64.ln() + 1.0 },
        ),
    ] {
        let mut w = gpu_tiny_weights(0, 77).unwrap();
        w.config.rope_scaling = scaling;
        let lora = test_lora(&w.config, 4);
        let v = w.config.vocab_size;
        let tokens: Vec<u32> = [3, 17, 42, 9, 61, 88, 12, 5].into_iter().map(|x| (x % v) as u32).collect();
        let targets: Vec<i32> = tokens[1..].iter().map(|&x| x as i32).chain(std::iter::once(-100)).collect();

        let cpu = Qwen3MoeModel::new(&w, Some(&lora));
        let cpu_out = cpu.lm_loss_and_grads(&tokens, &targets, 1, tokens.len()).unwrap();
        let f64_ref = RefModel::new(&w);
        let ref_out = f64_ref.run(&tokens, 1, tokens.len(), Some(&lora), Some(&targets), false);

        let mut gpu = GpuQwen3Moe::with_backend(HostBackend::new(1), &w, &lora, &GpuOptions::new(vec![0], 1, 16)).unwrap();
        gpu.zero_grad().unwrap();
        let gpu_logits = gpu.forward_logits(super::Input::Tokens(&tokens), 1, tokens.len()).unwrap();
        let gpu_loss = gpu.lm_loss_and_grads(&tokens, &targets, 1, tokens.len()).unwrap();
        let gpu_grads = gpu.lora_grads().unwrap().flatten();

        let ref_logits_f32: Vec<f32> = ref_out.logits.iter().map(|&v| v as f32).collect();
        let l_err_cpu = super::selftest::rel_rms(&gpu_logits, &cpu_out.logits);
        let l_err_ref = super::selftest::rel_rms(&gpu_logits, &ref_logits_f32);
        let g_err_cpu = super::selftest::rel_rms(&gpu_grads, &cpu_out.grads.as_ref().unwrap().flatten());
        assert!(l_err_cpu < 1e-5, "{label}: gpu vs cpu logits rel_rms={l_err_cpu}");
        assert!(l_err_ref < 5e-4, "{label}: gpu vs f64 ref logits rel_rms={l_err_ref}");
        assert!((gpu_loss - cpu_out.loss).abs() < 1e-5, "{label}: loss gpu={gpu_loss} cpu={}", cpu_out.loss);
        assert!(g_err_cpu < 1e-5, "{label}: gpu vs cpu LoRA grads rel_rms={g_err_cpu}");
    }
}

fn pipeline_vs_sequential(variant: u32, experts: bool, devices: Vec<usize>, split: Vec<usize>) {
    let nd = devices.iter().max().unwrap() + 1;
    let nm = 4;
    let (w, mut seq) = pipe_model(variant, experts, HostBackend::new(nd), devices.clone(), split.clone(), 1);
    let data = micro_data(nm, w.config.vocab_size);
    let bs = batches(&data);
    let total: usize = data.iter().map(|d| d.1.iter().filter(|&&t| t != -100).count()).sum();
    // reference: sequential forward_backward per micro-batch, last micro-batch first
    seq.zero_grad().unwrap();
    let mut seq_loss = 0.0f64;
    let mut seq_logp = vec![Vec::new(); nm];
    for m in (0..nm).rev() {
        let o = seq
            .forward_backward(super::Input::Tokens(bs[m].tokens), Some(bs[m].targets), 1, bs[m].seq, super::TokenLoss::CrossEntropyDenom(total), false)
            .unwrap();
        seq_loss += o.loss as f64;
        seq_logp[m] = o.logp;
    }
    let seq_grads = seq.lora_grads().unwrap().flatten();
    // forward-order accumulation (different f32 summation order)
    seq.zero_grad().unwrap();
    for m in 0..nm {
        seq.forward_backward(super::Input::Tokens(bs[m].tokens), Some(bs[m].targets), 1, bs[m].seq, super::TokenLoss::CrossEntropyDenom(total), false)
            .unwrap();
    }
    let fwd_order = seq.lora_grads().unwrap().flatten();
    // pipelined, eager host backend and the randomized stream emulation (several interleavings)
    for emu_seed in [None, Some(1u64), Some(2), Some(3), Some(99)] {
        let be = match emu_seed {
            None => HostBackend::new(nd),
            Some(s) => HostBackend::new(nd).with_stream_emulation(s),
        };
        let (_, mut pg) = pipe_model(variant, experts, be, devices.clone(), split.clone(), nm);
        pg.zero_grad().unwrap();
        let o = pg.forward_backward_pipelined(&bs, super::PipeLoss::CrossEntropy).unwrap();
        let pgr = pg.lora_grads().unwrap().flatten();
        assert_eq!(pgr, seq_grads, "pipelined grads must equal reverse-order accumulation bit-for-bit (emulation {emu_seed:?})");
        assert_eq!(o.logp, seq_logp, "per-micro-batch logprobs (emulation {emu_seed:?})");
        assert!(((o.loss as f64 - seq_loss) / seq_loss).abs() < 1e-6, "loss {} vs {}", o.loss, seq_loss);
        assert!(super::selftest::rel_rms(&pgr, &fwd_order) < 1e-5);
        if emu_seed.is_some() {
            assert!(pg.backend().emulated_ops() > 100, "ops went through the stream emulation");
        }
        if nd > 1 {
            assert!(pg.backend().peer_copies.get() > 0);
        }
        // logprob hook implementing the same mean CE gives the same gradients
        pg.zero_grad().unwrap();
        let mut hook = |lp: &[f32]| -> (f32, Vec<f32>) { (-(lp.iter().map(|&x| x as f64).sum::<f64>() / total as f64) as f32, vec![-1.0 / total as f32; lp.len()]) };
        pg.forward_backward_pipelined(&bs, super::PipeLoss::Logprob(&mut hook)).unwrap();
        assert_eq!(pg.lora_grads().unwrap().flatten(), seq_grads, "logprob hook (emulation {emu_seed:?})");
    }
}

#[test]
fn pipeline_two_devices_matches_sequential() {
    pipeline_vs_sequential(0, false, vec![0, 1], vec![2, 2]);
}

#[test]
fn pipeline_expert_lora_variant1_matches_sequential() {
    pipeline_vs_sequential(1, true, vec![0, 1], vec![1, 3]);
}

#[test]
fn pipeline_same_device_and_three_partitions() {
    pipeline_vs_sequential(0, false, vec![0, 0], vec![2, 2]);
    pipeline_vs_sequential(0, true, vec![1, 0, 1], vec![1, 2, 1]);
}

#[test]
fn train_step_groups_and_estimator_with_micro_batches() {
    let nd = 2;
    let (w, mut a) = pipe_model(0, false, HostBackend::new(nd).with_stream_emulation(5), vec![0, 1], vec![2, 2], 3);
    let (_, mut b) = pipe_model(0, false, HostBackend::new(nd), vec![0, 1], vec![2, 2], 3);
    let geo = Geometry::new(&w.config, 1, 24, 7).with_micro_batches(3);
    let lora = super::selftest::test_lora_with(&w.config, 72, false);
    let est = plan::estimate(&w.config, &lora.config, &geo, &[0, 1], &[2, 2]).unwrap();
    // caches are allocated lazily by the first step: compare before training
    for d in 0..nd {
        assert_eq!(b.backend().used_bytes(d), est[d].total(), "device {d}");
    }
    let data = micro_data(7, w.config.vocab_size); // 7 micro-batches -> groups of 3 + 3 + 1
    let bs = batches(&data);
    let c = super::AdamWConfig { lr: 5e-3, ..Default::default() };
    let mut first = 0.0;
    for step in 0..3 {
        let oa = a.train_step(&bs, &c).unwrap();
        let ob = b.train_step(&bs, &c).unwrap();
        assert_eq!(oa.loss, ob.loss);
        assert_eq!(oa.grad_norm, ob.grad_norm);
        if step == 0 {
            first = oa.loss;
        } else {
            assert!(oa.loss < first);
        }
    }
    assert_eq!(a.lora().unwrap(), b.lora().unwrap());
    assert!(b.forward_backward_pipelined(&bs[..4], super::PipeLoss::CrossEntropy).is_err(), "more micro-batches than buffers");
}

#[test]
fn stream_emulation_detects_missing_dependency() {
    // producer on device 0 writes a buffer and copies it to device 1; the consumer on device 1 reads it.
    let run = |seed: u64, wait: bool| -> Vec<f32> {
        let be = HostBackend::new(2).with_stream_emulation(seed);
        be.set_device(0).unwrap();
        let a = be.alloc(64 * 4).unwrap();
        let w = be.alloc(64 * 4).unwrap();
        super::backend::upload(&be, w, &[1.0f32; 64]).unwrap();
        be.set_device(1).unwrap();
        let b = be.alloc(64 * 4).unwrap();
        let y = be.alloc(64 * 4).unwrap();
        be.memset0(b, 64 * 4).unwrap();
        be.sync().unwrap();
        be.set_device(0).unwrap();
        be.memset0(a, 64 * 4).unwrap();
        for _ in 0..4 {
            be.add_bias(a, w, 1, 64).unwrap(); // a = 4
        }
        be.copy_peer_async(b, 1, a, 0, 64 * 4).unwrap();
        let (s0, s1) = (be.device_stream(0).unwrap(), be.device_stream(1).unwrap());
        if wait {
            be.stream_wait(s1, s0).unwrap();
        }
        be.set_device(1).unwrap();
        be.copy_d2d(y, b, 64 * 4).unwrap();
        super::backend::download::<HostBackend, f32>(&be, y, 64).unwrap()
    };
    for seed in 0..20 {
        assert_eq!(run(seed, true), vec![4.0f32; 64], "with the wait every interleaving is correct");
    }
    assert!((0..40).any(|seed| run(seed, false) != vec![4.0f32; 64]), "without the wait some interleaving must expose the race");
}

// ------------------------------------------------------------------------------------- dense models (Qwen3-Dense, Llama-3, Qwen2.5)

#[test]
fn host_selftest_dense_qwen3() {
    run(SelftestOptions { variant: 2, seq: 48, lm_chunk: 16, ..Default::default() }, 1);
}

#[test]
fn host_selftest_dense_llama3_two_devices() {
    run(SelftestOptions { devices: vec![0, 1], split: Some(vec![2, 2]), variant: 3, seq: 40, lm_chunk: 11, ..Default::default() }, 2);
}

#[test]
fn host_selftest_dense_qwen2_qkv_bias() {
    run(SelftestOptions { variant: 4, seq: 40, lm_chunk: 16, ..Default::default() }, 1);
}

#[test]
fn dense_estimator_and_hsfq_feed() {
    use crate::fixture::{write_tiny_checkpoint, TinyCheckpointOpts};
    use crate::weights::{convert_hf_to_hsfq, LinearFormat, Qwen3MoeWeights};
    for variant in [2u32, 3, 4] {
        let tmp = std::env::temp_dir().join(format!("helium_gpu_dense_{}_{variant}", std::process::id()));
        let hf = tmp.join("hf");
        write_tiny_checkpoint(&hf, &super::selftest::gpu_tiny_config_json(variant), &TinyCheckpointOpts { seed: 19, ..Default::default() }).unwrap();
        let out = tmp.join("m.hsfq");
        convert_hf_to_hsfq(&hf, &out, LinearFormat::Nf4).unwrap();
        let w = Qwen3MoeWeights::load_hf_dir(&hf, LinearFormat::Nf4).unwrap();
        assert!(w.config.is_dense());
        let lora = test_lora(&w.config, 23);
        let devices = vec![0, 1];
        let split = vec![2, 2];
        let opts = GpuOptions { devices: devices.clone(), split: Some(split.clone()), max_batch: 1, max_seq: 24, lm_chunk: 0, capacities: None, micro_batches: 1 };
        let toks: Vec<u32> = (0..24).map(|i| (i * 29 % 384) as u32).collect();
        let mut a = GpuQwen3Moe::with_backend(HostBackend::new(2), &w, &lora, &opts).unwrap();
        let mut feed = super::HsfqFeed::open(&out).unwrap();
        let mut b = GpuQwen3Moe::with_feed(HostBackend::new(2), &mut feed, &lora, &opts).unwrap();
        let la = a.forward_logits(super::Input::Tokens(&toks), 1, 24).unwrap();
        let lb = b.forward_logits(super::Input::Tokens(&toks), 1, 24).unwrap();
        assert_eq!(la, lb, "dense variant {variant} hsfq feed != in-memory");
        // Memory estimator matches actual allocations byte-for-byte
        let geo = Geometry::new(&w.config, 1, 24, 0);
        let est = plan::estimate(&w.config, &lora.config, &geo, &devices, &split).unwrap();
        for d in 0..2 {
            let want: u64 = est.iter().filter(|p| p.device == d).map(|p| p.total()).sum();
            assert_eq!(a.backend().used_bytes(d), want, "dense variant {variant} device {d} estimate mismatch");
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

#[test]
fn mxfp4_hsfq_host_forward_backward_parity_and_vram_estimate() {
    use crate::fixture::{write_tiny_checkpoint, TinyCheckpointOpts};
    use crate::model::Qwen3MoeModel;
    use crate::weights::{convert_hf_to_hsfq, convert_hf_to_hsfq_serial, inspect_hsfq, LinearFormat, Qwen3MoeWeights, WeightQuantFormat};
    use super::{Input, TokenLoss};

    for variant in [0u32, 2] {
        let tmp = std::env::temp_dir().join(format!("helium_gpu_mxfp4_{}_{variant}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let hf = tmp.join("hf");
        write_tiny_checkpoint(&hf, &super::selftest::gpu_tiny_config_json(variant), &TinyCheckpointOpts { seed: 31, shards: 3, ..Default::default() }).unwrap();

        let hsfq_par = tmp.join("m_mxfp4.hsfq");
        let hsfq_ser = tmp.join("m_mxfp4_ser.hsfq");
        let hsfq_nf4 = tmp.join("m_nf4.hsfq");
        let bytes_mx = convert_hf_to_hsfq(&hf, &hsfq_par, LinearFormat::MxFp4).unwrap();
        convert_hf_to_hsfq_serial(&hf, &hsfq_ser, LinearFormat::MxFp4).unwrap();
        let bytes_nf4 = convert_hf_to_hsfq(&hf, &hsfq_nf4, LinearFormat::Nf4).unwrap();
        assert_eq!(std::fs::read(&hsfq_par).unwrap(), std::fs::read(&hsfq_ser).unwrap(), "MXFP4 parallel != serial");
        assert!(bytes_mx < bytes_nf4, "MXFP4 ({bytes_mx} B) should be smaller than NF4 ({bytes_nf4} B)");

        let info = inspect_hsfq(&hsfq_par).unwrap();
        assert_eq!(info.linear_format, LinearFormat::MxFp4);

        // Load into CPU reference and HostBackend via HsfqFeed
        let w_hsfq = Qwen3MoeWeights::load_hsfq(&hsfq_par).unwrap();
        assert_eq!(w_hsfq.linear_format, LinearFormat::MxFp4);
        let lora = test_lora(&w_hsfq.config, 37);
        let devices = vec![0, 1];
        let split = vec![w_hsfq.config.num_hidden_layers / 2, w_hsfq.config.num_hidden_layers - w_hsfq.config.num_hidden_layers / 2];
        let opts = GpuOptions { devices: devices.clone(), split: Some(split.clone()), max_batch: 1, max_seq: 16, lm_chunk: 0, capacities: None, micro_batches: 1 };

        let mut feed = super::HsfqFeed::open(&hsfq_par).unwrap();
        assert_eq!(feed.quant_format(), WeightQuantFormat::MxFp4);
        let mut gpu = GpuQwen3Moe::with_feed(HostBackend::new(2), &mut feed, &lora, &opts).unwrap();

        // VRAM estimator for MXFP4 matches actual HostBackend allocations byte-for-byte
        let geo = Geometry::new(&w_hsfq.config, 1, 16, 0);
        let est_mx = plan::estimate_quant(&w_hsfq.config, &lora.config, &geo, &devices, &split, WeightQuantFormat::MxFp4).unwrap();
        let est_nf4 = plan::estimate_quant(&w_hsfq.config, &lora.config, &geo, &devices, &split, WeightQuantFormat::Nf4).unwrap();
        for d in 0..2 {
            let want: u64 = est_mx.iter().filter(|p| p.device == d).map(|p| p.total()).sum();
            let nf4_w: u64 = est_nf4.iter().filter(|p| p.device == d).map(|p| p.weights).sum();
            let mx_w: u64 = est_mx.iter().filter(|p| p.device == d).map(|p| p.weights).sum();
            assert!(mx_w < nf4_w, "MXFP4 weight estimate ({mx_w}) should be < NF4 ({nf4_w})");
            assert_eq!(gpu.backend().used_bytes(d), want, "MXFP4 variant {variant} dev {d} estimate mismatch");
        }

        // Forward + backward parity vs CPU reference
        let toks: Vec<u32> = (0..16).map(|i| (i * 17 + 3) % w_hsfq.config.vocab_size as u32).collect();
        let tgts: Vec<i32> = toks.iter().skip(1).map(|&t| t as i32).chain(std::iter::once(-100)).collect();
        let vocab = w_hsfq.config.vocab_size;
        let cpu = Qwen3MoeModel::new(&w_hsfq, Some(&lora));
        let cpu_fwd = cpu.forward(&toks, 1, 16, false).unwrap();
        let mut x0 = Vec::with_capacity(16 * w_hsfq.config.hidden_size);
        let emb = w_hsfq.embed.to_f32();
        let h = w_hsfq.config.hidden_size;
        for &t in &toks {
            x0.extend_from_slice(&emb[t as usize * h..(t as usize + 1) * h]);
        }
        let cpu_out = cpu.forward_backward_embeds(&x0, 1, 16, &mut |logits| crate::model::cross_entropy(logits, &tgts, vocab, -100));

        let gpu_logits = gpu.forward_logits(Input::Tokens(&toks), 1, 16).unwrap();
        let mut max_logit_diff = 0.0f32;
        for (&a, &b) in gpu_logits.iter().zip(&cpu_fwd.logits) {
            max_logit_diff = max_logit_diff.max((a - b).abs());
        }
        assert!(max_logit_diff < 1e-4, "MXFP4 variant {variant} forward logit max diff {max_logit_diff}");

        gpu.zero_grad().unwrap();
        let fb = gpu.forward_backward(Input::Tokens(&toks), Some(&tgts), 1, 16, TokenLoss::CrossEntropy, false).unwrap();
        assert!((fb.loss - cpu_out.loss).abs() < 1e-4, "MXFP4 variant {variant} loss {} vs {}", fb.loss, cpu_out.loss);
        let gpu_grads = gpu.lora_grads().unwrap();
        let mut max_grad_diff = 0.0f32;
        for (gl, cl) in gpu_grads.layers.iter().zip(&cpu_out.grads.as_ref().unwrap().layers) {
            for (ga, ca) in [&gl.q, &gl.k, &gl.v, &gl.o].into_iter().zip([&cl.q, &cl.k, &cl.v, &cl.o]) {
                if let (Some(g), Some(c)) = (ga, ca) {
                    for (&x, &y) in g.a.iter().chain(&g.b).zip(c.a.iter().chain(&c.b)) {
                        max_grad_diff = max_grad_diff.max((x - y).abs());
                    }
                }
            }
        }
        assert!(max_grad_diff < 1e-3, "MXFP4 variant {variant} LoRA grad max diff {max_grad_diff}");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

#[test]
fn mxfp4_convert_load_and_generate() {
    use crate::fixture::{write_tiny_checkpoint, TinyCheckpointOpts};
    use crate::model::{KvCache, Qwen3MoeModel};
    use crate::weights::{convert_hf_to_hsfq, LinearFormat, Qwen3MoeWeights};
    use helium_core::SamplerConfig;

    let tmp = std::env::temp_dir().join(format!("helium_gpu_mxfp4_gen_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let hf = tmp.join("hf");
    write_tiny_checkpoint(&hf, &super::selftest::gpu_tiny_config_json(0), &TinyCheckpointOpts { seed: 53, ..Default::default() }).unwrap();
    let hsfq = tmp.join("model_mxfp4.hsfq");
    convert_hf_to_hsfq(&hf, &hsfq, LinearFormat::MxFp4).unwrap();

    let w = Qwen3MoeWeights::load_hsfq(&hsfq).unwrap();
    let lora = test_lora(&w.config, 7);
    let opts = GpuOptions::new(vec![0], 1, 32);
    let mut feed = super::HsfqFeed::open(&hsfq).unwrap();
    let mut gpu = GpuQwen3Moe::with_feed(HostBackend::new(1), &mut feed, &lora, &opts).unwrap();
    gpu.set_lora_enabled(false);

    let prompt_i32: Vec<i32> = vec![1, 5, 11, 23, 37];
    let prompt_u32: Vec<u32> = prompt_i32.iter().map(|&t| t as u32).collect();
    let greedy = SamplerConfig { temperature: 0.0, ..Default::default() };
    let out1 = gpu.generate_n(&prompt_i32, 1, 8, &greedy, 1, &[]).unwrap();
    let out2 = gpu.generate_n(&prompt_i32, 1, 8, &greedy, 1, &[]).unwrap();
    assert_eq!(out1[0].tokens.len(), 8);
    assert_eq!(out1[0].tokens, out2[0].tokens, "MXFP4 greedy generation must be deterministic");

    // Cross-check generated tokens against CPU Qwen3MoeModel with the exact same MXFP4 weights
    let cpu = Qwen3MoeModel::new(&w, None);
    let mut kv = KvCache::new(&w.config);
    let mut logits = cpu.forward_step(&prompt_u32, &mut kv).unwrap();
    let mut cpu_toks = Vec::new();
    let vocab = w.config.vocab_size;
    for _ in 0..8 {
        let last = &logits[logits.len() - vocab..];
        let next = last.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as i32;
        cpu_toks.push(next);
        logits = cpu.forward_step(&[next as u32], &mut kv).unwrap();
    }
    assert_eq!(out1[0].tokens, cpu_toks, "MXFP4 GPU HostBackend generation != CPU reference");
    let _ = std::fs::remove_dir_all(&tmp);
}
