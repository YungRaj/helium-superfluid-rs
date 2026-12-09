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
        let opts = GpuOptions { devices: devices.clone(), split: Some(split.clone()), max_batch: 2, max_seq: 48, lm_chunk: 0, capacities: None };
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
    let opts = GpuOptions { devices: vec![0, 1], split: None, max_batch: 1, max_seq: 32, lm_chunk: 0, capacities: Some(caps) };
    let g = GpuQwen3Moe::with_backend(be, &w, &lora, &opts).unwrap();
    assert_eq!(g.partitions().iter().map(|p| p.1.len()).collect::<Vec<_>>(), split);
    // a device that is far too small fails cleanly
    let be = HostBackend::with_capacities(vec![one / 4]);
    let opts = GpuOptions { devices: vec![0], split: Some(vec![4]), max_batch: 1, max_seq: 32, lm_chunk: 0, capacities: None };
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
        let opts = GpuOptions { devices: vec![0, 1], split: Some(vec![2, 2]), max_batch: 1, max_seq: 24, lm_chunk: 0, capacities: None };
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
    let opts = GpuOptions { devices, split: Some(split), max_batch, max_seq, lm_chunk: 2, capacities: None };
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
    let opts = GpuOptions { devices: vec![0], split: None, max_batch: 1, max_seq: 64, lm_chunk: 0, capacities: None };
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
        let opts = GpuOptions { devices: vec![0, 1], split: Some(vec![1, 3]), max_batch: 2, max_seq: 24, lm_chunk: 0, capacities: None };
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
    let opts = GpuOptions { devices: vec![0, 1], split: Some(vec![2, 2]), max_batch: 1, max_seq: 16, lm_chunk: 0, capacities: None };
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
