//! End-to-end tests: Rust-generated HF-format tiny checkpoints → loader → optimized CPU path, cross-checked
//! against the naive f64 autodiff reference and finite differences.

use helium_moe::fixture::{
    tiny_config_json, tiny_llama3_config_json, tiny_qwen2_config_json, tiny_qwen3_dense_config_json, tiny_tensor_values, write_tiny_checkpoint,
    TinyCheckpointOpts,
};
use helium_moe::reference::RefModel;
use helium_moe::st::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, Dtype, StCollection};
use helium_moe::weights::{canonical_tensors, HfSource, WeightSource};
use helium_moe::*;
use std::path::PathBuf;

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("helium_moe_test_{}_{}", tag, std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn make_ckpt(tag: &str, variant: u32, opts: TinyCheckpointOpts) -> PathBuf {
    let d = tmpdir(tag);
    write_tiny_checkpoint(&d, &tiny_config_json(variant), &opts).unwrap();
    d
}

fn tokens_and_targets(cfg: &Qwen3MoeConfig, b: usize, t: usize, seed: u64) -> (Vec<u32>, Vec<i32>) {
    let mut rng = helium_core::Rng::new(seed);
    let toks: Vec<u32> = (0..b * t).map(|_| 3 + (rng.next_u64() % (cfg.vocab_size as u64 - 3)) as u32).collect();
    let mut tg = vec![-100i32; b * t];
    for bi in 0..b {
        for i in 0..t - 1 {
            tg[bi * t + i] = toks[bi * t + i + 1] as i32;
        }
    }
    tg[1] = -100; // an ignored position in the middle
    (toks, tg)
}

fn max_abs_diff(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| (x as f64 - y).abs()).fold(0.0, f64::max)
}

fn max_abs(b: &[f64]) -> f64 {
    b.iter().fold(0.0f64, |m, &x| m.max(x.abs()))
}

fn lora_all(cfg: &Qwen3MoeConfig, seed: u64) -> LoraSet {
    let mut l = LoraSet::new(cfg, LoraConfig { r: 4, alpha: 8.0, targets: LoraTargets::all(), rslora: false }, seed);
    // non-zero B so every gradient path is exercised
    let mut rng = helium_core::Rng::new(seed ^ 0xabc);
    l.for_each_mut(|_, a| a.b.iter_mut().for_each(|x| *x = 0.2 * rng.next_normal()));
    l
}

// ------------------------------------------------------------------------------------------- loader

#[test]
fn loader_sharded_dtypes_and_fused_experts() {
    let cfg = Qwen3MoeConfig::from_json_str(&tiny_config_json(0)).unwrap();
    let canon = canonical_tensors(&cfg);
    for (tag, dtype, shards, fused) in [
        ("bf16x2", Dtype::BF16, 2, false),
        ("f16x3", Dtype::F16, 3, false),
        ("f32x1", Dtype::F32, 1, false),
        ("bf16fused", Dtype::BF16, 2, true),
    ] {
        let d = make_ckpt(tag, 0, TinyCheckpointOpts { seed: 7, dtype, shards, fused_experts: fused });
        if shards > 1 {
            assert!(d.join("model.safetensors.index.json").exists());
            let st = StCollection::open_dir(&d).unwrap();
            assert_eq!(st.files.len(), shards, "{tag}");
        }
        let mut src = HfSource::open(&d, &cfg).unwrap();
        for (name, kind) in &canon {
            let want: Vec<f32> = tiny_tensor_values(7, name, kind, cfg.hidden_size)
                .into_iter()
                .map(|x| match dtype {
                    Dtype::BF16 => bf16_to_f32(f32_to_bf16(x)),
                    Dtype::F16 => f16_to_f32(f32_to_f16(x)),
                    _ => x,
                })
                .collect();
            let got = match kind {
                helium_moe::weights::TensorKind::Linear { out, inp } => src.linear(name, *out, *inp, LinearFormat::F32).unwrap().to_f32(),
                helium_moe::weights::TensorKind::Bf16 { rows, cols } => {
                    src.bf16_mat(name, *rows, *cols).unwrap().into_iter().map(bf16_to_f32).collect()
                }
                helium_moe::weights::TensorKind::Norm { dim } | helium_moe::weights::TensorKind::Bias { dim } => src.f32_vec(name, *dim).unwrap(),
            };
            if matches!(kind, helium_moe::weights::TensorKind::Bf16 { .. }) {
                // bf16 storage: compare after bf16 rounding of the expected value
                let w2: Vec<f32> = want.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
                assert_eq!(got, w2, "{tag} {name}");
            } else {
                assert_eq!(got, want, "{tag} {name}");
            }
        }
        src.check_all_used().unwrap();
        // full load in every format works
        for fmt in [LinearFormat::F32, LinearFormat::Bf16, LinearFormat::Nf4] {
            let w = Qwen3MoeWeights::load_hf_dir(&d, fmt).unwrap();
            assert_eq!(w.layers.len(), 4);
        }
        std::fs::remove_dir_all(&d).ok();
    }
}

#[test]
fn loader_rejects_bad_checkpoints() {
    let d = make_ckpt("bad", 0, TinyCheckpointOpts::default());
    // extra unknown tensor -> loud error
    let extra = d.join("extra.safetensors");
    helium_moe::st::write_f32_tensors(&extra, &[("model.layers.0.self_attn.q_proj.bias".into(), vec![64], vec![0.0; 64])], &Default::default()).unwrap();
    // not referenced by index.json, so the sharded loader ignores it; move to a non-indexed copy
    let d2 = tmpdir("bad2");
    write_tiny_checkpoint(&d2, &tiny_config_json(0), &TinyCheckpointOpts { shards: 1, ..Default::default() }).unwrap();
    std::fs::copy(&extra, d2.join("zz_extra.safetensors")).unwrap();
    let e = Qwen3MoeWeights::load_hf_dir(&d2, LinearFormat::Bf16).unwrap_err();
    assert!(e.contains("unexpected tensors"), "{e}");
    // missing tensor -> error
    std::fs::remove_file(d2.join("zz_extra.safetensors")).unwrap();
    let cfg_txt = tiny_config_json(0).replace("\"num_hidden_layers\": 4", "\"num_hidden_layers\": 5");
    std::fs::write(d2.join("config.json"), cfg_txt).unwrap();
    assert!(Qwen3MoeWeights::load_hf_dir(&d2, LinearFormat::Bf16).is_err());
    // shape mismatch -> error
    let cfg_txt = tiny_config_json(0).replace("\"moe_intermediate_size\": 64", "\"moe_intermediate_size\": 32");
    std::fs::write(d2.join("config.json"), cfg_txt).unwrap();
    assert!(Qwen3MoeWeights::load_hf_dir(&d2, LinearFormat::Bf16).is_err());
    // index.json pointing at a missing tensor -> error
    let idx = std::fs::read_to_string(d.join("model.safetensors.index.json")).unwrap();
    std::fs::write(d.join("model.safetensors.index.json"), idx.replace("\"weight_map\": {", "\"weight_map\": {\n    \"ghost.weight\": \"model-00001-of-00002.safetensors\",")).unwrap();
    assert!(StCollection::open_dir(&d).is_err());
    std::fs::remove_dir_all(&d).ok();
    std::fs::remove_dir_all(&d2).ok();
}

// ------------------------------------------------------------------------------------------ forward

#[test]
fn forward_matches_naive_reference() {
    for variant in [0u32, 1] {
        let d = make_ckpt(&format!("fwd{variant}"), variant, TinyCheckpointOpts::default());
        let w = Qwen3MoeWeights::load_hf_dir(&d, LinearFormat::F32).unwrap();
        let cfg = w.config.clone();
        let (b, t) = (2, 7);
        let (toks, tg) = tokens_and_targets(&cfg, b, t, 11 + variant as u64);
        let m = Qwen3MoeModel::new(&w, None);
        let out = m.forward(&toks, b, t, true).unwrap();
        let r = RefModel::new(&w).run(&toks, b, t, None, Some(&tg), true);
        assert!(r.min_router_margin > 1e-4, "fragile routing in fixture: {}", r.min_router_margin);
        assert_eq!(out.hidden.len(), cfg.num_hidden_layers + 1);
        for (i, (hm, hr)) in out.hidden.iter().zip(&r.hidden).enumerate() {
            let e = max_abs_diff(hm, hr);
            assert!(e < 2e-4 * max_abs(hr).max(1.0), "variant {variant} hidden {i}: {e}");
        }
        let e = max_abs_diff(&out.logits, &r.logits);
        assert!(e < 2e-4 * max_abs(&r.logits).max(1.0), "variant {variant} logits err {e}");
        let loss = m.lm_loss(&toks, &tg, b, t).unwrap();
        assert!((loss as f64 - r.loss).abs() < 1e-4, "{loss} vs {}", r.loss);
        // with adapters
        let lora = lora_all(&cfg, 5);
        let ml = Qwen3MoeModel::new(&w, Some(&lora));
        let outl = ml.forward(&toks, b, t, false).unwrap();
        let rl = RefModel::new(&w).run(&toks, b, t, Some(&lora), None, false);
        let e = max_abs_diff(&outl.logits, &rl.logits);
        assert!(e < 2e-4 * max_abs(&rl.logits).max(1.0), "variant {variant} lora logits err {e}");
        // the adapter changes the output
        assert!(max_abs_diff(&outl.logits, &r.logits) > 1e-2);
        std::fs::remove_dir_all(&d).ok();
    }
}

#[test]
fn bf16_and_nf4_paths() {
    let d = make_ckpt("quant", 0, TinyCheckpointOpts::default());
    let wf = Qwen3MoeWeights::load_hf_dir(&d, LinearFormat::F32).unwrap();
    let wb = Qwen3MoeWeights::load_hf_dir(&d, LinearFormat::Bf16).unwrap();
    let wq = Qwen3MoeWeights::load_hf_dir(&d, LinearFormat::Nf4).unwrap();
    assert!(wq.nbytes() < wb.nbytes());
    let cfg = wf.config.clone();
    let (b, t) = (2, 6);
    let (toks, _) = tokens_and_targets(&cfg, b, t, 3);
    let lf = Qwen3MoeModel::new(&wf, None).forward(&toks, b, t, false).unwrap().logits;
    let lb = Qwen3MoeModel::new(&wb, None).forward(&toks, b, t, false).unwrap().logits;
    // bf16 checkpoint -> bf16 storage is lossless: identical to the f32 path
    assert_eq!(lf, lb);
    // NF4 path matches the naive reference evaluated on the same dequantized weights (tight)
    let lq = Qwen3MoeModel::new(&wq, None).forward(&toks, b, t, false).unwrap().logits;
    let rq = RefModel::new(&wq).run(&toks, b, t, None, None, false);
    assert!(max_abs_diff(&lq, &rq.logits) < 2e-4 * max_abs(&rq.logits).max(1.0));
    // ... and is loosely close to the unquantized model
    let num: f64 = lq.iter().zip(&lf).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    let den: f64 = lf.iter().map(|a| (*a as f64).powi(2)).sum();
    let rel = (num / den).sqrt();
    eprintln!("NF4 vs bf16 relative logit RMS error: {rel:.4}");
    assert!(rel < 0.35, "NF4 logits too far from bf16: {rel}");
    let arg = |l: &[f32], i: usize| (0..cfg.vocab_size).max_by(|&x, &y| l[i * cfg.vocab_size + x].total_cmp(&l[i * cfg.vocab_size + y])).unwrap();
    let agree = (0..b * t).filter(|&i| arg(&lq, i) == arg(&lf, i)).count();
    eprintln!("NF4 vs bf16 argmax agreement {agree}/{}", b * t);
    std::fs::remove_dir_all(&d).ok();
}

// ---------------------------------------------------------------------------------------- gradients

fn rel_err(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

#[test]
fn lora_grads_and_dx_match_reference() {
    for (variant, fmt) in [(0u32, LinearFormat::F32), (1, LinearFormat::F32), (0, LinearFormat::Nf4)] {
        let d = make_ckpt(&format!("grad{variant}{}", fmt.name()), variant, TinyCheckpointOpts::default());
        let w = Qwen3MoeWeights::load_hf_dir(&d, fmt).unwrap();
        let cfg = w.config.clone();
        let (b, t) = (2, 6);
        let (toks, tg) = tokens_and_targets(&cfg, b, t, 21);
        let lora = lora_all(&cfg, 9);
        let m = Qwen3MoeModel::new(&w, Some(&lora));
        let out = m.lm_loss_and_grads(&toks, &tg, b, t).unwrap();
        let r = RefModel::new(&w).run(&toks, b, t, Some(&lora), Some(&tg), false);
        assert!(r.min_router_margin > 1e-4, "fragile routing: {}", r.min_router_margin);
        assert!((out.loss as f64 - r.loss).abs() < 1e-4, "loss {} vs {}", out.loss, r.loss);
        let gm = out.grads.unwrap().flatten();
        let gr = r.grads.unwrap().flatten();
        let e = rel_err(&gm, &gr);
        assert!(e < 2e-3, "variant {variant} {fmt:?}: LoRA grad rel err {e}");
        // per-module check (catches a wrong small module hidden by large ones)
        let mut gm_mods = Vec::new();
        out_grads_by_module(&m, &toks, &tg, b, t, &mut gm_mods);
        let rset = RefModel::new(&w).run(&toks, b, t, Some(&lora), Some(&tg), false).grads.unwrap();
        for (name, g) in gm_mods {
            let rr = rset.get(&name).unwrap();
            let (ga, ra) = (g.a.clone(), rr.a.clone());
            let (gb, rb) = (g.b.clone(), rr.b.clone());
            let nrm: f64 = ra.iter().chain(&rb).map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            if nrm < 1e-6 {
                // unrouted expert: both must be exactly zero
                assert!(ga.iter().chain(&gb).all(|&x| x == 0.0), "{name}: expected zero grads");
                continue;
            }
            let e = rel_err(&[ga, gb].concat(), &[ra, rb].concat());
            assert!(e < 5e-3, "variant {variant} {name}: rel err {e}");
        }
        let de: Vec<f32> = r.d_embeds.iter().map(|&x| x as f32).collect();
        let e = rel_err(&out.d_embeds, &de);
        assert!(e < 2e-3, "variant {variant}: dX rel err {e}");
        std::fs::remove_dir_all(&d).ok();
    }
}

fn out_grads_by_module(m: &Qwen3MoeModel, toks: &[u32], tg: &[i32], b: usize, t: usize, out: &mut Vec<(String, LoraAdapter)>) {
    let g = m.lm_loss_and_grads(toks, tg, b, t).unwrap().grads.unwrap();
    g.for_each(|n, a| out.push((n, a.clone())));
}

/// Validate the naive reference's own tape against f64 central finite differences.
#[test]
fn reference_tape_matches_finite_differences() {
    let d = make_ckpt("reffd", 0, TinyCheckpointOpts::default());
    let w = Qwen3MoeWeights::load_hf_dir(&d, LinearFormat::F32).unwrap();
    let cfg = w.config.clone();
    let (b, t) = (1, 5);
    let (toks, tg) = tokens_and_targets(&cfg, b, t, 4);
    let lora = lora_all(&cfg, 3);
    let rm = RefModel::new(&w);
    let base = rm.run(&toks, b, t, Some(&lora), Some(&tg), false);
    let g = base.grads.unwrap();
    let probes = [
        ("model.layers.0.self_attn.q_proj", true, 5),
        ("model.layers.0.mlp.down_proj", false, 17),
        ("model.layers.2.self_attn.k_proj", false, 3),
        ("model.layers.3.self_attn.o_proj", true, 100),
    ];
    // add the most-used expert of layer 1 (its grads are non-zero)
    let mut best = (String::new(), 0.0f64);
    g.for_each(|n, a| {
        if n.contains("layers.1.mlp.experts.") && n.ends_with("gate_proj") {
            let s: f64 = a.b.iter().map(|x| (*x as f64).abs()).sum();
            if s > best.1 {
                best = (n, s);
            }
        }
    });
    let mut all: Vec<(String, bool, usize)> = probes.iter().map(|(n, a, i)| (n.to_string(), *a, *i)).collect();
    all.push((best.0.clone(), true, 7));
    all.push((best.0.replace("gate_proj", "down_proj"), false, 2));
    for (name, is_a, idx) in all {
        let eps = 1e-4f32;
        // f32 parameter storage: returns (loss, actually-applied perturbation)
        let f = |delta: f32| {
            let mut l2 = lora.clone();
            let a = l2.get_mut(&name).unwrap();
            let slot = if is_a { &mut a.a[idx] } else { &mut a.b[idx] };
            let old = *slot;
            *slot = old + delta;
            let applied = (*slot as f64) - (old as f64);
            (rm.run(&toks, b, t, Some(&l2), Some(&tg), false).loss, applied)
        };
        let ((lp, dp), (lm, dm)) = (f(eps), f(-eps));
        let fd = (lp - lm) / (dp - dm);
        let ga = g.get(&name).unwrap();
        let an = if is_a { ga.a[idx] } else { ga.b[idx] } as f64;
        assert!((fd - an).abs() < 1e-4 * an.abs().max(1e-2), "{name} {is_a} {idx}: fd {fd} tape {an}");
    }
    std::fs::remove_dir_all(&d).ok();
}

/// Finite differences directly on the optimized f32 path (LoRA params and input embeddings).
#[test]
fn optimized_path_matches_finite_differences() {
    let d = make_ckpt("mainfd", 1, TinyCheckpointOpts::default());
    let w = Qwen3MoeWeights::load_hf_dir(&d, LinearFormat::F32).unwrap();
    let cfg = w.config.clone();
    let (b, t) = (1, 6);
    let (toks, tg) = tokens_and_targets(&cfg, b, t, 8);
    let lora = lora_all(&cfg, 12);
    let m = Qwen3MoeModel::new(&w, Some(&lora));
    let out = m.lm_loss_and_grads(&toks, &tg, b, t).unwrap();
    let g = out.grads.unwrap();
    let mut checked = 0;
    let mut names = Vec::new();
    g.for_each(|n, a| {
        let s: f32 = a.b.iter().map(|x| x.abs()).sum();
        if s > 0.0 {
            names.push(n);
        }
    });
    for name in names.iter().step_by(7) {
        for (is_a, idx) in [(true, 1usize), (false, 0usize)] {
            let ga = g.get(name).unwrap();
            let an = if is_a { ga.a[idx] } else { ga.b[idx] } as f64;
            if an.abs() < 1e-3 {
                continue;
            }
            let eps = 2e-2f32; // f32 loss rounding (~3e-7) dominates below ~1e-2
            let f = |delta: f32| {
                let mut l2 = lora.clone();
                let a = l2.get_mut(name).unwrap();
                if is_a { a.a[idx] += delta } else { a.b[idx] += delta }
                Qwen3MoeModel::new(&w, Some(&l2)).lm_loss(&toks, &tg, b, t).unwrap() as f64
            };
            let fd = (f(eps) - f(-eps)) / (2.0 * eps as f64);
            assert!((fd - an).abs() < 3e-2 * an.abs() + 5e-4, "{name} {is_a}: fd {fd} analytic {an}");
            checked += 1;
        }
    }
    assert!(checked >= 6, "only {checked} probes");
    // dX
    let x0 = m.embed(&toks).unwrap();
    let v = cfg.vocab_size;
    for idx in [0usize, 70, 200, 333] {
        let an = out.d_embeds[idx] as f64;
        let eps = 2e-2f32; // f32 loss rounding (~3e-7) dominates below ~1e-2
        let f = |delta: f32| {
            let mut x = x0.clone();
            x[idx] += delta;
            let lg = m.forward_embeds(&x, b, t, false).logits;
            cross_entropy(&lg, &tg, v, -100).0 as f64
        };
        let fd = (f(eps) - f(-eps)) / (2.0 * eps as f64);
        assert!((fd - an).abs() < 2e-2 * an.abs() + 2e-4, "dX[{idx}]: fd {fd} analytic {an}");
    }
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn training_reduces_loss() {
    let d = make_ckpt("train", 0, TinyCheckpointOpts::default());
    let w = Qwen3MoeWeights::load_hf_dir(&d, LinearFormat::Nf4).unwrap();
    let cfg = w.config.clone();
    let (b, t) = (2, 8);
    let (toks, tg) = tokens_and_targets(&cfg, b, t, 99);
    let mut lora = LoraSet::new(&cfg, LoraConfig { r: 8, alpha: 16.0, targets: LoraTargets::default(), rslora: false }, 1);
    let mut opt = LoraAdamW::new(&lora);
    let l0 = Qwen3MoeModel::new(&w, Some(&lora)).lm_loss(&toks, &tg, b, t).unwrap();
    for _ in 0..30 {
        let g = Qwen3MoeModel::new(&w, Some(&lora)).lm_loss_and_grads(&toks, &tg, b, t).unwrap().grads.unwrap();
        opt.step(&mut lora, &g, 1e-2, 0.9, 0.999, 1e-8, 0.0);
    }
    let l1 = Qwen3MoeModel::new(&w, Some(&lora)).lm_loss(&toks, &tg, b, t).unwrap();
    eprintln!("loss {l0} -> {l1}");
    assert!(l1 < l0 * 0.7, "loss did not drop: {l0} -> {l1}");
    std::fs::remove_dir_all(&d).ok();
}

// ---------------------------------------------------------------------------------------- KV cache

#[test]
fn kv_cache_matches_full_forward_and_greedy() {
    for variant in [0u32, 1] {
        let d = make_ckpt(&format!("kv{variant}"), variant, TinyCheckpointOpts::default());
        let w = Qwen3MoeWeights::load_hf_dir(&d, LinearFormat::Nf4).unwrap();
        let cfg = w.config.clone();
        let v = cfg.vocab_size;
        let lora = lora_all(&cfg, 2);
        let m = Qwen3MoeModel::new(&w, Some(&lora));
        let (toks, _) = tokens_and_targets(&cfg, 1, 10, 5);
        let full = m.forward(&toks, 1, 10, false).unwrap().logits;
        // prefill 4, then 1 token at a time, then a chunk of 3
        let mut cache = KvCache::new(&cfg);
        let mut inc = m.forward_step(&toks[..4], &mut cache).unwrap();
        for i in 4..7 {
            inc.extend(m.forward_step(&toks[i..i + 1], &mut cache).unwrap());
        }
        inc.extend(m.forward_step(&toks[7..], &mut cache).unwrap());
        assert_eq!(cache.len, 10);
        let e = inc.iter().zip(&full).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(e < 1e-4, "variant {variant}: KV vs full max diff {e}");
        // greedy generation == iterated full-forward argmax
        let prompt = &toks[..5];
        let greedy = helium_core::SamplerConfig { temperature: 0.0, ..Default::default() };
        let generated = m.generate(prompt, 8, &greedy, 0, &[]).unwrap();
        let mut seq = prompt.to_vec();
        for _ in 0..8 {
            let lg = m.forward(&seq, 1, seq.len(), false).unwrap().logits;
            let last = &lg[(seq.len() - 1) * v..];
            let am = (0..v).max_by(|&x, &y| last[x].total_cmp(&last[y]).then(y.cmp(&x))).unwrap();
            seq.push(am as u32);
        }
        assert_eq!(generated, seq[5..].to_vec(), "variant {variant}");
        // sampling path runs and is deterministic per seed
        let s = helium_core::SamplerConfig::default();
        assert_eq!(m.generate(prompt, 6, &s, 42, &[]).unwrap(), m.generate(prompt, 6, &s, 42, &[]).unwrap());
        std::fs::remove_dir_all(&d).ok();
    }
}

// ---------------------------------------------------------------------------------- formats / adapters

#[test]
fn hsfq_convert_roundtrip() {
    let d = make_ckpt("hsfq", 1, TinyCheckpointOpts { fused_experts: true, ..Default::default() });
    for fmt in [LinearFormat::Nf4, LinearFormat::Bf16] {
        let out = d.join(format!("model.{}.hsfq", fmt.name()));
        let bytes = convert_hf_to_hsfq(&d, &out, fmt).unwrap();
        assert!(bytes > 0);
        let a = Qwen3MoeWeights::load_hf_dir(&d, fmt).unwrap();
        let b = Qwen3MoeWeights::load_hsfq(&out).unwrap();
        assert_eq!(a.config, b.config);
        assert_eq!(a.nbytes(), b.nbytes());
        let (toks, _) = tokens_and_targets(&a.config, 1, 6, 1);
        let la = Qwen3MoeModel::new(&a, None).forward(&toks, 1, 6, false).unwrap().logits;
        let lb = Qwen3MoeModel::new(&b, None).forward(&toks, 1, 6, false).unwrap().logits;
        assert_eq!(la, lb);
        if fmt == LinearFormat::Nf4 {
            // codes identical bit for bit
            let (WeightStore::Nf4(qa), WeightStore::Nf4(qb)) = (&a.layers[1].attn.q_proj.w, &b.layers[1].attn.q_proj.w) else { panic!() };
            assert_eq!(qa, qb);
            // the file is a valid safetensors with the documented names
            let f = helium_moe::st::StFile::open(&out).unwrap();
            let i = f.info("model.layers.1.mlp.experts.3.down_proj.weight.nf4").unwrap();
            assert_eq!(i.shape, vec![64, 32]);
            assert_eq!(f.info("model.layers.1.mlp.experts.3.down_proj.weight.absmax").unwrap().shape, vec![64, 1]);
            assert_eq!(f.info("model.layers.1.mlp.gate.weight").unwrap().dtype, Dtype::BF16);
        }
    }
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn adapter_save_load_and_peft_roundtrip() {
    let cfg = Qwen3MoeConfig::from_json_str(&tiny_config_json(0)).unwrap();
    let d = tmpdir("adapter");
    for (targets, rslora) in [(LoraTargets::default(), false), (LoraTargets::all(), true)] {
        let mut lora = LoraSet::new(&cfg, LoraConfig { r: 4, alpha: 16.0, targets: targets.clone(), rslora }, 77);
        assert_eq!(lora.config.scale(), if rslora { 8.0 } else { 4.0 });
        lora.for_each_mut(|_, a| a.b.iter_mut().enumerate().for_each(|(i, x)| *x = i as f32 * 1e-3));
        // Helium format with optimizer state
        let mut opt = LoraAdamW::new(&lora);
        let g = lora.clone();
        opt.step(&mut lora, &g, 1e-3, 0.9, 0.999, 1e-8, 0.01);
        let p = d.join("adapter.safetensors");
        lora.save(&p, Some(&opt)).unwrap();
        let (l2, o2) = LoraSet::load(&p, &cfg).unwrap();
        assert_eq!(l2, lora);
        assert_eq!(o2.unwrap(), opt);
        lora.save(&p, None).unwrap();
        let (l3, o3) = LoraSet::load(&p, &cfg).unwrap();
        assert_eq!(l3, lora);
        assert!(o3.is_none());
        // PEFT export / import
        let pd = d.join("peft");
        lora.export_peft(&pd, "Qwen/Qwen3-30B-A3B").unwrap();
        let cfg_txt = std::fs::read_to_string(pd.join("adapter_config.json")).unwrap();
        let j = helium_core::json::parse_json(&cfg_txt).unwrap();
        assert_eq!(j.get("peft_type").unwrap().as_str(), Some("LORA"));
        assert_eq!(j.get("r").unwrap().as_usize(), Some(4));
        assert_eq!(j.get("lora_alpha").unwrap().as_f64(), Some(16.0));
        assert_eq!(j.get("use_rslora").unwrap().as_bool(), Some(rslora));
        let st = helium_moe::st::StFile::open(&pd.join("adapter_model.safetensors")).unwrap();
        assert!(st.info("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight").is_some());
        assert_eq!(st.info("base_model.model.model.layers.3.self_attn.o_proj.lora_B.weight").unwrap().shape, vec![64, 4]);
        if targets.experts {
            assert!(st.info("base_model.model.model.layers.1.mlp.experts.7.down_proj.lora_A.weight").is_some());
            assert!(st.info("base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight").is_some());
            let tm = j.get("target_modules").unwrap().as_str().unwrap().to_string();
            assert_eq!(tm, r"^model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj|mlp\.experts\.\d+\.(gate|up|down)_proj)$");
        } else {
            let tm: Vec<&str> = j.get("target_modules").unwrap().as_arr().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
            assert_eq!(tm, vec!["q_proj", "k_proj", "v_proj", "o_proj"]);
        }
        let back = LoraSet::import_peft(&pd, &cfg).unwrap();
        assert_eq!(back, lora);
        back.validate(&cfg).unwrap();
    }
    // rsLoRA scaling (alpha / sqrt(r)) round-trips through both Helium and PEFT formats
    let mut rs = LoraSet::new(&cfg, LoraConfig { r: 16, alpha: 32.0, targets: LoraTargets::default(), rslora: true }, 99);
    assert!((rs.config.scale() - 8.0).abs() < 1e-6, "rsLoRA scale should be 32/sqrt(16)=8, got {}", rs.config.scale());
    rs.for_each_mut(|_, a| a.b.iter_mut().enumerate().for_each(|(i, x)| *x = (i % 5) as f32 * 1e-3));
    let rsp = d.join("rslora_adapter.safetensors");
    rs.save(&rsp, None).unwrap();
    let (rs2, _) = LoraSet::load(&rsp, &cfg).unwrap();
    assert_eq!(rs2, rs);
    assert!(rs2.config.rslora);
    let rspd = d.join("rslora_peft");
    rs.export_peft(&rspd, "Qwen/Qwen3-30B-A3B").unwrap();
    let rs_cfg = std::fs::read_to_string(rspd.join("adapter_config.json")).unwrap();
    assert!(rs_cfg.contains("\"use_rslora\": true"));
    let rs_back = LoraSet::import_peft(&rspd, &cfg).unwrap();
    assert_eq!(rs_back, rs);
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn dense_models_forward_finite_diff_and_hsfq_roundtrip() {
    let cases = [
        ("qwen3_dense", tiny_qwen3_dense_config_json(), true, false, false),
        ("llama3_dense", tiny_llama3_config_json(), false, false, false),
        ("qwen2_dense", tiny_qwen2_config_json(), false, true, false),
    ];
    for (tag, cfg_json, expect_qk_norm, expect_qkv_bias, expect_o_bias) in cases {
        let d = tmpdir(tag);
        write_tiny_checkpoint(&d, &cfg_json, &TinyCheckpointOpts { seed: 42, shards: 2, ..Default::default() }).unwrap();

        // 1. Config + CPU forward vs f64 autodiff reference
        let wf = Qwen3MoeWeights::load_hf_dir(&d, LinearFormat::F32).unwrap();
        let cfg = wf.config.clone();
        assert!(cfg.is_dense(), "{tag}");
        assert_eq!(cfg.num_experts, 0, "{tag}");
        assert_eq!(cfg.has_qk_norm, expect_qk_norm, "{tag}");
        assert_eq!(cfg.has_qkv_bias(), expect_qkv_bias, "{tag}");
        assert_eq!(cfg.has_o_bias(), expect_o_bias, "{tag}");
        assert_eq!(wf.layers[0].attn.q_norm.is_some(), expect_qk_norm, "{tag}");
        assert_eq!(wf.layers[0].attn.k_norm.is_some(), expect_qk_norm, "{tag}");
        assert_eq!(wf.layers[0].attn.q_proj.bias.is_some(), expect_qkv_bias, "{tag}");
        assert_eq!(wf.layers[0].attn.o_proj.bias.is_some(), expect_o_bias, "{tag}");

        let (b, t) = (2, 5);
        let (toks, tg) = tokens_and_targets(&cfg, b, t, 101);
        let lora = lora_all(&cfg, 17);
        let m = Qwen3MoeModel::new(&wf, Some(&lora));
        let out = m.forward(&toks, b, t, true).unwrap();
        let r = RefModel::new(&wf).run(&toks, b, t, Some(&lora), Some(&tg), true);
        let e = max_abs_diff(&out.logits, &r.logits);
        assert!(e < 2e-4 * max_abs(&r.logits).max(1.0), "{tag} logits err {e}");

        // 2. Analytic grads vs f64 autodiff reference AND central finite differences (LoRA q,k,v,o,mlp + d_embeds)
        let tr = m.lm_loss_and_grads(&toks, &tg, b, t).unwrap();
        let grads = tr.grads.unwrap();
        let r_grads = r.grads.unwrap();
        assert!(rel_err(&grads.flatten(), &r_grads.flatten()) < 2e-3, "{tag} grads vs ref");
        let r_de: Vec<f32> = r.d_embeds.iter().map(|&x| x as f32).collect();
        assert!(rel_err(&tr.d_embeds, &r_de) < 2e-3, "{tag} d_embeds vs ref");

        let eps = 1e-2f32; // f32 loss rounding (~3e-7) dominates below ~1e-2
        for module in [
            "model.layers.0.self_attn.q_proj",
            "model.layers.1.self_attn.k_proj",
            "model.layers.2.self_attn.v_proj",
            "model.layers.3.self_attn.o_proj",
            "model.layers.0.mlp.gate_proj",
            "model.layers.1.mlp.up_proj",
            "model.layers.2.mlp.down_proj",
        ] {
            let ga = grads.get(module).unwrap();
            for (is_b, idx) in [(false, 3usize), (true, 5usize)] {
                let mut lp = lora.clone();
                let mut lm = lora.clone();
                if is_b {
                    lp.get_mut(module).unwrap().b[idx] += eps;
                    lm.get_mut(module).unwrap().b[idx] -= eps;
                } else {
                    lp.get_mut(module).unwrap().a[idx] += eps;
                    lm.get_mut(module).unwrap().a[idx] -= eps;
                }
                let loss_p = Qwen3MoeModel::new(&wf, Some(&lp)).lm_loss(&toks, &tg, b, t).unwrap();
                let loss_m = Qwen3MoeModel::new(&wf, Some(&lm)).lm_loss(&toks, &tg, b, t).unwrap();
                let fd = (loss_p - loss_m) / (2.0 * eps);
                let an = if is_b { ga.b[idx] } else { ga.a[idx] };
                let diff = (fd - an).abs();
                let scale = fd.abs().max(an.abs()).max(1e-2);
                assert!(diff < 2e-2 * scale, "{tag} {module} is_b={is_b} idx={idx}: an={an} fd={fd}");
            }
        }
        // d_embeds finite-difference spot check
        let x0 = m.embed(&toks).unwrap();
        for idx in [0usize, 17, 63] {
            let mut xp = x0.clone();
            let mut xm = x0.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let lp_out = m.forward_embeds(&xp, b, t, false);
            let lm_out = m.forward_embeds(&xm, b, t, false);
            let (loss_p, _) = cross_entropy(&lp_out.logits, &tg, cfg.vocab_size, -100);
            let (loss_m, _) = cross_entropy(&lm_out.logits, &tg, cfg.vocab_size, -100);
            let fd = (loss_p - loss_m) / (2.0 * eps);
            let an = tr.d_embeds[idx];
            let diff = (fd - an).abs();
            let scale = fd.abs().max(an.abs()).max(1e-2);
            assert!(diff < 2e-2 * scale, "{tag} d_embeds[{idx}]: an={an} fd={fd}");
        }

        // 3. .hsfq NF4 convert roundtrip
        let hsfq_path = d.join("model.hsfq");
        convert_hf_to_hsfq(&d, &hsfq_path, LinearFormat::Nf4).unwrap();
        let w_hf = Qwen3MoeWeights::load_hf_dir(&d, LinearFormat::Nf4).unwrap();
        let w_hsfq = Qwen3MoeWeights::load_hsfq(&hsfq_path).unwrap();
        assert_eq!(w_hf.config, w_hsfq.config, "{tag} config roundtrip");
        assert_eq!(w_hf.nbytes(), w_hsfq.nbytes(), "{tag} nbytes roundtrip");
        let l_hf = Qwen3MoeModel::new(&w_hf, Some(&lora)).forward(&toks, b, t, false).unwrap().logits;
        let l_hsfq = Qwen3MoeModel::new(&w_hsfq, Some(&lora)).forward(&toks, b, t, false).unwrap().logits;
        assert_eq!(l_hf, l_hsfq, "{tag} NF4 .hsfq logits mismatch");

        let st = helium_moe::st::StFile::open(&hsfq_path).unwrap();
        assert_eq!(st.info("model.layers.0.self_attn.q_norm.weight").is_some(), expect_qk_norm, "{tag} q_norm in hsfq");
        assert_eq!(st.info("model.layers.0.self_attn.q_proj.bias").is_some(), expect_qkv_bias, "{tag} q_proj.bias in hsfq");
        assert_eq!(st.info("model.layers.0.self_attn.o_proj.bias").is_some(), expect_o_bias, "{tag} o_proj.bias in hsfq");
        assert!(st.info("model.layers.0.mlp.gate_proj.weight.nf4").is_some(), "{tag} dense mlp in hsfq");
        assert!(st.info("model.layers.0.mlp.gate.weight").is_none(), "{tag} no router in dense hsfq");

        std::fs::remove_dir_all(&d).ok();
    }
}
