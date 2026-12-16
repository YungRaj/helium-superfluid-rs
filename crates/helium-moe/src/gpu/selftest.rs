//! End-to-end self-test of the GPU trainer against the CPU reference model (`crate::model`), on a tiny random
//! Qwen3-MoE whose shapes satisfy the GPU kernel constraints (head_dim 64/128, dims multiple of 64).
//! Runs on any [`Backend`]: the host emulation (in `cargo test`, tight f32 tolerances) or CUDA (on a pod, bf16
//! tolerances), with any device placement, e.g. a forced 2-way layer split on a single GPU.

use super::backend::Backend;
use super::trainer::{check_supported, AdamWConfig, GpuOptions, GpuQwen3Moe, Input, TokenLoss};
use crate::fixture::{write_tiny_checkpoint, TinyCheckpointOpts};
use crate::lora::{LoraAdamW, LoraConfig, LoraSet, LoraTargets};
use crate::model::{cross_entropy, Qwen3MoeModel};
use crate::weights::{LinearFormat, Qwen3MoeWeights};

/// Tiny GPU-compatible config:
/// - Variant 0: Qwen3-MoE (4 layers, layer 0 dense via `mlp_only_layers`, hidden 128, 4/2 heads of dim 64, 8 experts top-2).
/// - Variant 1: Qwen3-MoE (2/1 heads of dim 128, `norm_topk_prob=false`, tied embeddings, attention bias, `decoder_sparse_step=2`).
/// - Variant 2: Qwen3-Dense (`model_type="qwen3"`, `has_qk_norm=true`, 4 dense layers, 4/2 heads of dim 64, untied, no bias).
/// - Variant 3: Llama-3 (`model_type="llama"`, `has_qk_norm=false`, 4 dense layers, 2/1 heads of dim 128, untied, no bias).
/// - Variant 4: Qwen2.5 (`model_type="qwen2"`, `has_qk_norm=false`, 4 dense layers, 4/2 heads of dim 64, QKV bias without `o_proj` bias).
pub fn gpu_tiny_config_json(variant: u32) -> String {
    match variant {
        2 => r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "vocab_size": 384, "hidden_size": 128,
  "intermediate_size": 256, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
  "head_dim": 64, "hidden_act": "silu", "rms_norm_eps": 1e-06, "rope_theta": 10000.0, "rope_scaling": null,
  "max_position_embeddings": 512, "tie_word_embeddings": false, "attention_bias": false, "attention_dropout": 0.0,
  "use_sliding_window": false, "sliding_window": null, "bos_token_id": 1, "eos_token_id": 2, "torch_dtype": "bfloat16"}"#
            .to_string(),
        3 => r#"{"architectures": ["LlamaForCausalLM"], "model_type": "llama", "vocab_size": 384, "hidden_size": 128,
  "intermediate_size": 256, "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
  "head_dim": 128, "hidden_act": "silu", "rms_norm_eps": 1e-05, "rope_theta": 500000.0, "rope_scaling": null,
  "max_position_embeddings": 512, "tie_word_embeddings": false, "attention_bias": false, "mlp_bias": false,
  "bos_token_id": 1, "eos_token_id": 2, "torch_dtype": "bfloat16"}"#
            .to_string(),
        4 => r#"{"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "vocab_size": 384, "hidden_size": 128,
  "intermediate_size": 256, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
  "head_dim": 64, "hidden_act": "silu", "rms_norm_eps": 1e-06, "rope_theta": 1000000.0,
  "max_position_embeddings": 512, "tie_word_embeddings": false, "use_sliding_window": false,
  "bos_token_id": 1, "eos_token_id": 2, "torch_dtype": "bfloat16"}"#
            .to_string(),
        _ => {
            let (heads, kv, hd, norm_topk, tie, bias, step, mlp_only) = match variant {
                0 => (4, 2, 64, true, false, false, 1, "[0]"),
                _ => (2, 1, 128, false, true, true, 2, "[]"),
            };
            format!(
                r#"{{"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "vocab_size": 384, "hidden_size": 128,
  "intermediate_size": 256, "moe_intermediate_size": 64, "num_hidden_layers": 4, "num_attention_heads": {heads},
  "num_key_value_heads": {kv}, "head_dim": {hd}, "hidden_act": "silu", "num_experts": 8, "num_experts_per_tok": 2,
  "norm_topk_prob": {norm_topk}, "decoder_sparse_step": {step}, "mlp_only_layers": {mlp_only}, "rms_norm_eps": 1e-06,
  "rope_theta": 10000.0, "rope_scaling": null, "max_position_embeddings": 512, "tie_word_embeddings": {tie},
  "attention_bias": {bias}, "attention_dropout": 0.0, "use_sliding_window": false, "sliding_window": null,
  "router_aux_loss_coef": 0.001, "bos_token_id": 1, "eos_token_id": 2, "torch_dtype": "bfloat16"}}"#
            )
        }
    }
}

/// Write the tiny checkpoint (real HF layout, sharded BF16) to a temp dir and load it with NF4 linears.
pub fn gpu_tiny_weights(variant: u32, seed: u64) -> Result<Qwen3MoeWeights, String> {
    let json = gpu_tiny_config_json(variant);
    let dir = std::env::temp_dir().join(format!("helium_gpu_tiny_{}_{variant}_{seed}_{}", std::process::id(), unique()));
    write_tiny_checkpoint(&dir, &json, &TinyCheckpointOpts { seed, ..Default::default() })?;
    let w = Qwen3MoeWeights::load_hf_dir(&dir, LinearFormat::Nf4);
    let _ = std::fs::remove_dir_all(&dir);
    let w = w?;
    check_supported(&w.config)?;
    Ok(w)
}

fn unique() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static C: AtomicU64 = AtomicU64::new(0);
    C.fetch_add(1, Ordering::Relaxed)
}

/// Self-test options.
#[derive(Clone, Debug)]
pub struct SelftestOptions {
    pub devices: Vec<usize>,
    pub split: Option<Vec<usize>>,
    pub variant: u32,
    pub seed: u64,
    pub batch: usize,
    pub seq: usize,
    /// lm_head chunk (small values exercise the chunk loop).
    pub lm_chunk: usize,
    /// Also train per-expert LoRA adapters (gate/up/down of every expert).
    pub expert_lora: bool,
}

impl Default for SelftestOptions {
    fn default() -> Self {
        Self { devices: vec![0], split: None, variant: 0, seed: 7, batch: 2, seq: 72, lm_chunk: 40, expert_lora: false }
    }
}

/// One comparison: `err` must be < `tol`.
#[derive(Clone, Debug)]
pub struct Check {
    pub name: String,
    pub err: f64,
    pub tol: f64,
}

#[derive(Clone, Debug)]
pub struct SelftestReport {
    pub backend: String,
    pub partitions: Vec<(usize, std::ops::Range<usize>)>,
    pub checks: Vec<Check>,
}

impl SelftestReport {
    pub fn passed(&self) -> bool {
        self.checks.iter().all(|c| c.err < c.tol)
    }
    pub fn format(&self) -> String {
        let mut s = format!("backend: {}\npartitions (device, layers): {:?}\n", self.backend, self.partitions);
        for c in &self.checks {
            s += &format!("  {:<34} err {:.3e}  tol {:.1e}  {}\n", c.name, c.err, c.tol, if c.err < c.tol { "OK" } else { "FAIL" });
        }
        s += if self.passed() { "ALL PASSED\n" } else { "SOME CHECKS FAILED\n" };
        s
    }
}

/// ||a - b||_2 / ||b||_2 (relative RMS error).
pub fn rel_rms(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "rel_rms: length mismatch");
    let (mut d, mut n) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        d += (x as f64 - y as f64).powi(2);
        n += (y as f64).powi(2);
    }
    if n == 0.0 {
        return d.sqrt();
    }
    (d / n).sqrt()
}

fn lcg(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f64 / (1u64 << 24) as f64 * 2.0 - 1.0) as f32
    }
}

/// Adapters with non-zero B so every LoRA gradient (incl. dA) is exercised.
pub fn test_lora(cfg: &crate::Qwen3MoeConfig, seed: u64) -> LoraSet {
    test_lora_with(cfg, seed, false)
}

/// Like [`test_lora`], optionally with per-expert adapters on the sparse layers.
pub fn test_lora_with(cfg: &crate::Qwen3MoeConfig, seed: u64, experts: bool) -> LoraSet {
    let lc = LoraConfig { r: 8, alpha: 16.0, targets: LoraTargets { q: true, k: true, v: true, o: true, dense_mlp: true, experts }, rslora: false };
    let mut set = LoraSet::new(cfg, lc, seed);
    let mut rng = lcg(seed ^ 0x5eed);
    set.for_each_mut(|_, a| {
        for b in a.b.iter_mut() {
            *b = 0.05 * rng();
        }
    });
    set
}

/// Run the end-to-end comparison on backend `be`.
pub fn run_selftest<B: Backend>(be: B, o: &SelftestOptions) -> Result<SelftestReport, String> {
    let exact = be.is_exact();
    let backend = be.name();
    let w = gpu_tiny_weights(o.variant, o.seed)?;
    let cfg = w.config.clone();
    let lora = test_lora_with(&cfg, o.seed + 1, o.expert_lora);
    let (b, t) = (o.batch, o.seq);
    let n = b * t;
    let v = cfg.vocab_size;
    let mut rng = lcg(o.seed + 2);
    let tokens: Vec<u32> = (0..n).map(|_| ((rng() * 0.5 + 0.5) * (v as f32 - 1.0)) as u32).collect();
    let targets: Vec<i32> =
        (0..n).map(|i| if i % t == t - 1 || i % 7 == 3 { -100 } else { tokens[(i + 1).min(n - 1)] as i32 }).collect();

    // ---- CPU reference. GPU-vs-CPU arithmetic is compared with the CPU forced onto the routing decisions the
    // device made in the same pass (bf16 rounding upstream of the router can flip near-tied top-k choices, a
    // discontinuity that says nothing about the kernels); routing agreement is reported separately.
    let cpu = Qwen3MoeModel::new(&w, Some(&lora));
    cpu.forward(&tokens, b, t, false)?;
    let nat_routing = cpu.routing_trace();
    let k = cfg.num_experts_per_tok;

    // ---- device model
    let opts = GpuOptions { devices: o.devices.clone(), split: o.split.clone(), max_batch: b, max_seq: t, lm_chunk: o.lm_chunk, capacities: None, micro_batches: 1 };
    let mut g = GpuQwen3Moe::with_backend(be, &w, &lora, &opts)?;
    g.set_capture_routing(true);
    let partitions = g.partitions();
    let mut checks = Vec::new();
    let mut add = |name: &str, err: f64, tol_exact: f64, tol_gpu: f64| {
        checks.push(Check { name: name.to_string(), err, tol: if exact { tol_exact } else { tol_gpu } })
    };

    let logits = g.forward_logits(Input::Tokens(&tokens), b, t)?;
    let r1 = g.routing_trace();
    add("routing agreement (1 - matching top-k sets)", 1.0 - routing_agreement(&r1, &nat_routing, k), 1e-9, 0.05);
    let cpu_fwd = Qwen3MoeModel::new(&w, Some(&lora)).with_forced_routing(&r1).forward(&tokens, b, t, true)?;
    add("forward logits", rel_rms(&logits, &cpu_fwd.logits), 1e-4, 3e-2);
    let hs = g.hidden_states(b, t)?;
    let mut worst = 0.0f64;
    for (a, r) in hs.iter().zip(&cpu_fwd.hidden) {
        worst = worst.max(rel_rms(a, r));
    }
    add("hidden states (worst layer)", if hs.len() == cpu_fwd.hidden.len() { worst } else { f64::INFINITY }, 1e-4, 3e-2);

    let fb = g.forward_backward(Input::Tokens(&tokens), Some(&targets), b, t, TokenLoss::CrossEntropy, true)?;
    let r2 = g.routing_trace();
    let cpu_tr = Qwen3MoeModel::new(&w, Some(&lora)).with_forced_routing(&r2).lm_loss_and_grads(&tokens, &targets, b, t)?;
    let cpu_grads = cpu_tr.grads.clone().unwrap();
    add("CE loss", ((fb.loss - cpu_tr.loss) / cpu_tr.loss).abs() as f64, 1e-5, 1e-2);
    let gg = g.lora_grads()?;
    add("LoRA grads (all, rel RMS)", rel_rms(&gg.flatten(), &cpu_grads.flatten()), 1e-3, 1e-1);
    let mut worst_mod = (0.0f64, String::new());
    {
        let mut ref_by_name = std::collections::HashMap::new();
        cpu_grads.for_each(|nm, a| {
            ref_by_name.insert(nm, (a.a.clone(), a.b.clone()));
        });
        gg.for_each(|nm, a| {
            let (ra, rb) = &ref_by_name[&nm];
            let e = rel_rms(&a.a, ra).max(rel_rms(&a.b, rb));
            if e > worst_mod.0 {
                worst_mod = (e, nm);
            }
        });
    }
    add(&format!("LoRA grads worst module ({})", worst_mod.1), worst_mod.0, 2e-3, 2e-1);
    add("d_embeds", rel_rms(fb.d_embeds.as_ref().unwrap(), &cpu_tr.d_embeds), 1e-3, 1e-1);

    // forward logprobs vs CPU log-softmax at the targets
    let lp = g.forward_logprobs(Input::Tokens(&tokens), &targets, b, t)?;
    let r3 = g.routing_trace();
    let cpu_lg = Qwen3MoeModel::new(&w, Some(&lora)).with_forced_routing(&r3).forward(&tokens, b, t, false)?.logits;
    let mut ref_lp = vec![0.0f32; n];
    for i in 0..n {
        if targets[i] == -100 {
            continue;
        }
        let row = &cpu_lg[i * v..(i + 1) * v];
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let s: f64 = row.iter().map(|&x| ((x - m) as f64).exp()).sum();
        ref_lp[i] = (row[targets[i] as usize] as f64 - (m as f64 + s.ln())) as f32;
    }
    add("forward_logprobs", rel_rms(&lp, &ref_lp), 1e-5, 2e-2);

    // logprob-hook path implementing mean CE must reproduce the fused CE path
    let valid = targets.iter().filter(|&&x| x != -100).count();
    g.zero_grad()?;
    let mut hook = |logp: &[f32]| -> (f32, Vec<f32>) {
        let l = -logp.iter().map(|&x| x as f64).sum::<f64>() / valid as f64;
        (l as f32, vec![-1.0 / valid as f32; logp.len()])
    };
    let fb2 = g.forward_backward(Input::Tokens(&tokens), Some(&targets), b, t, TokenLoss::Logprob(&mut hook), false)?;
    let gg2 = g.lora_grads()?;
    add("logprob hook == fused CE (loss)", ((fb2.loss - fb.loss) / fb.loss).abs() as f64, 1e-6, 1e-4);
    add("logprob hook == fused CE (grads)", rel_rms(&gg2.flatten(), &gg.flatten()), 1e-5, 1e-3);

    // full-logits hook (generic loss on host logits) vs CPU forward_backward_embeds with the same loss
    g.zero_grad()?;
    let tg2 = targets.clone();
    let mut lhook = |lg: &[f32]| cross_entropy(lg, &tg2, v, -100);
    let x0 = cpu.embed(&tokens)?;
    let fb3 = g.forward_backward(Input::Embeds(&x0), None, b, t, TokenLoss::Logits(&mut lhook), true)?;
    let r4 = g.routing_trace();
    let gg3 = g.lora_grads()?;
    let cpu_tr4 = Qwen3MoeModel::new(&w, Some(&lora)).with_forced_routing(&r4).lm_loss_and_grads(&tokens, &targets, b, t)?;
    add("logits hook (embeds input) loss", ((fb3.loss - cpu_tr4.loss) / cpu_tr4.loss).abs() as f64, 1e-5, 1e-2);
    add("logits hook grads vs CPU", rel_rms(&gg3.flatten(), &cpu_tr4.grads.as_ref().unwrap().flatten()), 1e-3, 1e-1);
    add("logits hook d_embeds vs CPU", rel_rms(fb3.d_embeds.as_ref().unwrap(), &cpu_tr4.d_embeds), 1e-3, 1e-1);

    // gradient accumulation: two micro-batches (one sequence each, global denominator) == one batch of two
    if b >= 2 {
        let total: usize = valid;
        g.zero_grad()?;
        let mut acc_loss = 0.0;
        let mut r5: Vec<Option<Vec<usize>>> = vec![None; cfg.num_hidden_layers];
        for bi in 0..b {
            let (tk, tg) = (&tokens[bi * t..(bi + 1) * t], &targets[bi * t..(bi + 1) * t]);
            acc_loss += g.forward_backward(Input::Tokens(tk), Some(tg), 1, t, TokenLoss::CrossEntropyDenom(total), false)?.loss;
            for (dst, src) in r5.iter_mut().zip(g.routing_trace()) {
                if let Some(s) = src {
                    dst.get_or_insert_with(Vec::new).extend(s);
                }
            }
        }
        let ga = g.lora_grads()?;
        let cpu_tr5 = Qwen3MoeModel::new(&w, Some(&lora)).with_forced_routing(&r5).lm_loss_and_grads(&tokens, &targets, b, t)?;
        add("grad accumulation loss", ((acc_loss - cpu_tr5.loss) / cpu_tr5.loss).abs() as f64, 1e-5, 1e-2);
        add("grad accumulation grads vs CPU", rel_rms(&ga.flatten(), &cpu_tr5.grads.as_ref().unwrap().flatten()), 1e-3, 1e-1);
    }


    // optimizer: GPU AdamW + clipping on the device's own gradients vs CPU LoraAdamW on the same gradients
    {
        g.zero_grad()?;
        g.forward_backward(Input::Tokens(&tokens), Some(&targets), b, t, TokenLoss::CrossEntropy, false)?;
        let grads = g.lora_grads()?;
        let before = g.lora()?;
        let norm_ref = grads.flatten().iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt() as f32;
        let c = AdamWConfig { lr: 1e-2, weight_decay: 0.01, max_grad_norm: norm_ref * 0.5, ..Default::default() };
        let norm = g.optimizer_step(&c)?;
        add("grad norm", ((norm - norm_ref) / norm_ref).abs() as f64, 1e-5, 1e-5);
        let mut clipped = grads.clone();
        let coef = c.max_grad_norm / (norm + 1e-6);
        clipped.for_each_mut(|_, a| {
            a.a.iter_mut().chain(a.b.iter_mut()).for_each(|x| *x *= coef);
        });
        let mut cpu_p = before.clone();
        let mut adam = LoraAdamW::new(&cpu_p);
        adam.step(&mut cpu_p, &clipped, c.lr, c.beta1, c.beta2, c.eps, c.weight_decay);
        let after = g.lora()?;
        add("AdamW + clip params vs CPU", rel_rms(&after.flatten(), &cpu_p.flatten()), 1e-6, 1e-5);
        let st = g.adam_state()?;
        add("AdamW moments vs CPU", rel_rms(&st.m.flatten(), &adam.m.flatten()).max(rel_rms(&st.v.flatten(), &adam.v.flatten())), 1e-6, 1e-5);
        // adapter save -> load round trip
        let path = std::env::temp_dir().join(format!("helium_gpu_selftest_adapter_{}_{}.safetensors", std::process::id(), unique()));
        g.save_adapter(&path)?;
        let (ld, ld_adam) = LoraSet::load(&path, &cfg)?;
        let _ = std::fs::remove_file(&path);
        let rt = rel_rms(&ld.flatten(), &after.flatten()) + ld_adam.map_or(1.0, |a| if a.step == 1 { 0.0 } else { 1.0 });
        add("adapter save/load round trip", rt, 1e-9, 1e-9);
        g.set_lora(&lora)?;
        g.reset_optimizer()?;
    }

    // frozen base (adapters disabled) vs CPU without adapters
    g.set_lora_enabled(false);
    let base = g.forward_logits(Input::Tokens(&tokens), b, t)?;
    let r6 = g.routing_trace();
    g.set_lora_enabled(true);
    let cpu_base = Qwen3MoeModel::new(&w, None).with_forced_routing(&r6).forward(&tokens, b, t, false)?;
    add("base model logits (LoRA disabled)", rel_rms(&base, &cpu_base.logits), 1e-4, 3e-2);

    // generation: greedy KV-cached decode vs the CPU KV-cache generation, policy logprobs vs a full forward,
    // GRPO group (prompt-KV fork) consistency
    {
        let greedy = helium_core::SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
        let prompts: Vec<Vec<i32>> = vec![tokens[..9].iter().map(|&x| x as i32).collect(), vec![tokens[3] as i32], tokens[..t.min(30)].iter().map(|&x| x as i32).collect()];
        let max_new = 8;
        for kv_f32 in [true, false] {
            g.set_gen_options(super::GenOptions { page_size: 8, kv_f32, ..Default::default() })?;
            let outs = g.generate_batch(&prompts, max_new, &greedy, 0, &[])?;
            let tag = if kv_f32 { "f32 KV" } else { "bf16 KV" };
            let (mut mism, mut lp_err) = (0usize, 0.0f64);
            for (p, o) in prompts.iter().zip(&outs) {
                let pu: Vec<u32> = p.iter().map(|&x| x as u32).collect();
                let want: Vec<i32> = cpu.generate(&pu, max_new, &greedy, 0, &[])?.into_iter().map(|x| x as i32).collect();
                if o.tokens[..3] != want[..3] {
                    mism += 1;
                }
                let all: Vec<u32> = pu.iter().copied().chain(o.tokens.iter().map(|&x| x as u32)).collect();
                let f = cpu.forward(&all, 1, all.len(), false)?;
                for (i, &tk) in o.tokens.iter().enumerate() {
                    let row = &f.logits[(p.len() + i - 1) * v..(p.len() + i) * v];
                    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let s: f64 = row.iter().map(|&x| ((x - m) as f64).exp()).sum();
                    let r = (row[tk as usize] - m) as f64 - s.ln();
                    lp_err = lp_err.max((o.logprobs[i] as f64 - r).abs());
                }
            }
            add(&format!("generate greedy vs CPU ({tag}, mismatching seqs)"), mism as f64 / prompts.len() as f64, if kv_f32 { 1e-9 } else { 0.34 }, 0.67);
            add(&format!("generate logprobs vs full forward ({tag})"), lp_err, if kv_f32 { 1e-4 } else { 0.2 }, 0.25);
            let gn = g.generate_n(&prompts[2], 3, max_new, &greedy, 0, &[])?;
            let bad = gn.iter().filter(|o| o.tokens != outs[2].tokens).count();
            add(&format!("generate_n (forked prompt KV) == batch ({tag})"), bad as f64 / 3.0, 1e-9, 0.34);
        }
    }

    // a few real optimizer steps must reduce the loss
    {
        let c = AdamWConfig { lr: 5e-3, ..Default::default() };
        let micro = [super::trainer::Batch { tokens: &tokens, targets: &targets, batch: b, seq: t, doc_ids: None }];
        let first = g.train_step(&micro, &c)?.loss;
        let mut last = first;
        for _ in 0..4 {
            last = g.train_step(&micro, &c)?.loss;
        }
        add("training reduces loss (last/first)", (last / first) as f64, 0.999, 0.999);
    }
    Ok(SelftestReport { backend, partitions, checks })
}

/// Fraction of (sparse layer, token) pairs whose top-k expert SETS agree between two routing traces
/// (`[tokens * k]` per layer; layers missing from either trace are skipped). 1.0 if nothing to compare.
pub fn routing_agreement(a: &[Option<Vec<usize>>], b: &[Option<Vec<usize>>], k: usize) -> f64 {
    let (mut same, mut total) = (0usize, 0usize);
    for (x, y) in a.iter().zip(b) {
        let (Some(x), Some(y)) = (x, y) else { continue };
        for (cx, cy) in x.chunks(k).zip(y.chunks(k)) {
            let (mut sx, mut sy) = (cx.to_vec(), cy.to_vec());
            sx.sort_unstable();
            sy.sort_unstable();
            same += (sx == sy) as usize;
            total += 1;
        }
    }
    if total == 0 { 1.0 } else { same as f64 / total as f64 }
}
