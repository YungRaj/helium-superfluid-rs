//! Qwen3-MoE GPU QLoRA trainer utility.
//!
//! ```text
//! # memory plan / automatic layer split (no GPU needed)
//! cargo run --release -p helium-moe --example qwen3moe_gpu -- plan [--model 30b|235b|<config.json>] [--batch 1] [--seq 2048]
//!        [--gpus 2] [--gpu-mem-gb 80] [--r 16] [--targets q,k,v,o]
//! cargo run --release -p helium-moe --example qwen3moe_gpu -- plan-matrix
//! # end-to-end GPU-vs-CPU self-test on a tiny model (--host: CPU device emulation, no GPU needed)
//! cargo run --release -p helium-moe --features cuda --example qwen3moe_gpu -- selftest [--host] [--devices 0,0]
//!        [--split 2,2] [--variant 0|1] [--batch 2] [--seq 72] [--expert-lora]
//! # kernel-level self-tests (QLoRA/MoE kernels, training-runtime kernels, tensor-core attention)
//! cargo run --release -p helium-moe --features cuda --example qwen3moe_gpu -- kernels
//! # throughput / memory on a real checkpoint (random tokens)
//! cargo run --release -p helium-moe --features cuda --example qwen3moe_gpu -- train-bench --model <hf_dir|model.hsfq>
//!        [--devices 0,1] [--split a,b] [--batch 1] [--seq 2048] [--steps 3] [--r 16]
//! # batched generation (GRPO-style groups with --group N) + tokens/s; --tiny uses the GPU-shaped test model
//! cargo run --release -p helium-moe --features cuda --example qwen3moe_gpu -- generate (--model <hf_dir|model.hsfq> | --tiny)
//!        [--tokenizer <dir>] [--prompt "text" | --prompt-ids 1,2,3 | --n-prompts 8 --prompt-len 128] [--group 4]
//!        [--max-new 128] [--temperature 0] [--top-k 0] [--top-p 1] [--seed 0] [--devices 0,1] [--split a,b]
//!        [--adapter <helium.safetensors|peft_dir>] [--no-lora] [--kv-f32] [--chunk 512] [--host (with --tiny)]
//! ```

use helium_moe::gpu::plan::{self, Geometry};
use helium_moe::gpu::selftest::{run_selftest, SelftestOptions};
use helium_moe::gpu::HostBackend;
use helium_moe::*;

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn arg_val(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1).cloned())
}

fn arg_num<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> Result<T, String> {
    match arg_val(args, key) {
        Some(s) => s.parse().map_err(|_| format!("{key}: cannot parse '{s}'")),
        None => Ok(default),
    }
}

fn arg_list(args: &[String], key: &str) -> Result<Option<Vec<usize>>, String> {
    match arg_val(args, key) {
        Some(s) => Ok(Some(s.split(',').map(|x| x.trim().parse::<usize>().map_err(|_| format!("{key}: bad list '{s}'"))).collect::<Result<_, _>>()?)),
        None => Ok(None),
    }
}

fn model_cfg(spec: &str) -> Result<Qwen3MoeConfig, String> {
    match spec {
        "30b" | "30b-a3b" => Qwen3MoeConfig::from_json_str(&plan::qwen3_30b_a3b_config_json()),
        "235b" | "235b-a22b" => Qwen3MoeConfig::from_json_str(&plan::qwen3_235b_a22b_config_json()),
        p => {
            let path = std::path::Path::new(p);
            if path.is_dir() { Qwen3MoeConfig::from_file(&path.join("config.json")) } else { Qwen3MoeConfig::from_file(path) }
        }
    }
}

fn plan_one(cfg: &Qwen3MoeConfig, lc: &LoraConfig, batch: usize, seq: usize, gpus: usize, mem_gb: f64) -> Result<String, String> {
    let g = Geometry::new(cfg, batch, seq, 0);
    let caps = vec![(mem_gb * (1u64 << 30) as f64) as u64; gpus];
    let devices: Vec<usize> = (0..gpus).collect();
    match plan::auto_split(cfg, lc, &g, &caps) {
        Ok(split) => {
            let est = plan::estimate(cfg, lc, &g, &devices, &split)?;
            Ok(format!("split {split:?}\n{}", plan::format_report(cfg, &g, &est)))
        }
        Err(e) => {
            // still show the even split so the shortfall is visible
            let l = cfg.num_hidden_layers;
            let split: Vec<usize> = (0..gpus).map(|i| l / gpus + usize::from(i < l % gpus)).collect();
            let est = plan::estimate(cfg, lc, &g, &devices, &split)?;
            Ok(format!("DOES NOT FIT: {e}\neven split {split:?}:\n{}", plan::format_report(cfg, &g, &est)))
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r: usize = arg_num(&args, "--r", 16)?;
    let targets = LoraTargets::from_list(&arg_val(&args, "--targets").unwrap_or_else(|| "q,k,v,o".into()))?;
    let lc = LoraConfig { r, alpha: 2.0 * r as f32, targets, rslora: false };
    match args.first().map(|s| s.as_str()) {
        Some("plan") => {
            let cfg = model_cfg(&arg_val(&args, "--model").unwrap_or_else(|| "30b".into()))?;
            let s = plan_one(&cfg, &lc, arg_num(&args, "--batch", 1)?, arg_num(&args, "--seq", 2048)?, arg_num(&args, "--gpus", 1)?, arg_num(&args, "--gpu-mem-gb", 80.0)?)?;
            print!("{s}");
        }
        Some("plan-matrix") => {
            for m in ["30b", "235b"] {
                let cfg = model_cfg(m)?;
                for seq in [2048, 4096] {
                    for gpus in [1, 2] {
                        for mem in [80.0, 96.0] {
                            println!("=== Qwen3-{m} seq {seq} batch 1, {gpus} x {mem} GiB, LoRA r={r} q,k,v,o ===");
                            print!("{}", plan_one(&cfg, &lc, 1, seq, gpus, mem)?);
                        }
                    }
                }
            }
        }
        Some("selftest") => {
            let o = SelftestOptions {
                devices: arg_list(&args, "--devices")?.unwrap_or_else(|| vec![0]),
                split: arg_list(&args, "--split")?,
                variant: arg_num(&args, "--variant", 0)?,
                seed: arg_num(&args, "--seed", 7)?,
                batch: arg_num(&args, "--batch", 2)?,
                seq: arg_num(&args, "--seq", 72)?,
                lm_chunk: arg_num(&args, "--lm-chunk", 40)?,
                expert_lora: args.iter().any(|a| a == "--expert-lora"),
            };
            let rep = if args.iter().any(|a| a == "--host") {
                let nd = o.devices.iter().max().copied().unwrap_or(0) + 1;
                run_selftest(HostBackend::new(nd), &o)?
            } else {
                cuda_selftest(&o)?
            };
            print!("{}", rep.format());
            if !rep.passed() {
                return Err("self-test failed".into());
            }
        }
        Some("kernels") => kernels()?,
        Some("train-bench") => train_bench(&args, &lc)?,
        Some("generate") => generate(&args, &lc)?,
        _ => return Err("usage: qwen3moe_gpu plan|plan-matrix|selftest|kernels|train-bench ... (see source header)".into()),
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_selftest(o: &SelftestOptions) -> Result<helium_moe::gpu::selftest::SelftestReport, String> {
    helium_moe::gpu::cuda_selftest(o)
}
#[cfg(not(feature = "cuda"))]
fn cuda_selftest(_: &SelftestOptions) -> Result<helium_moe::gpu::selftest::SelftestReport, String> {
    Err("built without --features cuda (use --host for the CPU emulation)".into())
}

fn kernels() -> Result<(), String> {
    let mut ok = true;
    match helium_kernels::qlora_selftest(1234)? {
        Some(e) => {
            println!("QLoRA / MoE kernels:");
            for i in 0..helium_kernels::QLORA_SELFTEST_N - 1 {
                let pass = e[i] < helium_kernels::QLORA_SELFTEST_TOLS[i];
                ok &= pass;
                println!("  {:<18} {:.3e} {}", helium_kernels::QLORA_SELFTEST_NAMES[i], e[i], if pass { "OK" } else { "FAIL" });
            }
        }
        None => return Err("CUDA unavailable (build with --features cuda on an sm_80+ GPU)".into()),
    }
    if let Some(e) = helium_kernels::moe_ops_selftest(77)? {
        println!("training-runtime kernels:");
        for i in 0..helium_kernels::MOE_OPS_SELFTEST_N {
            println!("  {:<18} {:.3e}", helium_kernels::MOE_OPS_SELFTEST_NAMES[i], e[i]);
        }
        ok &= e[helium_kernels::MOE_OPS_SELFTEST_N - 1] == 1.0;
    }
    if let Some(e) = helium_kernels::moe_lora_selftest(91)? {
        println!("expert-LoRA MoE path:");
        for i in 0..7 {
            println!("  {:<18} {:.3e}", helium_kernels::MOE_LORA_SELFTEST_NAMES[i], e[i]);
        }
        ok &= e[6] == 1.0;
    }
    if let Some(e) = helium_kernels::decode_gpu::decode_selftest(3)? {
        println!("decode kernels (paged KV, attention, sampling):");
        let n = helium_kernels::decode_gpu::DECODE_SELFTEST_N;
        for i in 0..n {
            println!("  {:<22} {:.3e}", helium_kernels::decode_gpu::DECODE_SELFTEST_NAMES[i], e[i]);
        }
        ok &= e[n - 1] == 1.0;
    }
    for hd in [64, 128] {
        if let Some(e) = helium_kernels::cuda_attn_selftest(2, 200, 8, 2, hd, 5)? {
            println!("tensor-core attention hd={hd} (vs fp32 tiled): out {:.2e} lse {:.2e} dq {:.2e} dk {:.2e} dv {:.2e}", e[0], e[1], e[2], e[3], e[4]);
            ok &= e.iter().all(|&x| x < 3e-2);
        }
    }
    if !ok {
        return Err("kernel self-test failed".into());
    }
    println!("ALL KERNEL SELF-TESTS PASSED");
    Ok(())
}

#[cfg(feature = "cuda")]
fn train_bench(args: &[String], lc: &LoraConfig) -> Result<(), String> {
    use helium_moe::gpu::{AdamWConfig, Batch, GpuOptions, GpuQwen3Moe};
    use std::time::Instant;
    let path = std::path::PathBuf::from(arg_val(args, "--model").ok_or("train-bench: --model required")?);
    let (b, t, steps) = (arg_num(args, "--batch", 1)?, arg_num(args, "--seq", 2048)?, arg_num::<usize>(args, "--steps", 3)?);
    let opts = GpuOptions {
        devices: arg_list(args, "--devices")?.unwrap_or_else(|| vec![0]),
        split: arg_list(args, "--split")?,
        max_batch: b,
        max_seq: t,
        lm_chunk: 0,
        capacities: None,
        micro_batches: arg_num(args, "--micro-batches", 1)?,
    };
    let t1 = Instant::now();
    // .hsfq: stream layer by layer straight to the devices (peak host RAM ~ one layer; required for 235B).
    // HF dir: load to host RAM first (fine for 30B).
    let mut g = if path.is_dir() {
        let w = Qwen3MoeWeights::load_hf_dir(&path, LinearFormat::Nf4)?;
        println!("loaded weights to host RAM ({:.1} GB) in {:.1}s", w.nbytes() as f64 / 1e9, t1.elapsed().as_secs_f64());
        let lora = LoraSet::new(&w.config, lc.clone(), 1);
        GpuQwen3Moe::load(&w, &lora, &opts)?
    } else {
        let feed = helium_moe::gpu::HsfqFeed::open(&path)?;
        let cfg = helium_moe::gpu::WeightFeed::config(&feed).clone();
        drop(feed);
        let lora = LoraSet::new(&cfg, lc.clone(), 1);
        GpuQwen3Moe::load_hsfq(&path, &lora, &opts)?
    };
    println!("loaded + uploaded in {:.1}s (streaming: {}); partitions {:?}\n{}", t1.elapsed().as_secs_f64(), !path.is_dir(), g.partitions(), g.memory_report());
    let v = g.config().vocab_size as u64;
    let mut s = 12345u64;
    let tokens: Vec<u32> = (0..b * t)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % v) as u32
        })
        .collect();
    let targets: Vec<i32> = (0..b * t).map(|i| if (i + 1) % t == 0 { -100 } else { tokens[i + 1] as i32 }).collect();
    let mb = opts.micro_batches.max(1);
    let batches: Vec<Batch> = (0..mb).map(|_| Batch { tokens: &tokens, targets: &targets, batch: b, seq: t, doc_ids: None }).collect();
    let c = AdamWConfig { lr: 1e-4, ..Default::default() };
    for step in 0..steps {
        let ts = Instant::now();
        let o = g.train_step(&batches, &c)?;
        let dt = ts.elapsed().as_secs_f64();
        println!("step {step}: loss {:.4} grad_norm {:.3e} | {:.2}s  {:.0} tok/s (mb={mb})", o.loss, o.grad_norm, dt, (mb * b * t) as f64 / dt);
    }
    print!("{}", g.memory_report());
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn train_bench(_: &[String], _: &LoraConfig) -> Result<(), String> {
    Err("train-bench needs --features cuda".into())
}

fn load_weights(path: &std::path::Path) -> Result<Qwen3MoeWeights, String> {
    if path.is_dir() { Qwen3MoeWeights::load_hf_dir(path, LinearFormat::Nf4) } else { Qwen3MoeWeights::load_hsfq(path) }
}

fn generate(args: &[String], lc: &LoraConfig) -> Result<(), String> {
    use helium_moe::gpu::{GenOptions, GpuOptions, GpuQwen3Moe};
    let tiny = args.iter().any(|a| a == "--tiny");
    let (w, model_dir) = if tiny {
        (helium_moe::gpu::selftest::gpu_tiny_weights(0, 7)?, None)
    } else {
        let p = std::path::PathBuf::from(arg_val(args, "--model").ok_or("generate: --model or --tiny required")?);
        let t = std::time::Instant::now();
        let w = load_weights(&p)?;
        eprintln!("loaded weights ({:.1} GB) in {:.1}s", w.nbytes() as f64 / 1e9, t.elapsed().as_secs_f64());
        (w, Some(p))
    };
    let lora = match arg_val(args, "--adapter") {
        Some(a) => {
            let p = std::path::PathBuf::from(a);
            if p.is_dir() { LoraSet::import_peft(&p, &w.config)? } else { LoraSet::load(&p, &w.config)?.0 }
        }
        None => LoraSet::new(&w.config, lc.clone(), 1),
    };
    // prompts
    let tok = arg_val(args, "--tokenizer").map(std::path::PathBuf::from).or_else(|| model_dir.clone()).and_then(|p| {
        let d = if p.is_dir() { p } else { p.parent().map(|x| x.to_path_buf()).unwrap_or_default() };
        helium_tokenizer::Tokenizer::load_auto(&d).ok()
    });
    let v = w.config.vocab_size as u64;
    let prompts: Vec<Vec<i32>> = if let Some(text) = arg_val(args, "--prompt") {
        let t = tok.as_ref().ok_or("--prompt needs a tokenizer (--tokenizer)")?;
        vec![t.encode(&text).into_iter().map(|x| x as i32).collect()]
    } else if let Some(ids) = arg_list(args, "--prompt-ids")? {
        vec![ids.into_iter().map(|x| x as i32).collect()]
    } else {
        let (np, pl): (usize, usize) = (arg_num(args, "--n-prompts", 4)?, arg_num(args, "--prompt-len", 32)?);
        let mut s = 777u64;
        (0..np)
            .map(|_| {
                (0..pl)
                    .map(|_| {
                        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        ((s >> 33) % v) as i32
                    })
                    .collect()
            })
            .collect()
    };
    let group: usize = arg_num(args, "--group", 0)?;
    let n_seqs = if group > 0 { group } else { prompts.len() };
    let chunk: usize = arg_num(args, "--chunk", 512)?;
    let opts = GpuOptions {
        devices: arg_list(args, "--devices")?.unwrap_or_else(|| vec![0]),
        split: arg_list(args, "--split")?,
        max_batch: 1,
        max_seq: chunk.max(n_seqs),
        lm_chunk: 0,
        capacities: None,
        micro_batches: arg_num(args, "--micro-batches", 1)?,
    };
    let sampler = helium_core::SamplerConfig {
        temperature: arg_num(args, "--temperature", 0.0)?,
        top_k: arg_num(args, "--top-k", 0)?,
        top_p: arg_num(args, "--top-p", 1.0)?,
        min_p: arg_num(args, "--min-p", 0.0)?,
        repetition_penalty: arg_num(args, "--repetition-penalty", 1.0)?,
    };
    let gen_opts = GenOptions { kv_f32: args.iter().any(|a| a == "--kv-f32"), ..Default::default() };
    let cfg = GenRun {
        prompts,
        group,
        max_new: arg_num(args, "--max-new", 64)?,
        sampler,
        seed: arg_num(args, "--seed", 0)?,
        stop: w.config.eos_token_ids.iter().map(|&x| x as i32).collect(),
        lora_on: !args.iter().any(|a| a == "--no-lora"),
        gen_opts,
        tok,
    };
    if args.iter().any(|a| a == "--host") {
        if !tiny {
            return Err("--host is only meant for --tiny".into());
        }
        let nd = opts.devices.iter().max().copied().unwrap_or(0) + 1;
        let mut g = GpuQwen3Moe::with_backend(HostBackend::new(nd), &w, &lora, &opts)?;
        return run_gen(&mut g, &cfg);
    }
    cuda_generate(&w, &lora, &opts, &cfg)
}

struct GenRun {
    prompts: Vec<Vec<i32>>,
    group: usize,
    max_new: usize,
    sampler: helium_core::SamplerConfig,
    seed: u64,
    stop: Vec<i32>,
    lora_on: bool,
    gen_opts: helium_moe::gpu::GenOptions,
    tok: Option<helium_tokenizer::Tokenizer>,
}

fn run_gen<B: helium_moe::gpu::Backend>(g: &mut helium_moe::gpu::GpuQwen3Moe<B>, c: &GenRun) -> Result<(), String> {
    g.set_lora_enabled(c.lora_on);
    g.set_gen_options(c.gen_opts)?;
    let t = std::time::Instant::now();
    let outs = if c.group > 0 {
        g.generate_n(&c.prompts[0], c.group, c.max_new, &c.sampler, c.seed, &c.stop)?
    } else {
        g.generate_batch(&c.prompts, c.max_new, &c.sampler, c.seed, &c.stop)?
    };
    let dt = t.elapsed().as_secs_f64();
    let ntok: usize = outs.iter().map(|o| o.tokens.len()).sum();
    let nprompt: usize = if c.group > 0 { c.prompts[0].len() } else { c.prompts.iter().map(|p| p.len()).sum() };
    for (i, o) in outs.iter().enumerate() {
        let mean_lp = o.logprobs.iter().map(|&x| x as f64).sum::<f64>() / o.logprobs.len().max(1) as f64;
        let text = c.tok.as_ref().map(|t| t.decode(&o.tokens)).unwrap_or_else(|| format!("{:?}", &o.tokens[..o.tokens.len().min(16)]));
        println!("[{i}] {} tokens finished={} mean logprob {:.3}: {}", o.tokens.len(), o.finished, mean_lp, text.replace('\n', "\\n"));
    }
    println!(
        "{} sequences, {nprompt} prompt + {ntok} generated tokens in {dt:.2}s -> {:.1} generated tok/s (KV cache {:.2} GiB)",
        outs.len(),
        ntok as f64 / dt,
        g.kv_cache_bytes() as f64 / (1u64 << 30) as f64
    );
    print!("{}", g.memory_report());
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_generate(w: &Qwen3MoeWeights, lora: &LoraSet, opts: &helium_moe::gpu::GpuOptions, c: &GenRun) -> Result<(), String> {
    let mut g = helium_moe::gpu::GpuQwen3Moe::load(w, lora, opts)?;
    run_gen(&mut g, c)
}
#[cfg(not(feature = "cuda"))]
fn cuda_generate(_: &Qwen3MoeWeights, _: &LoraSet, _: &helium_moe::gpu::GpuOptions, _: &GenRun) -> Result<(), String> {
    Err("generate on a GPU needs --features cuda (or --tiny --host for the CPU emulation)".into())
}
