//! Model initialization, pretraining, CPT, SFT, LoRA, DPO, GRPO, and preflight commands.

use crate::args::{
    apply_arch_overrides, get_arg, has_flag, load_model_from_args, load_tokenizer_from_args,
    parse_mix_weights, parse_train_cfg,
};
use helium_core::checkpoint::save_checkpoint;
use helium_core::lora::{LoraAdapter, LoraConfig};
use helium_core::safetensors::load_hf_config;
use helium_core::{AdamW, AdamWConfig, LrSchedule, ModelConfig, Transformer};
use helium_kernels::backend_name;
use helium_tokenizer::Tokenizer;
use helium_train::{
    collect_corpus_text, pack_cpt_corpus, train_cpt, train_dpo, train_grpo, train_lora_adapter,
    train_pretrain, train_sft, BatchSource, BoundaryMaskedSource, CptConfig, CptPackConfig,
    MixtureDataset, MmapTokenDataset, SftDataset, ShardedMmapDataset, TokenDataset,
};
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

pub fn cmd_init(args: &[String]) -> Result<(), String> {
    let out = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out <ckpt.hsf>")?);
    let preset = get_arg(args, "--preset").unwrap_or_else(|| "nano".into());
    let tok = load_tokenizer_from_args(args)?;
    let seed: u64 = get_arg(args, "--seed")
        .unwrap_or_else(|| "42".into())
        .parse()
        .map_err(|e| format!("invalid --seed: {e}"))?;
    let mut cfg = ModelConfig::from_preset(&preset, tok.vocab_size())?;
    apply_arch_overrides(&mut cfg, args)?;
    let model = Transformer::new(cfg.clone(), seed)?;
    save_checkpoint(&out, &model, None)?;
    println!(
        "[Helium Init] created {} ({} params, dim={}, layers={}, heads={}/{}, experts={}, act={}) -> {}",
        preset,
        cfg.param_count(),
        cfg.dim,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.n_experts,
        cfg.act_fn.as_str(),
        out.display()
    );
    Ok(())
}

pub fn cmd_train(args: &[String]) -> Result<(), String> {
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
    let preset = get_arg(args, "--preset").unwrap_or_else(|| "nano".into());
    let tok = Tokenizer::load_auto(&tok_path)?;
    let mut model_cfg = ModelConfig::from_preset(&preset, tok.vocab_size())?;
    apply_arch_overrides(&mut model_cfg, args)?;
    let mut train_cfg = parse_train_cfg(args, "checkpoints/helium_pretrain.hsf")?;
    train_cfg.eos_id = tok.eos_id();

    let _model = if let Some(bin_path) = get_arg(args, "--bin") {
        let p = PathBuf::from(bin_path);
        if p.is_dir() {
            let weights = parse_mix_weights(get_arg(args, "--mix-weights").as_deref())?;
            let ds = ShardedMmapDataset::open_dir_weighted(&p, &weights)?;
            println!("Backend: {} | Sharded mmap dataset: {} shards", backend_name(), ds.shards.len());
            let n_dev = train_cfg.devices.len().max(1);
            ds.describe(train_cfg.steps * train_cfg.batch_size * train_cfg.seq_len * train_cfg.grad_accum_steps * n_dev);
            train_pretrain(model_cfg, train_cfg.clone(), &ds)?
        } else {
            let ds = MmapTokenDataset::open(&p)?;
            println!("Backend: {} | Mmap dataset: {} tokens", backend_name(), ds.len);
            train_pretrain(model_cfg, train_cfg.clone(), &ds)?
        }
    } else {
        let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data or --bin")?);
        let text = collect_corpus_text(&data_path, 64 * 1024 * 1024)?;
        let ds = TokenDataset { tokens: tok.encode_parallel(&text, std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)) };
        println!("Backend: {} | Tokenized dataset: {} tokens", backend_name(), ds.tokens.len());
        train_pretrain(model_cfg, train_cfg.clone(), &ds)?
    };
    Ok(())
}

pub fn cmd_cpt(args: &[String]) -> Result<(), String> {
    let (model, _) = load_model_from_args(args)?;
    let tok_opt = load_tokenizer_from_args(args).ok();
    let eos_id = tok_opt.as_ref().map(Tokenizer::eos_id);

    let mut train_cfg = parse_train_cfg(args, "checkpoints/helium_cpt.hsf")?;
    // Default to a CPT-safe low learning rate (5e-5) when --lr is omitted to prevent warmup shock
    if get_arg(args, "--lr").is_none() {
        train_cfg.lr = 5e-5;
        train_cfg.min_lr = 5e-6;
    }
    if get_arg(args, "--eval-every").is_some() {
        if let Some(ev) = get_arg(args, "--eval-every").and_then(|v| v.parse().ok()) {
            train_cfg.eval_every = ev;
        }
    }

    let wsd_decay: f32 = get_arg(args, "--wsd-decay")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.20);
    let schedule = match get_arg(args, "--schedule").as_deref() {
        Some("cosine") => LrSchedule::Cosine,
        _ => LrSchedule::Wsd {
            decay_fraction: wsd_decay,
        },
    };
    let l2sp_alpha: f32 = get_arg(args, "--l2sp")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);

    let cpt_cfg = CptConfig {
        schedule,
        freeze_embeddings: has_flag(args, "--freeze-embeddings"),
        l2sp_alpha,
        eos_id,
    };

    if let Some(mix_spec) = get_arg(args, "--mix") {
        let mix = MixtureDataset::from_spec(&mix_spec, eos_id)?;
        let summary: Vec<String> = mix
            .components
            .iter()
            .map(|c| format!("{}:{:.0}%", c.name, c.weight * 100.0))
            .collect();
        println!(
            "[Helium CPT] backend={} | mixture=[{}]",
            backend_name(),
            summary.join(", ")
        );
        let _ = train_cpt(model, train_cfg, cpt_cfg, &mix, Some(&mix))?;
        return Ok(());
    }

    if let Some(bin_path) = get_arg(args, "--bin") {
        let p = PathBuf::from(bin_path);
        if p.is_dir() {
            let ds = ShardedMmapDataset::open_dir(&p)?;
            if let Some(eos) = eos_id {
                let masked = BoundaryMaskedSource { inner: ds, eos_id: eos };
                let _ = train_cpt(model, train_cfg, cpt_cfg, &masked, None)?;
            } else {
                let _ = train_cpt(model, train_cfg, cpt_cfg, &ds, None)?;
            }
        } else {
            let ds = MmapTokenDataset::open(&p)?;
            if let Some(eos) = eos_id {
                let masked = BoundaryMaskedSource { inner: ds, eos_id: eos };
                let _ = train_cpt(model, train_cfg, cpt_cfg, &masked, None)?;
            } else {
                let _ = train_cpt(model, train_cfg, cpt_cfg, &ds, None)?;
            }
        }
        return Ok(());
    }

    let data_path = PathBuf::from(
        get_arg(args, "--data").ok_or("Provide --mix <spec>, --bin <tokens.bin>, or --data <dir>")?,
    );
    let tok = tok_opt.ok_or("Missing --tok (required when tokenizing raw --data on the fly)")?;
    let pack_cfg = CptPackConfig {
        code_dir: Some(data_path),
        rag_index: get_arg(args, "--rag").map(PathBuf::from),
        ..Default::default()
    };
    let (ds, docs) = pack_cpt_corpus(&pack_cfg, &tok)?;
    println!(
        "[Helium CPT] packed {} docs ({} tokens) on the fly",
        docs,
        ds.tokens.len()
    );
    let _ = train_cpt(model, train_cfg, cpt_cfg, &ds, None)?;
    Ok(())
}

pub fn cmd_sft(args: &[String]) -> Result<(), String> {
    let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data")?);
    let preset = get_arg(args, "--preset").unwrap_or_else(|| "nano".into());

    let tok = load_tokenizer_from_args(args)?;
    let mut model_cfg = if let Some(hf_dir) = get_arg(args, "--hf-dir") {
        load_hf_config(&PathBuf::from(&hf_dir).join("config.json"))?
    } else {
        ModelConfig::from_preset(&preset, tok.vocab_size())?
    };
    apply_arch_overrides(&mut model_cfg, args)?;
    let train_cfg = parse_train_cfg(args, "checkpoints/helium_sft.hsf")?;

    let dataset = SftDataset::from_file_any(&data_path, &tok, train_cfg.seq_len)?;
    let _ = train_sft(model_cfg, train_cfg, &dataset)?;
    Ok(())
}

pub fn cmd_lora(args: &[String]) -> Result<(), String> {
    let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data")?);
    let rank: usize = get_arg(args, "--rank")
        .unwrap_or_else(|| "16".into())
        .parse()
        .map_err(|e| format!("{e}"))?;

    let (model, _) = load_model_from_args(args)?;
    let tok = load_tokenizer_from_args(args)?;
    let mut train_cfg = parse_train_cfg(args, "checkpoints/helium_lora.hsf")?;
    if get_arg(args, "--lr").is_none() {
        train_cfg.lr = 1e-4;
        train_cfg.min_lr = 1e-5;
    }
    let dataset = SftDataset::from_file_any(&data_path, &tok, train_cfg.seq_len)?;
    let lora_cfg = LoraConfig {
        rank,
        alpha: (rank * 2) as f32,
    };
    let (_, adapter) = train_lora_adapter(model, lora_cfg, train_cfg, &dataset)?;
    if let Some(lora_out) = get_arg(args, "--lora-out") {
        let p = PathBuf::from(lora_out);
        adapter.save(&p)?;
        println!("[Helium LoRA] saved standalone adapter -> {}", p.display());
    }
    Ok(())
}

pub fn cmd_merge_lora(args: &[String]) -> Result<(), String> {
    let lora_path = PathBuf::from(get_arg(args, "--lora").ok_or("Missing --lora <adapter.hsflora>")?);
    let out = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out <merged.hsf>")?);
    let (mut model, step) = load_model_from_args(args)?;
    let adapter = LoraAdapter::load(&lora_path)?;
    if adapter.layers.len() != model.layers.len() {
        return Err(format!(
            "LoRA layer count ({}) does not match model layer count ({})",
            adapter.layers.len(),
            model.layers.len()
        ));
    }
    adapter.merge_into(&mut model);
    save_checkpoint(&out, &model, None)?;
    println!(
        "[Helium Merge-LoRA] merged rank={} alpha={} ({} layers, base step={}) -> {}",
        adapter.config.rank,
        adapter.config.alpha,
        adapter.layers.len(),
        step,
        out.display()
    );
    Ok(())
}

pub fn cmd_dpo(args: &[String]) -> Result<(), String> {
    let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data (JSONL or TSV pairs)")?);
    let out_path = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out")?);
    let steps: usize = get_arg(args, "--steps")
        .unwrap_or_else(|| "100".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let lr: f32 = get_arg(args, "--lr")
        .unwrap_or_else(|| "1e-5".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let beta: f32 = get_arg(args, "--beta")
        .unwrap_or_else(|| "0.1".into())
        .parse()
        .map_err(|e| format!("{e}"))?;

    let tok = load_tokenizer_from_args(args)?;
    let (model, _) = load_model_from_args(args)?;
    let raw = fs::read_to_string(&data_path).map_err(|e| format!("Failed to read {}: {e}", data_path.display()))?;
    let mut pairs = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('{') {
            if let Ok(j) = helium_core::json::parse_json(trimmed) {
                let p = j.get("prompt").and_then(helium_core::json::JsonValue::as_str);
                let c = j.get("chosen").and_then(helium_core::json::JsonValue::as_str);
                let r = j.get("rejected").and_then(helium_core::json::JsonValue::as_str);
                if let (Some(p), Some(c), Some(r)) = (p, c, r) {
                    pairs.push((p.to_string(), c.to_string(), r.to_string()));
                }
            }
        } else {
            let parts: Vec<&str> = trimmed.split('\t').collect();
            if parts.len() >= 3 {
                pairs.push((parts[0].to_string(), parts[1].to_string(), parts[2].to_string()));
            }
        }
    }
    if pairs.is_empty() {
        return Err("No valid (prompt, chosen, rejected) pairs found in --data".into());
    }
    println!(
        "[Helium DPO] pairs={} | steps={} | beta={} | lr={:.2e} -> {}",
        pairs.len(),
        steps,
        beta,
        lr,
        out_path.display()
    );
    let _ = train_dpo(model, &tok, &pairs, beta, steps, lr, &out_path)?;
    Ok(())
}

pub fn cmd_grpo(args: &[String]) -> Result<(), String> {
    let prompts_path = PathBuf::from(get_arg(args, "--prompts").ok_or("Missing --prompts")?);
    let verify_cmd = get_arg(args, "--verify").unwrap_or_else(|| "true".into());
    let steps: usize = get_arg(args, "--steps")
        .unwrap_or_else(|| "10".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let lr: f32 = get_arg(args, "--lr")
        .unwrap_or_else(|| "1e-5".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let out = PathBuf::from(get_arg(args, "--out").unwrap_or_else(|| "checkpoints/helium_grpo.hsf".into()));

    let (model, _) = load_model_from_args(args)?;
    let tok = load_tokenizer_from_args(args)?;
    let raw = fs::read_to_string(&prompts_path).map_err(|e| e.to_string())?;
    let prompts: Vec<String> = raw.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
    if prompts.is_empty() {
        return Err("No prompts found".into());
    }

    let _ = train_grpo(model, &tok, &prompts, 4, 64, steps, lr, None, &out, |_p, completion| {
        let ok = Command::new("sh")
            .arg("-c")
            .arg(&verify_cmd)
            .env("HSF_COMPLETION", completion)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if ok { 1.0 } else { 0.0 }
    })?;
    Ok(())
}

pub fn cmd_grpo_agent(args: &[String]) -> Result<(), String> {
    let steps: usize = get_arg(args, "--steps").unwrap_or_else(|| "16".into()).parse().map_err(|e| format!("{e}"))?;
    let lr: f32 = get_arg(args, "--lr").unwrap_or_else(|| "2e-5".into()).parse().map_err(|e| format!("{e}"))?;
    let out = PathBuf::from(get_arg(args, "--out").unwrap_or_else(|| "checkpoints/helium_grpo_agent.hsf".into()));

    let (model, _) = load_model_from_args(args)?;
    let tok = load_tokenizer_from_args(args)?;

    let sys = "<|im_start|>system\nYou are Helium Superfluid, an autonomous coding AI.\nTools: read_file, write_file, edit_file, list_dir, grep_search, find_files, run_command.\nTo call a tool, output ONLY:\n<|tool_call|>{\"name\":\"list_dir\",\"path\":\".\"}<|/tool_call|>\nExample read_file: <|tool_call|>{\"name\":\"read_file\",\"path\":\"Cargo.toml\"}<|/tool_call|>\nWait for <|tool_result|> before answering.<|im_end|>\n";
    let tasks = [
        ("List the files in crates.", "list_dir", "crates"),
        ("Open crates/helium-core/src/lib.rs and tell me what it defines.", "read_file", "crates/helium-core/src/lib.rs"),
        ("Read crates/helium-core/src/sampler.rs and summarize its purpose.", "read_file", "crates/helium-core/src/sampler.rs"),
        ("Search for pub struct Transformer in crates/helium-core.", "grep_search", "Transformer"),
        ("Find where ModelConfig is defined in crates/helium-core.", "grep_search", "ModelConfig"),
        ("Check the Rust compiler version.", "run_command", "rustc --version"),
        ("Run cargo --version using run_command.", "run_command", "cargo --version"),
        ("Run the workspace tests.", "run_command", "cargo test --workspace"),
        ("What is Helium Superfluid?", "direct", "Rust"),
        ("Write an iterative Fibonacci function in Rust.", "direct", "pub fn fib"),
    ];
    let prompts: Vec<String> = tasks
        .iter()
        .map(|(q, _, _)| format!("{sys}<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"))
        .collect();

    let anchor_ds = get_arg(args, "--sft-anchor")
        .and_then(|p| SftDataset::from_file_any(&PathBuf::from(p), &tok, 384).ok());
    let anchor_ref = anchor_ds.as_ref().map(|ds| (ds, 0.35f32));

    let _ = train_grpo(model, &tok, &prompts, 4, 80, steps, lr, anchor_ref, &out, |prompt, completion| {
        let (_, expected, expected_arg) = tasks
            .iter()
            .find(|(q, _, _)| prompt.contains(q))
            .copied()
            .unwrap_or(("", "direct", ""));
        let mut reward = 0.0f32;
        if completion.contains("<|thought|>") && completion.contains("<|/thought|>") {
            reward += 0.2;
        }
        if expected == "direct" {
            if !completion.contains("<|tool_call|>") && completion.contains(expected_arg) {
                reward += 0.8;
            } else if !completion.contains("<|tool_call|>") && completion.len() > 20 {
                reward += 0.4;
            }
        } else if let Some(s) = completion.find("<|tool_call|>") {
            let after = &completion[s + "<|tool_call|>".len()..];
            if let Some(e) = after.find("<|/tool_call|>") {
                let body = &after[..e];
                if helium_core::json::parse_json(body).is_ok() {
                    reward += 0.2;
                }
                if body.contains(&format!("\"name\":\"{expected}\"")) {
                    reward += 0.3;
                }
                if !expected_arg.is_empty() && body.contains(expected_arg) {
                    reward += 0.3;
                }
            }
        }
        reward
    })?;
    Ok(())
}

pub fn cmd_preflight(args: &[String]) -> Result<(), String> {
    let preset = get_arg(args, "--preset").unwrap_or_else(|| "medium".into());
    let tok = load_tokenizer_from_args(args)?;
    let mut cfg = ModelConfig::from_preset(&preset, tok.vocab_size())?;
    apply_arch_overrides(&mut cfg, args)?;

    let steps: usize = get_arg(args, "--steps")
        .unwrap_or_else(|| "1000".into())
        .parse()
        .map_err(|e| format!("invalid --steps: {e}"))?;
    let sft_steps: usize = get_arg(args, "--sft-steps")
        .unwrap_or_else(|| "200".into())
        .parse()
        .map_err(|e| format!("invalid --sft-steps: {e}"))?;
    let batch_size: usize = get_arg(args, "--batch-size")
        .unwrap_or_else(|| "16".into())
        .parse()
        .map_err(|e| format!("invalid --batch-size: {e}"))?;
    let seq_len: usize = get_arg(args, "--seq-len")
        .unwrap_or_else(|| "256".into())
        .parse()
        .map_err(|e| format!("invalid --seq-len: {e}"))?;
    let grad_accum: usize = get_arg(args, "--grad-accum")
        .unwrap_or_else(|| "1".into())
        .parse()
        .map_err(|e| format!("invalid --grad-accum: {e}"))?;
    let gpu_hourly: f64 = get_arg(args, "--gpu-hourly")
        .unwrap_or_else(|| "2.09".into())
        .parse()
        .map_err(|e| format!("invalid --gpu-hourly: {e}"))?;
    let est_tok_s: f64 = get_arg(args, "--est-tok-s")
        .unwrap_or_else(|| "992".into())
        .parse()
        .map_err(|e| format!("invalid --est-tok-s: {e}"))?;

    let params = cfg.param_count();
    let mut warns = 0usize;
    let mut fails = 0usize;

    println!("=== Helium Superfluid Pre-Flight Gate ===");
    println!(
        "  model               : preset={} | params={} ({:.2}M) | vocab={} | seq_len={}",
        preset,
        params,
        params as f64 / 1e6,
        cfg.vocab_size,
        seq_len
    );

    let tokens_per_step = batch_size * seq_len * grad_accum;
    let tokens_seen = steps * tokens_per_step;
    let tokens_per_param = tokens_seen as f64 / params.max(1) as f64;
    let est_hours = (tokens_seen as f64 / est_tok_s.max(1.0)) / 3600.0;
    let est_cost = est_hours * gpu_hourly;

    if let Some(bin_arg) = get_arg(args, "--bin") {
        let p = PathBuf::from(&bin_arg);
        // Per-shard repetition matters more than the corpus-wide average: a tiny shard sampled
        // too often is memorized even when the global epoch count looks healthy.
        let mut max_shard_epochs = 0.0f64;
        let corpus_tokens: usize = if p.is_dir() {
            let weights = parse_mix_weights(get_arg(args, "--mix-weights").as_deref())?;
            let ds = ShardedMmapDataset::open_dir_weighted(&p, &weights)?;
            ds.describe(tokens_seen);
            for i in 0..ds.shards.len() {
                let tt = ds.train_tokens(i);
                if tt > 0 {
                    max_shard_epochs = max_shard_epochs.max(tokens_seen as f64 * ds.sample_prob(i) / tt as f64);
                }
            }
            (0..ds.shards.len()).map(|i| ds.train_tokens(i)).sum()
        } else {
            MmapTokenDataset::open(&p)?.len
        };
        let epochs = (tokens_seen as f64 / corpus_tokens.max(1) as f64).max(max_shard_epochs);
        println!(
            "  pretrain corpus     : {} ({:.2}M tokens) | seen={:.2}M tokens | epochs={:.2}x | tok/param={:.2}",
            p.display(),
            corpus_tokens as f64 / 1e6,
            tokens_seen as f64 / 1e6,
            epochs,
            tokens_per_param
        );
        if tokens_per_param < 1.0 && !has_flag(args, "--hf-dir") {
            warns += 1;
            println!(
                "  [WARN] tok/param={:.2} (< 1.0). Scratch pretraining will be undertrained (Chinchilla ~20x = {:.1}B tokens); consider --hf-dir CPT/LoRA or more tokens/steps.",
                tokens_per_param,
                (params as f64 * 20.0) / 1e9
            );
        } else {
            println!("  [PASS] pretrain token budget looks healthy.");
        }
        if epochs > 4.0 {
            warns += 1;
            println!(
                "  [WARN] corpus epochs={:.2}x (> 4.0x) risks memorizing the pretraining shards.",
                epochs
            );
        }
    } else if let Some(data_arg) = get_arg(args, "--data") {
        let text = collect_corpus_text(&PathBuf::from(&data_arg), 64 * 1024 * 1024)?;
        let corpus_tokens = tok.encode(&text).len();
        let epochs = tokens_seen as f64 / corpus_tokens.max(1) as f64;
        println!(
            "  pretrain text       : {} ({:.2}M tokens) | seen={:.2}M tokens | epochs={:.2}x | tok/param={:.2}",
            data_arg,
            corpus_tokens as f64 / 1e6,
            tokens_seen as f64 / 1e6,
            epochs,
            tokens_per_param
        );
        if tokens_per_param < 1.0 {
            warns += 1;
            println!("  [WARN] tok/param={:.2} (< 1.0) for scratch pretraining.", tokens_per_param);
        }
        if epochs > 4.0 {
            warns += 1;
            println!("  [WARN] corpus epochs={:.2}x (> 4.0x) risks memorization.", epochs);
        }
    }

    if let Some(sft_arg) = get_arg(args, "--sft") {
        let raw = fs::read_to_string(&sft_arg).map_err(|e| format!("open {sft_arg}: {e}"))?;
        let records: Vec<String> = if raw.contains("\n---\n") {
            raw.split("\n---\n").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
        } else {
            raw.lines().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
        };
        let mut unique = HashSet::new();
        let mut truncated = 0usize;
        let mut malformed_json = 0usize;
        let mut total_toks = 0usize;
        for rec in &records {
            unique.insert(rec.as_str());
            let ntok = tok.encode(rec).len();
            total_toks += ntok;
            if ntok > seq_len + 1 {
                truncated += 1;
            }
            // Only lint assistant tool calls (skip system prompt & <|tool_result|> file contents)
            let mut body = rec.as_str();
            if let Some(a_idx) = body.find("<|im_start|>assistant") {
                body = &body[a_idx..];
            }
            let mut stripped = String::with_capacity(body.len());
            let mut cur = body;
            while let Some(rs) = cur.find("<|tool_result|>") {
                stripped.push_str(&cur[..rs]);
                let after = &cur[rs + 15..];
                if let Some(re) = after.find("<|/tool_result|>") {
                    cur = &after[re + 16..];
                } else {
                    cur = "";
                    break;
                }
            }
            stripped.push_str(cur);
            let mut rest = stripped.as_str();
            while let Some(s) = rest.find("<|tool_call|>") {
                let after = &rest[s + 13..];
                if let Some(e) = after.find("<|/tool_call|>") {
                    if helium_core::json::parse_json(after[..e].trim()).is_err() {
                        malformed_json += 1;
                    }
                    rest = &after[e + 14..];
                } else {
                    malformed_json += 1;
                    break;
                }
            }
        }
        let n = records.len().max(1);
        let dup_pct = 100.0 * (records.len().saturating_sub(unique.len())) as f64 / n as f64;
        let trunc_pct = 100.0 * truncated as f64 / n as f64;
        let avg_tok = total_toks as f64 / n as f64;
        let sft_epochs = (sft_steps * batch_size) as f64 / n as f64;
        let rec_lo = ((2 * records.len()) / batch_size.max(1)).max(10);
        let rec_hi = ((4 * records.len()) / batch_size.max(1)).max(rec_lo);

        println!(
            "  sft dataset         : {} ({} examples, {:.1}% dups, avg {:.0} tok, {:.1}% > seq_len={})",
            sft_arg, records.len(), dup_pct, avg_tok, trunc_pct, seq_len
        );
        println!(
            "  sft schedule        : sft_steps={} * batch={} -> {:.2} epochs (recommended 2-4 epochs: --sft-steps {}..{})",
            sft_steps, batch_size, sft_epochs, rec_lo, rec_hi
        );
        if malformed_json > 0 {
            fails += 1;
            println!("  [FAIL] found {} malformed <|tool_call|> JSON block(s) in SFT data!", malformed_json);
        } else {
            println!("  [PASS] all <|tool_call|> JSON blocks parsed cleanly.");
        }
        if sft_epochs > 5.0 {
            warns += 1;
            println!(
                "  [WARN] SFT epochs={:.2}x (> 5.0x) will memorize trajectories! Lower --sft-steps to {}..{} or add more diverse examples.",
                sft_epochs, rec_lo, rec_hi
            );
        } else if sft_epochs < 1.0 {
            warns += 1;
            println!("  [WARN] SFT epochs={:.2}x (< 1.0x) may underfit.", sft_epochs);
        } else {
            println!("  [PASS] SFT epoch budget ({:.2}x) is in the sweet spot (1-5x).", sft_epochs);
        }
        if trunc_pct > 10.0 {
            warns += 1;
            println!("  [WARN] {:.1}% of SFT trajectories exceed seq_len={}; consider increasing --seq-len.", trunc_pct, seq_len);
        }
    }

    println!(
        "  cost estimate       : {:.2}h @ ${:.2}/hr (~{:.0} tok/s) => ~${:.2} (pretrain only)",
        est_hours, gpu_hourly, est_tok_s, est_cost
    );

    // GPU memory estimate for the GPU-resident CUDA trainer (fp32 params/grads/Adam moments plus
    // per-row activations kept for backward), so batch sizes that would OOM are caught up front.
    {
        let train_cfg_mem = parse_train_cfg(args, "unused.hsf").unwrap_or_default();
        let world_size = train_cfg_mem.devices.len().max(1);
        let zero_stage = train_cfg_mem.zero_stage;
        let rows = (batch_size * seq_len) as f64;
        let (d, h, v) = (cfg.dim as f64, cfg.hidden_dim as f64, cfg.vocab_size as f64);
        let q = (cfg.n_heads * cfg.head_dim) as f64;
        let kv = (cfg.n_kv_heads * cfg.head_dim) as f64;
        let per_layer = 4.0 * d + 3.0 * q + 3.0 * kv + 3.0 * h + 2.0 * cfg.n_heads as f64 + 4.0;
        let global = 2.0 * v + 6.0 * d + 3.0 * h + 3.0 * q + 3.0 * kv;
        let act_bytes = rows * 4.0 * (cfg.n_layers as f64 * per_layer + global);
        let opt_bytes_per_param = if zero_stage == 1 && world_size > 1 {
            8.0 / world_size as f64
        } else {
            8.0
        };
        let param_bytes = params as f64 * (8.0 + opt_bytes_per_param);
        let total_gb = (act_bytes + param_bytes) / 1e9;
        let gpu_gb: f64 = get_arg(args, "--gpu-mem-gb").and_then(|v| v.parse().ok()).unwrap_or(80.0);
        println!(
            "  gpu memory estimate : {:.1} GB (activations {:.1} GB @ {} rows/micro-batch + weights/grads/Adam {:.2} GB, zero_stage={}, devices={}) of {:.0} GB",
            total_gb,
            act_bytes / 1e9,
            batch_size * seq_len,
            param_bytes / 1e9,
            zero_stage,
            world_size,
            gpu_gb
        );
        if total_gb > 0.9 * gpu_gb {
            fails += 1;
            println!("  [FAIL] estimated GPU memory exceeds 90% of {gpu_gb:.0} GB; lower --batch-size and raise --grad-accum.");
        }
    }

    if has_flag(args, "--dry-run") {
        // Pilot run: the REAL architecture on REAL shard batches with the configured learning rate.
        // Catches divergence, NaNs, bad LR, or broken data before any GPU money is spent.
        let lr: f32 = get_arg(args, "--lr").and_then(|v| v.parse().ok()).unwrap_or(1e-3);
        let mut model = Transformer::new(cfg.clone(), 42)?;
        let mut opt = AdamW::new(
            &model,
            AdamWConfig { lr, min_lr: lr, warmup_steps: 2, total_steps: 1000, ..Default::default() },
        );
        let mut grads = model.alloc_grads();
        let dry_seq = seq_len.min(128);
        let dry_batch = 4usize;
        let shards = get_arg(args, "--bin").map(PathBuf::from).filter(|p| p.is_dir());
        let ds = match shards {
            Some(p) => Some(ShardedMmapDataset::open_dir(&p)?),
            None => None,
        };
        let mut rng = helium_core::Rng::new(7);
        let fixed: Vec<i32> = (0..dry_batch * (dry_seq + 1)).map(|i| ((i * 7) % 97) as i32 + 20).collect();
        let mut losses = Vec::new();
        let pilot_steps = 12;
        let t0 = Instant::now();
        for _ in 0..pilot_steps {
            let (tokens, targets) = match &ds {
                Some(d) => d.sample_batch(dry_batch, dry_seq, &mut rng),
                None => {
                    let mut inp = Vec::new();
                    let mut tgt = Vec::new();
                    for b in 0..dry_batch {
                        let row = &fixed[b * (dry_seq + 1)..(b + 1) * (dry_seq + 1)];
                        inp.extend_from_slice(&row[..dry_seq]);
                        tgt.extend_from_slice(&row[1..]);
                    }
                    (inp, tgt)
                }
            };
            for g in &mut grads {
                g.zero_grad();
            }
            let (l, _) = model.forward_backward(&tokens, &targets, dry_batch, dry_seq, -100, &mut grads);
            if !l.is_finite() {
                return Err(format!("Dry-run produced non-finite loss: {l}"));
            }
            let (gn, _) = opt.step(&mut model, &grads);
            if !gn.is_finite() {
                return Err(format!("Dry-run produced non-finite gradient norm: {gn}"));
            }
            losses.push(l);
        }
        let head = losses[..3].iter().sum::<f32>() / 3.0;
        let tail = losses[pilot_steps - 3..].iter().sum::<f32>() / 3.0;
        println!(
            "  pilot ({}, real arch, {} steps @ lr {lr:.1e}, {:.1}s): loss {:.3} -> {:.3} {:?}",
            backend_name(),
            pilot_steps,
            t0.elapsed().as_secs_f32(),
            head,
            tail,
            losses.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>()
        );
        if tail < head {
            println!("  [PASS] pilot loss decreases with the configured architecture, data and learning rate.");
        } else {
            warns += 1;
            println!("  [WARN] pilot loss did not decrease ({head:.3} -> {tail:.3}); learning rate may be too high or data broken.");
        }
    }

    let verdict = if fails > 0 { "FAIL" } else if warns > 0 { "WARN" } else { "PASS" };
    println!("=== Verdict: {verdict} (fails={fails}, warns={warns}) ===");
    if fails > 0 {
        return Err(format!("Preflight failed with {fails} error(s)"));
    }
    Ok(())
}

struct CookPreset {
    model_cfg: ModelConfig,
    default_vocab: usize,
    default_steps: usize,
    default_seq_len: usize,
    default_batch_size: usize,
    default_lr: f32,
}

fn cook_preset(size: &str, vocab_override: Option<usize>) -> Result<CookPreset, String> {
    let make = |dim, n_layers, n_heads, n_kv_heads, hidden_dim, max_seq_len, rope_theta, vocab| {
        let mut cfg = ModelConfig::nano(vocab);
        cfg.dim = dim;
        cfg.n_layers = n_layers;
        cfg.n_heads = n_heads;
        cfg.n_kv_heads = n_kv_heads;
        cfg.head_dim = dim / n_heads;
        cfg.hidden_dim = hidden_dim;
        cfg.max_seq_len = max_seq_len;
        cfg.rope_theta = rope_theta;
        cfg.qk_norm = true;
        cfg.tie_word_embeddings = true;
        cfg.qkv_bias = false;
        cfg
    };
    match size.to_lowercase().as_str() {
        "tiny" => {
            let vocab = vocab_override.unwrap_or(1024);
            Ok(CookPreset {
                model_cfg: make(128, 4, 4, 2, 352, 256, 10_000.0, vocab),
                default_vocab: vocab,
                default_steps: 40,
                default_seq_len: 64,
                default_batch_size: 4,
                default_lr: 3e-3,
            })
        }
        "50m" => {
            let vocab = vocab_override.unwrap_or(16384);
            Ok(CookPreset {
                model_cfg: make(512, 12, 8, 4, 1408, 1024, 10_000.0, vocab),
                default_vocab: vocab,
                default_steps: 5000,
                default_seq_len: 512,
                default_batch_size: 8,
                default_lr: 1e-3,
            })
        }
        "150m" => {
            let vocab = vocab_override.unwrap_or(32768);
            Ok(CookPreset {
                model_cfg: make(768, 16, 12, 4, 2048, 2048, 50_000.0, vocab),
                default_vocab: vocab,
                default_steps: 10000,
                default_seq_len: 1024,
                default_batch_size: 8,
                default_lr: 8e-4,
            })
        }
        "350m" => {
            let vocab = vocab_override.unwrap_or(32768);
            Ok(CookPreset {
                model_cfg: make(1024, 24, 16, 4, 2816, 2048, 100_000.0, vocab),
                default_vocab: vocab,
                default_steps: 20000,
                default_seq_len: 1024,
                default_batch_size: 8,
                default_lr: 6e-4,
            })
        }
        "750m" => {
            let vocab = vocab_override.unwrap_or(32768);
            Ok(CookPreset {
                model_cfg: make(1536, 24, 16, 4, 4096, 4096, 100_000.0, vocab),
                default_vocab: vocab,
                default_steps: 30000,
                default_seq_len: 2048,
                default_batch_size: 4,
                default_lr: 4e-4,
            })
        }
        "1b" | "coder-1b" => {
            let vocab = vocab_override.unwrap_or(32768);
            let mut cfg = ModelConfig::coder_1b(vocab);
            cfg.qk_norm = true;
            Ok(CookPreset {
                model_cfg: cfg,
                default_vocab: vocab,
                default_steps: 40000,
                default_seq_len: 2048,
                default_batch_size: 4,
                default_lr: 3e-4,
            })
        }
        other => Err(format!(
            "Unknown --size '{other}'. Available: tiny, 50m, 150m, 350m, 750m, 1b"
        )),
    }
}

/// Turnkey, resumable end-to-end from-scratch model training pipeline:
/// Stage 0: Tokenizer + binary corpus preparation
/// Stage 1: Base Pretraining (Muon + WSD + doc-mask + z-loss + spike-guard)
/// Stage 2: Optional Midtrain / Cooldown + EMA weight averaging
/// Stage 3: Optional SFT (chat/instruction tuning)
/// Stage 4: Optional DPO (preference alignment)
/// Stage 5: Optional GGUF export + sample generation verification
pub fn cmd_cook(args: &[String]) -> Result<(), String> {
    let t_all = Instant::now();
    let size = get_arg(args, "--size").unwrap_or_else(|| "tiny".into());
    let out_dir = PathBuf::from(get_arg(args, "--out").unwrap_or_else(|| format!("runs/cook_{size}")));
    let force = has_flag(args, "--force");
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Failed to create output directory {}: {e}", out_dir.display()))?;

    let vocab_override: Option<usize> = match get_arg(args, "--vocab-size") {
        Some(v) => Some(v.parse().map_err(|e| format!("invalid --vocab-size: {e}"))?),
        None => None,
    };
    let preset = cook_preset(&size, vocab_override)?;

    let mut corpus_path = get_arg(args, "--corpus")
        .or_else(|| get_arg(args, "--data"))
        .map(PathBuf::from);
    let bin_arg = get_arg(args, "--bin").map(PathBuf::from);
    if corpus_path.is_none() && bin_arg.is_none() {
        if let Some(dataset) = get_arg(args, "--dataset") {
            let fetched = out_dir.join("corpus.txt");
            if fetched.is_file() && !force {
                println!("[Helium Cook] Stage 00: reusing fetched dataset {}", fetched.display());
            } else {
                let default_mb = if size.eq_ignore_ascii_case("tiny") { "2" } else { "32" };
                let ds_mb = get_arg(args, "--dataset-mb").unwrap_or_else(|| default_mb.into());
                let mut fetch_args = vec![
                    "--dataset".into(),
                    dataset,
                    "--out".into(),
                    fetched.to_string_lossy().into_owned(),
                    "--max-mb".into(),
                    ds_mb,
                ];
                if let Some(c) = get_arg(args, "--dataset-config") {
                    fetch_args.push("--config".into());
                    fetch_args.push(c);
                }
                if let Some(s) = get_arg(args, "--dataset-split") {
                    fetch_args.push("--split".into());
                    fetch_args.push(s);
                }
                if let Some(col) = get_arg(args, "--dataset-column") {
                    fetch_args.push("--column".into());
                    fetch_args.push(col);
                }
                println!("[Helium Cook] Stage 00: fetching dataset into {}...", fetched.display());
                crate::cmd_data::cmd_fetch_data(&fetch_args)?;
            }
            corpus_path = Some(fetched);
        } else {
            return Err("Provide --corpus <path>, --bin <tokens.bin|shards_dir>, or --dataset <preset|org/repo> for `helium cook`".into());
        }
    }

    // --- Stage 0: Tokenizer ---
    let tok_path = if let Some(tp) = get_arg(args, "--tok") {
        PathBuf::from(tp)
    } else {
        let p = out_dir.join("tokenizer.hsftok");
        if p.is_file() && !force {
            println!("[Helium Cook] Stage 0: reusing tokenizer {}", p.display());
        } else {
            let corpus = corpus_path
                .as_ref()
                .ok_or("Missing --tok when using --bin without --corpus")?;
            let sample_mb: usize = get_arg(args, "--sample-mb")
                .and_then(|v| v.parse().ok())
                .unwrap_or(32);
            let text = helium_train::collect_corpus_text_balanced(corpus, sample_mb * 1024 * 1024)?;
            let t0 = Instant::now();
            println!(
                "[Helium Cook] Stage 0: training BPE tokenizer (target vocab={}) on {:.2} MB...",
                preset.default_vocab,
                text.len() as f64 / 1e6
            );
            let bpe = helium_tokenizer::BpeTokenizer::train(&text, preset.default_vocab);
            bpe.save(&p)?;
            println!(
                "[Helium Cook] Stage 0: saved tokenizer (vocab={}) -> {} ({:.2}s)",
                bpe.vocab_size(),
                p.display(),
                t0.elapsed().as_secs_f32()
            );
        }
        p
    };
    let tok = Tokenizer::load_auto(&tok_path)?;

    let mut model_cfg = preset.model_cfg;
    model_cfg.vocab_size = tok.vocab_size();
    apply_arch_overrides(&mut model_cfg, args)?;

    // --- Stage 0b: Prepare binary token stream ---
    let data_bin = if let Some(bp) = bin_arg {
        bp
    } else {
        let p = out_dir.join("tokens.bin");
        if p.is_file() && !force {
            println!("[Helium Cook] Stage 0b: reusing tokenized corpus {}", p.display());
        } else {
            let corpus = corpus_path.as_ref().unwrap();
            let max_mb: usize = get_arg(args, "--max-mb")
                .and_then(|v| v.parse().ok())
                .unwrap_or(512);
            let text = collect_corpus_text(corpus, max_mb * 1024 * 1024)?;
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
            let t0 = Instant::now();
            let ids = tok.encode_parallel(&text, threads);
            let ds = TokenDataset { tokens: ids };
            ds.save_bin(&p)?;
            println!(
                "[Helium Cook] Stage 0b: prepared {} tokens -> {} ({:.2}s)",
                ds.tokens.len(),
                p.display(),
                t0.elapsed().as_secs_f32()
            );
        }
        p
    };

    let midtrain_steps: usize = get_arg(args, "--midtrain-steps")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    // Build Stage 1 TrainConfig with modern from-scratch defaults.
    let stage1_out = out_dir.join("stage1_base.hsf");
    let mut base_cfg = parse_train_cfg(args, &stage1_out.to_string_lossy())?;
    base_cfg.checkpoint_out = stage1_out.clone();
    base_cfg.eos_id = tok.eos_id();
    if get_arg(args, "--steps").is_none() {
        base_cfg.steps = preset.default_steps;
    }
    if get_arg(args, "--seq-len").is_none() {
        base_cfg.seq_len = preset.default_seq_len;
    }
    if get_arg(args, "--batch-size").is_none() {
        base_cfg.batch_size = preset.default_batch_size;
    }
    if get_arg(args, "--lr").is_none() {
        base_cfg.lr = preset.default_lr;
        base_cfg.min_lr = preset.default_lr * 0.1;
        base_cfg.muon_lr = preset.default_lr * 15.0;
    }
    if get_arg(args, "--optimizer").is_none() {
        base_cfg.optimizer = helium_core::OptimizerKind::Muon;
    }
    if get_arg(args, "--schedule").is_none() {
        base_cfg.schedule = LrSchedule::Wsd { decay_fraction: 0.15 };
    }
    if !has_flag(args, "--no-doc-mask") {
        base_cfg.doc_mask = true;
    }
    if get_arg(args, "--z-loss").is_none() {
        base_cfg.z_loss = 1e-4;
    }
    if get_arg(args, "--spike-mult").is_none() {
        base_cfg.spike_mult = 10.0;
    }
    if get_arg(args, "--ema-decay").is_none() && midtrain_steps == 0 {
        base_cfg.ema_decay = 0.99;
    }
    if get_arg(args, "--warmup").is_none() {
        base_cfg.warmup_steps = (base_cfg.steps / 10).max(1).min(200);
    }

    println!(
        "=== Helium Cook [{size}] ===\n  backend={} | params={} | dim={} layers={} heads={}/{} vocab={}\n  out={}",
        backend_name(),
        model_cfg.param_count(),
        model_cfg.dim,
        model_cfg.n_layers,
        model_cfg.n_heads,
        model_cfg.n_kv_heads,
        model_cfg.vocab_size,
        out_dir.display()
    );

    // Helper to run pretrain on either sharded dir or single mmap bin.
    let run_pretrain_on_bin =
        |mcfg: ModelConfig, tcfg: helium_train::TrainConfig, bin: &PathBuf| -> Result<(), String> {
            if bin.is_dir() {
                let weights = parse_mix_weights(get_arg(args, "--mix-weights").as_deref())?;
                let ds = ShardedMmapDataset::open_dir_weighted(bin, &weights)?;
                let _ = train_pretrain(mcfg, tcfg, &ds)?;
            } else {
                let ds = MmapTokenDataset::open(bin)?;
                let _ = train_pretrain(mcfg, tcfg, &ds)?;
            }
            Ok(())
        };

    // --- Stage 1: Base Pretraining ---
    if stage1_out.is_file() && !force {
        println!("[Helium Cook] Stage 1 (Base Pretrain): reusing {}", stage1_out.display());
    } else {
        println!(
            "[Helium Cook] Stage 1 (Base Pretrain): {} steps -> {}",
            base_cfg.steps,
            stage1_out.display()
        );
        run_pretrain_on_bin(model_cfg.clone(), base_cfg.clone(), &data_bin)?;
    }

    let mut latest_ckpt = {
        let ema = stage1_out.with_extension("ema.hsf");
        if midtrain_steps == 0 && ema.is_file() {
            ema
        } else {
            stage1_out.clone()
        }
    };

    // --- Stage 2: Optional Midtrain / Cooldown + EMA ---
    if midtrain_steps > 0 {
        let stage2_out = out_dir.join("stage2_midtrain.hsf");
        if stage2_out.is_file() && !force {
            println!("[Helium Cook] Stage 2 (Midtrain/EMA): reusing {}", stage2_out.display());
        } else {
            let mut mid_cfg = base_cfg.clone();
            mid_cfg.resume_from = Some(stage1_out.clone());
            mid_cfg.checkpoint_out = stage2_out.clone();
            mid_cfg.steps = base_cfg.steps + midtrain_steps;
            mid_cfg.lr = base_cfg.lr * 0.25;
            mid_cfg.min_lr = base_cfg.lr * 0.02;
            mid_cfg.muon_lr = base_cfg.muon_lr * 0.25;
            mid_cfg.schedule = LrSchedule::Cosine;
            mid_cfg.ema_decay = get_arg(args, "--ema-decay")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.99);
            println!(
                "[Helium Cook] Stage 2 (Midtrain/EMA): +{} steps (ema={:.3}) -> {}",
                midtrain_steps,
                mid_cfg.ema_decay,
                stage2_out.display()
            );
            run_pretrain_on_bin(model_cfg.clone(), mid_cfg, &data_bin)?;
        }
        let ema2 = stage2_out.with_extension("ema.hsf");
        latest_ckpt = if ema2.is_file() { ema2 } else { stage2_out };
    }

    // --- Stage 3: Optional SFT ---
    if let Some(sft_path) = get_arg(args, "--sft") {
        let stage3_out = out_dir.join("stage3_sft.hsf");
        if stage3_out.is_file() && !force {
            println!("[Helium Cook] Stage 3 (SFT): reusing {}", stage3_out.display());
        } else {
            let sft_steps: usize = get_arg(args, "--sft-steps")
                .and_then(|v| v.parse().ok())
                .unwrap_or(200);
            let mut sft_cfg = base_cfg.clone();
            sft_cfg.resume_from = Some(latest_ckpt.clone());
            sft_cfg.checkpoint_out = stage3_out.clone();
            sft_cfg.steps = sft_steps;
            sft_cfg.lr = (base_cfg.lr * 0.1).min(1e-4);
            sft_cfg.min_lr = sft_cfg.lr * 0.1;
            sft_cfg.optimizer = helium_core::OptimizerKind::AdamW;
            sft_cfg.schedule = LrSchedule::Cosine;
            sft_cfg.ema_decay = 0.0;
            println!(
                "[Helium Cook] Stage 3 (SFT): {} steps from {} -> {}",
                sft_steps,
                latest_ckpt.display(),
                stage3_out.display()
            );
            let sft_ds = SftDataset::from_file_any(&PathBuf::from(sft_path), &tok, sft_cfg.seq_len)?;
            let _ = train_sft(model_cfg.clone(), sft_cfg, &sft_ds)?;
        }
        latest_ckpt = stage3_out;
    }

    // --- Stage 4: Optional DPO ---
    if let Some(dpo_path) = get_arg(args, "--dpo") {
        let stage4_out = out_dir.join("stage4_dpo.hsf");
        if stage4_out.is_file() && !force {
            println!("[Helium Cook] Stage 4 (DPO): reusing {}", stage4_out.display());
        } else {
            let dpo_steps = get_arg(args, "--dpo-steps").unwrap_or_else(|| "50".into());
            let dpo_args = vec![
                "--ckpt".into(),
                latest_ckpt.to_string_lossy().into_owned(),
                "--tok".into(),
                tok_path.to_string_lossy().into_owned(),
                "--data".into(),
                dpo_path,
                "--steps".into(),
                dpo_steps,
                "--out".into(),
                stage4_out.to_string_lossy().into_owned(),
            ];
            println!(
                "[Helium Cook] Stage 4 (DPO): from {} -> {}",
                latest_ckpt.display(),
                stage4_out.display()
            );
            cmd_dpo(&dpo_args)?;
        }
        latest_ckpt = stage4_out;
    }

    // --- Stage 5: Optional GGUF Export ---
    if has_flag(args, "--export-gguf") {
        let gguf_out = out_dir.join("final.gguf");
        let quant = get_arg(args, "--quant").unwrap_or_else(|| "q8_0".into());
        println!(
            "[Helium Cook] Stage 5 (GGUF Export): {} ({quant}) -> {}",
            latest_ckpt.display(),
            gguf_out.display()
        );
        let export_args = vec![
            "--ckpt".into(),
            latest_ckpt.to_string_lossy().into_owned(),
            "--tok".into(),
            tok_path.to_string_lossy().into_owned(),
            "--quant".into(),
            quant,
            "--out".into(),
            gguf_out.to_string_lossy().into_owned(),
        ];
        crate::cmd_infer::cmd_export_gguf(&export_args)?;
    }

    // --- Sample verification ---
    if !has_flag(args, "--no-sample") {
        let prompt = get_arg(args, "--sample-prompt").unwrap_or_else(|| "The ".into());
        let gen_args = vec![
            "--ckpt".into(),
            latest_ckpt.to_string_lossy().into_owned(),
            "--tok".into(),
            tok_path.to_string_lossy().into_owned(),
            "--prompt".into(),
            prompt,
            "--max-tokens".into(),
            "32".into(),
            "--temp".into(),
            "0.7".into(),
        ];
        println!("[Helium Cook] Sample generation from {}:", latest_ckpt.display());
        let _ = crate::cmd_infer::cmd_generate(&gen_args);
    }

    println!(
        "=== Helium Cook Complete in {:.1}s ===\n  final checkpoint: {}\n  tokenizer: {}",
        t_all.elapsed().as_secs_f32(),
        latest_ckpt.display(),
        tok_path.display()
    );
    Ok(())
}
