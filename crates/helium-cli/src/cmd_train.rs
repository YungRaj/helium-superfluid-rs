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
