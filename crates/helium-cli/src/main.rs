use helium_agent::{generate_text, run_agent, run_repl, AgentConfig};
use helium_core::checkpoint::{load_checkpoint, save_checkpoint};
use helium_core::lora::LoraConfig;
use helium_core::safetensors::{load_hf_config, load_safetensors};
use helium_core::{ModelConfig, SamplerConfig, Transformer};
use helium_kernels::{auto_select_backend, backend_name, set_backend, DeviceBackend};
use helium_serve::{serve, ServeState};
use helium_tokenizer::{BpeTokenizer, Tokenizer};
use helium_train::{
    collect_corpus_text, train_dpo, train_grpo, train_lora, train_pretrain, train_sft,
    MmapTokenDataset, SftDataset, ShardedMmapDataset, TokenDataset, TrainConfig,
};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

fn print_usage() {
    println!(
        r#"Helium Superfluid (HSF) - Full-Stack Rust + C++20 LLM & Agentic AI Framework

USAGE:
  helium tokenize --data <path> --out <tok.hsftok> [--vocab-size 2048]
  helium prepare  --data <path> --tok <tok> --out <tokens.bin>
  helium train    (--data <path> | --bin <tokens.bin>) --tok <tok> --out <ckpt.hsf> [options]
  helium sft      --data <sft.txt> --tok <tok> --out <ckpt.hsf> [options]
  helium lora     (--ckpt <base.hsf> | --safetensors <m.safetensors> --hf-config <c.json>) --data <sft.txt> --tok <tok> --out <adapted.hsf>
  helium grpo     (--ckpt <base.hsf> | --safetensors <m.safetensors> --hf-config <c.json>) --prompts <p.txt> --tok <tok> --verify <cmd> --out <rl.hsf>
  helium dpo      (--ckpt <base.hsf> | --safetensors <m.safetensors> --hf-config <c.json>) --data <pairs.jsonl> --tok <tok> --out <dpo.hsf>
  helium serve    (--ckpt <ckpt.hsf> | --safetensors <m.safetensors> --hf-config <c.json>) --tok <tok> [--port 8080] [--model-id helium-superfluid]
  helium generate (--ckpt <ckpt.hsf> | --safetensors <m.safetensors> --hf-config <c.json>) --tok <tok> --prompt <text>
  helium agent    (--ckpt <ckpt.hsf> | --safetensors <m.safetensors> --hf-config <c.json>) --tok <tok> --prompt <text>
  helium chat     (--ckpt <ckpt.hsf> | --safetensors <m.safetensors> --hf-config <c.json>) --tok <tok> [--workspace .]
  helium bench    [--preset nano|small] [--steps 5] [--backend auto|cpu|metal|cuda|tpu]

OPTIONS:
  --backend <auto|cpu|metal|cuda|tpu>     Compute backend (default: auto)
  --preset <nano|small|medium|coder-1b>   Model size preset (default: nano)
  --steps <N>                             Training steps (default: 200)
  --batch-size <B>                        Micro-batch size (default: 4)
  --seq-len <S>                           Sequence length (default: 128)
  --grad-accum <G>                        Gradient accumulation steps (default: 1)
  --grad-checkpoint                       Enable activation checkpointing
  --rank <R>                              LoRA rank (default: 16)
  --lr <LR>                               Peak learning rate (default: 6e-4)
  --resume <ckpt.hsf>                     Resume weights/optimizer from checkpoint
  --max-tokens <N>                        Max new tokens for generation (default: 256)
  --temp <T>                              Sampling temperature (default: 0.7)
  --quantize <fp32|q8>                    Inference weight precision (default: fp32)
  --threads <N>                           Override C++ kernel thread pool size
"#
    );
}

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn configure_backend(args: &[String]) {
    match get_arg(args, "--backend").as_deref() {
        Some("cpu") => set_backend(DeviceBackend::Cpu),
        Some("metal") => set_backend(DeviceBackend::Metal),
        Some("cuda") => set_backend(DeviceBackend::Cuda),
        Some("tpu") => set_backend(DeviceBackend::Tpu),
        _ => {
            auto_select_backend();
        }
    }
}

fn load_model_from_args(args: &[String]) -> Result<(Transformer, usize), String> {
    if let Some(ckpt) = get_arg(args, "--ckpt") {
        return load_checkpoint(&PathBuf::from(ckpt), None);
    }
    if let (Some(st), Some(cfg_path)) = (get_arg(args, "--safetensors"), get_arg(args, "--hf-config")) {
        let cfg = load_hf_config(&PathBuf::from(cfg_path))?;
        let model = load_safetensors(&PathBuf::from(st), cfg)?;
        return Ok((model, 0));
    }
    Err("Provide either --ckpt <file.hsf> or --safetensors <model.safetensors> --hf-config <config.json>".into())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return;
    }

    if let Some(t) = get_arg(&args, "--threads") {
        if let Ok(n) = t.parse::<usize>() {
            helium_kernels::set_num_threads(n);
        }
    }
    configure_backend(&args);

    let cmd = args[1].as_str();
    let res: Result<(), String> = match cmd {
        "tokenize" => cmd_tokenize(&args[2..]),
        "prepare" => cmd_prepare(&args[2..]),
        "train" => cmd_train(&args[2..]),
        "sft" => cmd_sft(&args[2..]),
        "lora" => cmd_lora(&args[2..]),
        "grpo" => cmd_grpo(&args[2..]),
        "grpo-agent" => cmd_grpo_agent(&args[2..]),
        "dpo" => cmd_dpo(&args[2..]),
        "serve" => cmd_serve(&args[2..]),
        "generate" => cmd_generate(&args[2..]),
        "agent" => cmd_agent(&args[2..]),
        "chat" => cmd_chat(&args[2..]),
        "eval" => cmd_eval(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("Unknown subcommand '{other}'. Run `helium --help`.")),
    };

    if let Err(e) = res {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

fn cmd_tokenize(args: &[String]) -> Result<(), String> {
    let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data")?);
    let out_path = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out")?);
    let vocab_size: usize = get_arg(args, "--vocab-size")
        .unwrap_or_else(|| "2048".into())
        .parse()
        .map_err(|e| format!("{e}"))?;

    println!("Collecting corpus from {}...", data_path.display());
    let text = collect_corpus_text(&data_path, 32 * 1024 * 1024)?;
    println!("Training byte-level BPE tokenizer (target vocab_size={vocab_size}) on {} bytes...", text.len());
    let t0 = Instant::now();
    let tok = BpeTokenizer::train(&text, vocab_size);
    tok.save(&out_path)?;
    println!(
        "Saved tokenizer (vocab_size={}, {} merges) to {} in {:.2}s",
        tok.vocab_size(),
        tok.merges.len(),
        out_path.display(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

fn cmd_prepare(args: &[String]) -> Result<(), String> {
    let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data")?);
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
    let out_path = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out")?);

    let tok = Tokenizer::load_auto(&tok_path)?;
    let text = collect_corpus_text(&data_path, 512 * 1024 * 1024)?;
    let ids = tok.encode(&text);
    let ds = TokenDataset { tokens: ids };
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    ds.save_bin(&out_path)?;
    println!("Prepared {} tokens -> {}", ds.tokens.len(), out_path.display());
    Ok(())
}

fn parse_train_cfg(args: &[String], default_out: &str) -> Result<TrainConfig, String> {
    let mut cfg = TrainConfig::default();
    if let Some(v) = get_arg(args, "--steps") {
        cfg.steps = v.parse().map_err(|e| format!("{e}"))?;
    }
    if let Some(v) = get_arg(args, "--batch-size") {
        cfg.batch_size = v.parse().map_err(|e| format!("{e}"))?;
    }
    if let Some(v) = get_arg(args, "--seq-len") {
        cfg.seq_len = v.parse().map_err(|e| format!("{e}"))?;
    }
    if let Some(v) = get_arg(args, "--grad-accum") {
        cfg.grad_accum_steps = v.parse().map_err(|e| format!("{e}"))?;
    }
    if let Some(v) = get_arg(args, "--log-every") {
        cfg.log_every = v.parse().map_err(|e| format!("{e}"))?;
    }
    if let Some(v) = get_arg(args, "--lr") {
        cfg.lr = v.parse().map_err(|e| format!("{e}"))?;
        cfg.min_lr = cfg.lr * 0.1;
    }
    cfg.grad_checkpoint = has_flag(args, "--grad-checkpoint");
    cfg.checkpoint_out = PathBuf::from(
        get_arg(args, "--out").unwrap_or_else(|| default_out.to_string()),
    );
    cfg.resume_from = get_arg(args, "--resume").map(PathBuf::from);
    Ok(cfg)
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
    let preset = get_arg(args, "--preset").unwrap_or_else(|| "nano".into());
    let tok = Tokenizer::load_auto(&tok_path)?;
    let model_cfg = ModelConfig::from_preset(&preset, tok.vocab_size())?;
    let train_cfg = parse_train_cfg(args, "checkpoints/helium_pretrain.hsf")?;

    let model = if let Some(bin_path) = get_arg(args, "--bin") {
        let p = PathBuf::from(bin_path);
        if p.is_dir() {
            let ds = ShardedMmapDataset::open_dir(&p)?;
            println!("Backend: {} | Sharded mmap dataset: {} shards", backend_name(), ds.shards.len());
            train_pretrain(model_cfg, train_cfg.clone(), &ds)?
        } else {
            let ds = MmapTokenDataset::open(&p)?;
            println!("Backend: {} | Mmap dataset: {} tokens", backend_name(), ds.len);
            train_pretrain(model_cfg, train_cfg.clone(), &ds)?
        }
    } else {
        let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data or --bin")?);
        let text = collect_corpus_text(&data_path, 64 * 1024 * 1024)?;
        let ds = TokenDataset { tokens: tok.encode(&text) };
        println!("Backend: {} | Tokenized dataset: {} tokens", backend_name(), ds.tokens.len());
        train_pretrain(model_cfg, train_cfg.clone(), &ds)?
    };
    save_checkpoint(&train_cfg.checkpoint_out, &model, None)?;
    Ok(())
}

fn cmd_sft(args: &[String]) -> Result<(), String> {
    let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data")?);
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
    let preset = get_arg(args, "--preset").unwrap_or_else(|| "nano".into());

    let tok = BpeTokenizer::load(&tok_path)?;
    let model_cfg = ModelConfig::from_preset(&preset, tok.vocab_size())?;
    let train_cfg = parse_train_cfg(args, "checkpoints/helium_sft.hsf")?;

    let dataset = SftDataset::from_file(&data_path, &tok, train_cfg.seq_len)?;
    let _ = train_sft(model_cfg, train_cfg, &dataset)?;
    Ok(())
}

fn cmd_lora(args: &[String]) -> Result<(), String> {
    let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data")?);
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
    let rank: usize = get_arg(args, "--rank")
        .unwrap_or_else(|| "16".into())
        .parse()
        .map_err(|e| format!("{e}"))?;

    let (model, _) = load_model_from_args(args)?;
    let tok = BpeTokenizer::load(&tok_path)?;
    let train_cfg = parse_train_cfg(args, "checkpoints/helium_lora.hsf")?;
    let dataset = SftDataset::from_file(&data_path, &tok, train_cfg.seq_len)?;
    let lora_cfg = LoraConfig {
        rank,
        alpha: (rank * 2) as f32,
    };
    let _ = train_lora(model, lora_cfg, train_cfg, &dataset)?;
    Ok(())
}

fn cmd_grpo(args: &[String]) -> Result<(), String> {
    let prompts_path = PathBuf::from(get_arg(args, "--prompts").ok_or("Missing --prompts")?);
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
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
    let tok = Tokenizer::load_auto(&tok_path)?;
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

fn cmd_grpo_agent(args: &[String]) -> Result<(), String> {
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
    let steps: usize = get_arg(args, "--steps").unwrap_or_else(|| "16".into()).parse().map_err(|e| format!("{e}"))?;
    let lr: f32 = get_arg(args, "--lr").unwrap_or_else(|| "2e-5".into()).parse().map_err(|e| format!("{e}"))?;
    let out = PathBuf::from(get_arg(args, "--out").unwrap_or_else(|| "checkpoints/helium_grpo_agent.hsf".into()));

    let (model, _) = load_model_from_args(args)?;
    let tok = Tokenizer::load_auto(&tok_path)?;

    let sys = "<|im_start|>system\nYou are Helium Superfluid, an autonomous coding AI.\nTools: read_file, write_file, edit_file, list_dir, grep_search, find_files, run_command.\nTo call a tool, output ONLY:\n<|tool_call|>{\"name\":\"list_dir\",\"path\":\".\"}<|/tool_call|>\nExample read_file: <|tool_call|>{\"name\":\"read_file\",\"path\":\"Cargo.toml\"}<|/tool_call|>\nWait for <|tool_result|> before answering.<|im_end|>\n";
    let tasks = [
        ("List the files in crates.", "list_dir"),
        ("Open crates/helium-core/src/lib.rs and tell me what it defines.", "read_file"),
        ("Search for pub struct Transformer in crates/helium-core.", "grep_search"),
        ("Check the Rust compiler version.", "run_command"),
        ("Run the workspace tests.", "run_command"),
        ("What is Helium Superfluid?", "direct"),
        ("Explain what a Transformer does.", "direct"),
    ];
    let prompts: Vec<String> = tasks
        .iter()
        .map(|(q, _)| format!("{sys}<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"))
        .collect();

    let anchor_ds = get_arg(args, "--sft-anchor")
        .and_then(|p| BpeTokenizer::load(&tok_path).ok().and_then(|bt| SftDataset::from_file(&PathBuf::from(p), &bt, 384).ok()));
    let anchor_ref = anchor_ds.as_ref().map(|ds| (ds, 0.35f32));

    let _ = train_grpo(model, &tok, &prompts, 4, 64, steps, lr, anchor_ref, &out, |prompt, completion| {
        let expected = tasks
            .iter()
            .find(|(q, _)| prompt.contains(q))
            .map(|(_, t)| *t)
            .unwrap_or("direct");
        let mut reward = 0.0f32;
        if completion.contains("<|thought|>") && completion.contains("<|/thought|>") {
            reward += 0.3;
        }
        if expected == "direct" {
            if !completion.contains("<|tool_call|>") && completion.len() > 20 {
                reward += 0.7;
            }
        } else if let Some(s) = completion.find("<|tool_call|>") {
            let after = &completion[s + "<|tool_call|>".len()..];
            if let Some(e) = after.find("<|/tool_call|>") {
                let body = &after[..e];
                if body.contains(&format!("\"name\":\"{expected}\"")) {
                    reward += 0.7;
                } else if body.contains("\"name\"") {
                    reward += 0.2;
                }
            }
        }
        reward
    })?;
    Ok(())
}

fn cmd_dpo(args: &[String]) -> Result<(), String> {
    let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data (JSONL or TSV pairs)")?);
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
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

    let tok = Tokenizer::load_auto(&tok_path)?;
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

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
    let port: u16 = get_arg(args, "--port")
        .unwrap_or_else(|| "8080".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let model_id = get_arg(args, "--model-id").unwrap_or_else(|| "helium-superfluid".into());
    let use_q8 = get_arg(args, "--quantize").as_deref() == Some("q8");

    let tok = Tokenizer::load_auto(&tok_path)?;
    let (model, _) = load_model_from_args(args)?;
    let serve_model = if use_q8 {
        let q = helium_core::QuantizedTransformer::from_transformer(&model);
        drop(model);
        helium_serve::ServeModel::Q8(q)
    } else {
        helium_serve::ServeModel::Fp32(model)
    };
    let addr = format!("127.0.0.1:{port}");
    serve(
        &addr,
        ServeState {
            model: serve_model,
            tok,
            model_id,
        },
    )
}

fn cmd_generate(args: &[String]) -> Result<(), String> {
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
    let prompt = get_arg(args, "--prompt").ok_or("Missing --prompt")?;
    let max_tokens: usize = get_arg(args, "--max-tokens")
        .unwrap_or_else(|| "256".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let temp: f32 = get_arg(args, "--temp")
        .unwrap_or_else(|| "0.7".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let use_q8 = get_arg(args, "--quantize").as_deref() == Some("q8");

    let tok = Tokenizer::load_auto(&tok_path)?;
    let (model, step) = load_model_from_args(args)?;
    let sampler = SamplerConfig {
        temperature: temp,
        ..Default::default()
    };
    if use_q8 {
        let q = helium_core::QuantizedTransformer::from_transformer(&model);
        let params = model.config.param_count();
        let mem_mb = q.memory_bytes() as f64 / (1024.0 * 1024.0);
        drop(model);
        println!(
            "[Helium Generate] backend={} | quant=q8_0 ({:.1} MB) | step={} | params={}",
            backend_name(),
            mem_mb,
            step,
            params
        );
        print!("{prompt}");
        generate_text(&q, &tok, &prompt, max_tokens, &sampler, 42, true)?;
    } else {
        println!(
            "[Helium Generate] backend={} | quant=fp32 | step={} | params={}",
            backend_name(),
            step,
            model.config.param_count()
        );
        print!("{prompt}");
        generate_text(&model, &tok, &prompt, max_tokens, &sampler, 42, true)?;
    }
    Ok(())
}

fn cmd_agent(args: &[String]) -> Result<(), String> {
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
    let prompt = get_arg(args, "--prompt").ok_or("Missing --prompt")?;
    let workspace = PathBuf::from(get_arg(args, "--workspace").unwrap_or_else(|| ".".into()));
    let temp: f32 = get_arg(args, "--temp")
        .unwrap_or_else(|| "0.3".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let use_q8 = get_arg(args, "--quantize").as_deref() == Some("q8");

    let tok = Tokenizer::load_auto(&tok_path)?;
    let (model, step) = load_model_from_args(args)?;
    let skills_dir = get_arg(args, "--skills-dir").map(PathBuf::from);
    let mut cfg = AgentConfig {
        workspace: workspace.clone(),
        skills_dir,
        ..Default::default()
    };
    cfg.sampler.temperature = temp;
    if use_q8 {
        let q = helium_core::QuantizedTransformer::from_transformer(&model);
        let mem_mb = q.memory_bytes() as f64 / (1024.0 * 1024.0);
        drop(model);
        println!(
            "[Helium Agent] backend={} | quant=q8_0 ({:.1} MB) | step={} | temp={} | workspace={}",
            backend_name(),
            mem_mb,
            step,
            temp,
            workspace.display()
        );
        run_agent(&q, &tok, &prompt, &cfg)?;
    } else {
        println!(
            "[Helium Agent] backend={} | quant=fp32 | step={} | temp={} | workspace={}",
            backend_name(),
            step,
            temp,
            workspace.display()
        );
        run_agent(&model, &tok, &prompt, &cfg)?;
    }
    Ok(())
}

fn cmd_chat(args: &[String]) -> Result<(), String> {
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
    let workspace = PathBuf::from(get_arg(args, "--workspace").unwrap_or_else(|| ".".into()));
    let temp: f32 = get_arg(args, "--temp")
        .unwrap_or_else(|| "0.3".into())
        .parse()
        .map_err(|e| format!("{e}"))?;

    let tok = Tokenizer::load_auto(&tok_path)?;
    let (model, step) = load_model_from_args(args)?;
    println!(
        "[Helium Chat REPL] backend={} | step={} | params={} | workspace={}",
        backend_name(),
        step,
        model.config.param_count(),
        workspace.display()
    );
    let skills_dir = get_arg(args, "--skills-dir").map(PathBuf::from);
    let mut cfg = AgentConfig {
        workspace,
        skills_dir,
        ..Default::default()
    };
    cfg.sampler.temperature = temp;
    run_repl(&model, &tok, &cfg)?;
    Ok(())
}

fn cmd_eval(args: &[String]) -> Result<(), String> {
    let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data")?);
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
    let seq_len: usize = get_arg(args, "--seq-len").unwrap_or_else(|| "256".into()).parse().map_err(|e| format!("{e}"))?;
    let batch: usize = get_arg(args, "--batch-size").unwrap_or_else(|| "4".into()).parse().map_err(|e| format!("{e}"))?;

    let tok = Tokenizer::load_auto(&tok_path)?;
    let (model, step) = load_model_from_args(args)?;
    let text = collect_corpus_text(&data_path, 8 * 1024 * 1024)?;
    let ds = TokenDataset { tokens: tok.encode(&text) };
    let mut rng = helium_core::Rng::new(42);
    let (inputs, targets) = ds.sample_batch(batch, seq_len, &mut rng);
    let (loss, valid) = model.forward_loss(&inputs, &targets, batch, seq_len, -100);
    println!(
        "[Helium Eval] step={} | params={} | tokens={} | loss={:.4} | ppl={:.2}",
        step,
        model.config.param_count(),
        valid,
        loss,
        loss.exp().min(99999.9)
    );
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let preset = get_arg(args, "--preset").unwrap_or_else(|| "nano".into());
    let steps: usize = get_arg(args, "--steps")
        .unwrap_or_else(|| "5".into())
        .parse()
        .map_err(|e| format!("{e}"))?;

    let cfg = ModelConfig::from_preset(&preset, 2048)?;
    let model = Transformer::new(cfg.clone(), 42)?;
    let mut grads = model.alloc_grads();
    let seq_len = 128;
    let batch = 4;
    let tokens = vec![42i32; batch * seq_len];
    let targets = vec![43i32; batch * seq_len];

    println!(
        "[Helium Bench] backend={} | preset={} | params={} | threads={} | batch={} | seq_len={}",
        backend_name(),
        preset,
        cfg.param_count(),
        helium_kernels::get_num_threads(),
        batch,
        seq_len
    );

    let t0 = Instant::now();
    for _ in 0..steps {
        for g in &mut grads {
            g.zero_grad();
        }
        let _ = model.forward_backward(&tokens, &targets, batch, seq_len, -100, &mut grads);
    }
    let dt = t0.elapsed().as_secs_f32();
    let total_toks = steps * batch * seq_len;
    println!(
        "Done in {:.2}s -> {:.0} train tok/s",
        dt,
        total_toks as f32 / dt
    );
    Ok(())
}
