//! Helium Superfluid (`helium`) unified CLI binary.
//! Provides end-to-end commands for tokenization, dataset preparation, CPT packing,
//! custom architecture initialization, pretraining, SFT, LoRA, DPO, GRPO RL, RAG,
//! HuggingFace export, OpenAI-compatible serving, agentic execution, and preflight checks.

mod bench;
mod moe;

use helium_agent::{generate_text, run_agent, run_repl, AgentConfig};
use helium_core::checkpoint::{load_checkpoint, save_checkpoint};
use helium_core::gguf::{export_gguf, GgufQuant, GgufTokenizer};
use helium_core::lora::{LoraAdapter, LoraConfig};
use helium_core::safetensors::{load_hf_config, load_hf_dir, load_safetensors, save_hf_dir};
use helium_core::{ActFn, AdamW, AdamWConfig, LrSchedule, ModelConfig, RagIndex, SamplerConfig, Transformer};
use helium_kernels::{auto_select_backend, backend_name, set_backend, DeviceBackend};
use helium_serve::{serve, ServeState};
use helium_tokenizer::{BpeTokenizer, Tokenizer};
use helium_train::{
    collect_corpus_text, pack_cpt_corpus, train_cpt, BatchSource, train_dpo, train_grpo,
    train_lora_adapter, train_pretrain, train_sft, BoundaryMaskedSource, CptConfig, CptPackConfig,
    MixtureDataset, MmapTokenDataset, SftDataset, ShardedMmapDataset, TokenDataset, TrainConfig,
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
  helium tokenize  --data <path> --out <tok.hsftok> [--vocab-size 2048]
  helium prepare   --data <path> --tok <tok> --out <tokens.bin>
  helium pack-cpt  [--data <dir>] [--packs <causal.jsonl>] [--rag <idx.hsfrag>] --tok <tok> --out <cpt.bin>
  helium init      --tok <tok> --out <ckpt.hsf> [--preset nano] [--dim N --layers N --heads N ...]
  helium train     (--data <path> | --bin <tokens.bin>) --tok <tok> --out <ckpt.hsf> [options]
  helium cpt       (--ckpt <m.hsf> | --hf-dir <qwen_or_gemma_dir>) (--mix <a.bin:0.5,b.bin:0.5> | --bin <t.bin>) --out <cpt.hsf>
  helium sft       --data <sft.txt> --tok <tok> --out <ckpt.hsf> [options]
  helium lora      (--ckpt <base.hsf> | --hf-dir <dir>) --data <sft.txt> [--tok <tok>] --out <adapted.hsf> [--lora-out <adapter.hsflora>]
  helium merge-lora (--ckpt <base.hsf> | --hf-dir <dir>) --lora <adapter.hsflora> --out <merged.hsf>
  helium inspect   (--ckpt <ckpt.hsf> | --hf-dir <dir>)
  helium eval      (--ckpt <ckpt.hsf> | --hf-dir <dir>) (--data <path> | --bin <t.bin> | --suite <bench.jsonl>) [--tok <tok>] [--batches 16] [--quantize q8|q4]
  helium cuda-selftest   (GPU pods: cross-check CUDA trainer vs CPU reference before training)
  helium cuda-attn-bench [--batch-size 64] [--seq-len 512] [--heads 8] [--kv-heads 2] [--head-dim 64] [--iters 10] [--naive]
                         (GPU pods: time naive / tiled / mma attention fwd+bwd kernels)
  helium fetch-bench [--out artifacts/bench] [--tasks hellaswag,arc_easy,...] [--limit 1000]
  helium eval-base (--ckpt <ckpt.hsf> | --hf-dir <dir>) [--tok <tok>] [--tasks artifacts/bench] [--limit 500] [--bpb <text_path>]... [--json-out r.json]
  helium preflight [--preset medium] [--tok <tok>] [--bin <shards_or.bin> | --data <path>] [--sft <sft.txt>] [--steps 3000] [--sft-steps 1200] [--batch-size 16] [--seq-len 256] [--gpu-hourly 2.09] [--dry-run]
  helium grpo      (--ckpt <base.hsf> | --hf-dir <dir>) --prompts <p.txt> [--tok <tok>] --verify <cmd> --out <rl.hsf>
  helium dpo       (--ckpt <base.hsf> | --hf-dir <dir>) --data <pairs.jsonl> [--tok <tok>] --out <dpo.hsf>
  helium rag       index --data <path> --out <idx.hsfrag> | query --index <idx.hsfrag> --query <text>
  helium export-hf (--ckpt <adapted.hsf> | --hf-dir <dir>) --out <hf_dir> [--dtype bf16|fp32]
  helium export-gguf (--ckpt <model.hsf> | --hf-dir <dir>) [--tok <tok.hsftok|dir>] --out <model.gguf> [--quant q4_0|q8_0|f16|bf16|f32]
  helium serve     (--ckpt <ckpt.hsf> | --hf-dir <dir>) [--tok <tok>] [--rag <idx.hsfrag>] [--port 8080] [--quantize fp32|q8|q4]
  helium generate  (--ckpt <ckpt.hsf> | --hf-dir <dir>) [--tok <tok>] [--rag <idx.hsfrag>] [--quantize fp32|q8|q4] --prompt <text>
  helium agent     (--ckpt <ckpt.hsf> | --hf-dir <dir>) [--tok <tok>] [--rag <idx.hsfrag>] [--quantize fp32|q8|q4] --prompt <text>
  helium chat      (--ckpt <ckpt.hsf> | --hf-dir <dir>) [--tok <tok>] [--rag <idx.hsfrag>] [--workspace .] [--quantize fp32|q8|q4]
  helium bench     [--preset nano|small|qwen-0.5b|gemma-small] [--steps 5] [--backend auto|cpu|metal|cuda|tpu]
  helium moe       <fixture|convert|plan|eval|generate|chat|sft|dpo|grpo|serve> ...  (Qwen3-MoE QLoRA; `helium moe help`)

OPTIONS:
  --backend <auto|cpu|metal|cuda|tpu>     Compute backend (default: auto)
  --hf-dir <dir>                          HuggingFace model dir (Qwen2/2.5/3, Gemma/2, Llama)
  --preset <nano|small|medium|coder-1b|qwen-0.5b|gemma-small>
  --dim / --layers / --heads / --kv-heads / --hidden-dim / --max-seq-len / --rope-theta
  --act-fn <silu|gelu>  --experts <N>  --top-k <N>  --tie-embeddings  --no-qk-norm  --qkv-bias
  --mix <a.bin:0.5,b.bin:0.3,c.bin:0.2>   Weighted CPT replay mixture streams
  --schedule <wsd|cosine>                 LR schedule for CPT (default: wsd)
  --freeze-embeddings                     Freeze token embeddings during CPT
  --l2sp <alpha>                          L2-SP anchor toward pretrained base weights (e.g. 1e-4)
  --rag <idx.hsfrag>                      Hybrid BM25+dense RAG index for CPT/agent/serve/generate
  --steps <N>                             Training steps (default: 200)
  --batch-size <B>                        Micro-batch size (default: 4)
  --seq-len <S>                           Sequence length (default: 128)
  --grad-accum <G>                        Gradient accumulation steps (default: 1)
  --grad-checkpoint                       Enable activation checkpointing
  --devices <0|0,1|auto>                  CUDA device IDs for training / multi-GPU DDP (default: 0)
  --rank <R>                              LoRA rank (default: 16)
  --lr <LR>                               Peak learning rate (default: 6e-4; CPT default: 5e-5)
  --resume <ckpt.hsf>                     Resume weights/optimizer from checkpoint
  --max-tokens <N>                        Max new tokens for generation (default: 256)
  --temp <T>                              Sampling temperature (default: 0.7)
  --quantize <fp32|q8|q4>                 Inference weight precision (default: fp32; aliases: q8_0, q4_0)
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

fn parse_quantize_arg(args: &[String]) -> Result<Option<helium_core::QuantScheme>, String> {
    match get_arg(args, "--quantize").as_deref() {
        None | Some("fp32") | Some("f32") => Ok(None),
        Some("q8") | Some("q8_0") => Ok(Some(helium_core::QuantScheme::Q8_0)),
        Some("q4") | Some("q4_0") => Ok(Some(helium_core::QuantScheme::Q4_0)),
        Some(other) => Err(format!(
            "Unknown --quantize value '{other}' (expected: fp32, q8, q8_0, q4, q4_0)"
        )),
    }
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
    if let Some(hf_dir) = get_arg(args, "--hf-dir") {
        let model = load_hf_dir(&PathBuf::from(hf_dir))?;
        return Ok((model, 0));
    }
    if let (Some(st), Some(cfg_path)) = (get_arg(args, "--safetensors"), get_arg(args, "--hf-config")) {
        let cfg = load_hf_config(&PathBuf::from(cfg_path))?;
        let model = load_safetensors(&PathBuf::from(st), cfg)?;
        return Ok((model, 0));
    }
    Err("Provide --ckpt <file.hsf>, --hf-dir <model_dir>, or --safetensors <m.safetensors> --hf-config <config.json>".into())
}

fn load_tokenizer_from_args(args: &[String]) -> Result<Tokenizer, String> {
    if let Some(tok_p) = get_arg(args, "--tok") {
        return Tokenizer::load_auto(&PathBuf::from(tok_p));
    }
    if let Some(hf_dir) = get_arg(args, "--hf-dir") {
        return Tokenizer::load_auto(&PathBuf::from(hf_dir));
    }
    Err("Missing --tok <tok.hsftok|tokenizer.json> (or pass --hf-dir containing tokenizer.json)".into())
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
    if args[1] != "moe" {
        configure_backend(&args);
    }

    let cmd = args[1].as_str();
    let res: Result<(), String> = match cmd {
        "tokenize" => cmd_tokenize(&args[2..]),
        "prepare" => cmd_prepare(&args[2..]),
        "pack-cpt" => cmd_pack_cpt(&args[2..]),
        "init" => cmd_init(&args[2..]),
        "train" => cmd_train(&args[2..]),
        "cpt" => cmd_cpt(&args[2..]),
        "sft" => cmd_sft(&args[2..]),
        "lora" => cmd_lora(&args[2..]),
        "merge-lora" => cmd_merge_lora(&args[2..]),
        "grpo" => cmd_grpo(&args[2..]),
        "grpo-agent" => cmd_grpo_agent(&args[2..]),
        "dpo" => cmd_dpo(&args[2..]),
        "rag" => cmd_rag(&args[2..]),
        "export-hf" => cmd_export_hf(&args[2..]),
        "export-gguf" => cmd_export_gguf(&args[2..]),
        "serve" => cmd_serve(&args[2..]),
        "generate" => cmd_generate(&args[2..]),
        "agent" => cmd_agent(&args[2..]),
        "chat" => cmd_chat(&args[2..]),
        "inspect" => cmd_inspect(&args[2..]),
        "eval" => cmd_eval(&args[2..]),
        "eval-base" => cmd_eval_base(&args[2..]),
        "fetch-bench" => cmd_fetch_bench(&args[2..]),
        "cuda-selftest" => cmd_cuda_selftest(&args[2..]),
        "cuda-attn-bench" => cmd_cuda_attn_bench(&args[2..]),
        "preflight" => cmd_preflight(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "moe" => moe::cmd_moe(&args[2..]),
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

    let sample_mb: usize = get_arg(args, "--sample-mb")
        .unwrap_or_else(|| "32".into())
        .parse()
        .map_err(|e| format!("--sample-mb: {e}"))?;
    println!("Collecting a balanced {sample_mb} MB sample from {}...", data_path.display());
    let text = helium_train::collect_corpus_text_balanced(&data_path, sample_mb * 1024 * 1024)?;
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
    let max_mb: usize = get_arg(args, "--max-mb")
        .unwrap_or_else(|| "2048".into())
        .parse()
        .map_err(|e| format!("--max-mb: {e}"))?;
    let text = collect_corpus_text(&data_path, max_mb * 1024 * 1024)?;
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let t0 = Instant::now();
    let ids = tok.encode_parallel(&text, threads);
    println!(
        "Encoded {:.1} MB -> {} tokens ({:.2} bytes/token) in {:.1}s using {threads} threads",
        text.len() as f64 / 1e6,
        ids.len(),
        text.len() as f64 / ids.len().max(1) as f64,
        t0.elapsed().as_secs_f32()
    );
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
    if let Some(v) = get_arg(args, "--min-lr") {
        cfg.min_lr = v.parse().map_err(|e| format!("--min-lr: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--warmup") {
        cfg.warmup_steps = v.parse().map_err(|e| format!("--warmup: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--weight-decay") {
        cfg.weight_decay = v.parse().map_err(|e| format!("--weight-decay: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--grad-clip") {
        cfg.grad_clip = v.parse().map_err(|e| format!("--grad-clip: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--eval-every") {
        cfg.eval_every = v.parse().map_err(|e| format!("--eval-every: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--eval-batches") {
        cfg.eval_batches = v.parse().map_err(|e| format!("--eval-batches: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--save-every") {
        cfg.save_every = v.parse().map_err(|e| format!("--save-every: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--seed") {
        cfg.seed = v.parse().map_err(|e| format!("--seed: {e}"))?;
    }
    match get_arg(args, "--schedule").as_deref() {
        None | Some("cosine") => {}
        Some("wsd") => {
            let decay_fraction: f32 = get_arg(args, "--wsd-decay")
                .unwrap_or_else(|| "0.2".into())
                .parse()
                .map_err(|e| format!("--wsd-decay: {e}"))?;
            cfg.schedule = helium_core::LrSchedule::Wsd { decay_fraction };
        }
        Some(other) => return Err(format!("Unknown --schedule '{other}' (expected cosine|wsd)")),
    }
    cfg.grad_checkpoint = has_flag(args, "--grad-checkpoint");
    if let Some(dev_spec) = get_arg(args, "--devices") {
        let trimmed = dev_spec.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            let n = helium_kernels::cuda_device_count();
            cfg.devices = if n >= 1 { (0..n).collect() } else { vec![0] };
        } else {
            let mut parsed = Vec::new();
            for part in trimmed.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                let id: usize = part
                    .parse()
                    .map_err(|e| format!("--devices '{part}': {e}"))?;
                if parsed.contains(&id) {
                    return Err(format!("--devices contains duplicate device id {id}"));
                }
                parsed.push(id);
            }
            if parsed.is_empty() {
                return Err("--devices must specify at least one device id or 'auto'".into());
            }
            cfg.devices = parsed;
        }
    }
    cfg.checkpoint_out = PathBuf::from(
        get_arg(args, "--out").unwrap_or_else(|| default_out.to_string()),
    );
    cfg.resume_from = get_arg(args, "--resume").map(PathBuf::from);
    Ok(cfg)
}

/// Parse `--mix-weights pat=w,pat2=w2` into `(substring, multiplier)` pairs for shard sampling.
fn parse_mix_weights(spec: Option<&str>) -> Result<Vec<(String, f64)>, String> {
    let Some(spec) = spec else { return Ok(Vec::new()) };
    let mut out = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (pat, w) = part
            .split_once('=')
            .ok_or_else(|| format!("--mix-weights entry '{part}' must look like pattern=weight"))?;
        let w: f64 = w.trim().parse().map_err(|e| format!("--mix-weights '{part}': {e}"))?;
        if w < 0.0 {
            return Err(format!("--mix-weights '{part}': weight must be >= 0"));
        }
        out.push((pat.trim().to_string(), w));
    }
    Ok(out)
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let tok_path = PathBuf::from(get_arg(args, "--tok").ok_or("Missing --tok")?);
    let preset = get_arg(args, "--preset").unwrap_or_else(|| "nano".into());
    let tok = Tokenizer::load_auto(&tok_path)?;
    let mut model_cfg = ModelConfig::from_preset(&preset, tok.vocab_size())?;
    apply_arch_overrides(&mut model_cfg, args)?;
    let train_cfg = parse_train_cfg(args, "checkpoints/helium_pretrain.hsf")?;

    let model = if let Some(bin_path) = get_arg(args, "--bin") {
        let p = PathBuf::from(bin_path);
        if p.is_dir() {
            let weights = parse_mix_weights(get_arg(args, "--mix-weights").as_deref())?;
            let ds = ShardedMmapDataset::open_dir_weighted(&p, &weights)?;
            println!("Backend: {} | Sharded mmap dataset: {} shards", backend_name(), ds.shards.len());
            ds.describe(train_cfg.steps * train_cfg.batch_size * train_cfg.seq_len * train_cfg.grad_accum_steps);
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
    save_checkpoint(&train_cfg.checkpoint_out, &model, None)?;
    Ok(())
}

fn cmd_sft(args: &[String]) -> Result<(), String> {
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

fn cmd_lora(args: &[String]) -> Result<(), String> {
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

fn cmd_pack_cpt(args: &[String]) -> Result<(), String> {
    let out_path = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out <cpt.bin>")?);
    let tok = load_tokenizer_from_args(args)?;
    let cfg = CptPackConfig {
        code_dir: get_arg(args, "--data").map(PathBuf::from),
        packs_jsonl: get_arg(args, "--packs").map(PathBuf::from),
        rag_index: get_arg(args, "--rag").map(PathBuf::from),
        rag_top_k: get_arg(args, "--rag-top-k")
            .and_then(|v| v.parse().ok())
            .unwrap_or(2),
        ic_cpt_order: !has_flag(args, "--no-ic-cpt"),
        normalize_hex: !has_flag(args, "--raw-hex"),
        ..Default::default()
    };
    let t0 = Instant::now();
    let (ds, doc_count) = pack_cpt_corpus(&cfg, &tok)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    ds.save_bin(&out_path)?;
    println!(
        "[Helium Pack-CPT] packed {} causal docs -> {} tokens ({}) in {:.2}s",
        doc_count,
        ds.tokens.len(),
        out_path.display(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

fn cmd_cpt(args: &[String]) -> Result<(), String> {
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

fn cmd_rag(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(String::as_str).unwrap_or("help");
    match sub {
        "index" => {
            let data = PathBuf::from(get_arg(&args[1..], "--data").ok_or("Missing --data <path>")?);
            let out = PathBuf::from(get_arg(&args[1..], "--out").ok_or("Missing --out <index.hsfrag>")?);
            let max_chars: usize = get_arg(&args[1..], "--chunk-chars")
                .and_then(|v| v.parse().ok())
                .unwrap_or(1600);
            let t0 = Instant::now();
            let idx = RagIndex::build_from_path(&data, max_chars)?;
            idx.save(&out)?;
            println!(
                "[Helium RAG] indexed {} chunks from {} -> {} in {:.2}s",
                idx.chunks.len(),
                data.display(),
                out.display(),
                t0.elapsed().as_secs_f32()
            );
            Ok(())
        }
        "query" => {
            let idx_path = PathBuf::from(
                get_arg(&args[1..], "--index")
                    .or_else(|| get_arg(&args[1..], "--rag"))
                    .ok_or("Missing --index <index.hsfrag>")?,
            );
            let query = get_arg(&args[1..], "--query").ok_or("Missing --query <text>")?;
            let top_k: usize = get_arg(&args[1..], "--top-k")
                .and_then(|v| v.parse().ok())
                .unwrap_or(5);
            let idx = RagIndex::load(&idx_path)?;
            let hits = idx.search(&query, top_k);
            println!(
                "[Helium RAG] {} hits (out of {} indexed chunks):",
                hits.len(),
                idx.chunks.len()
            );
            for (rank, h) in hits.iter().enumerate() {
                println!(
                    "\n#{} score={:.3} (bm25={:.2}, dense={:.2}) | {}:L{}-L{} [{}]\n{}",
                    rank + 1,
                    h.score,
                    h.bm25_score,
                    h.dense_score,
                    h.chunk.source,
                    h.chunk.start_line,
                    h.chunk.end_line,
                    h.chunk.symbol,
                    h.chunk.text
                );
            }
            Ok(())
        }
        _ => Err("Usage: `helium rag index --data <path> --out <idx.hsfrag>` or `helium rag query --index <idx.hsfrag> --query <text>`".into()),
    }
}

fn apply_arch_overrides(cfg: &mut ModelConfig, args: &[String]) -> Result<(), String> {
    let mut touched_heads = false;
    if let Some(v) = get_arg(args, "--dim") {
        cfg.dim = v.parse().map_err(|e| format!("invalid --dim: {e}"))?;
        touched_heads = true;
    }
    if let Some(v) = get_arg(args, "--layers") {
        cfg.n_layers = v.parse().map_err(|e| format!("invalid --layers: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--heads") {
        cfg.n_heads = v.parse().map_err(|e| format!("invalid --heads: {e}"))?;
        touched_heads = true;
    }
    if let Some(v) = get_arg(args, "--kv-heads") {
        cfg.n_kv_heads = v.parse().map_err(|e| format!("invalid --kv-heads: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--hidden-dim") {
        cfg.hidden_dim = v.parse().map_err(|e| format!("invalid --hidden-dim: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--max-seq-len") {
        cfg.max_seq_len = v.parse().map_err(|e| format!("invalid --max-seq-len: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--rope-theta") {
        cfg.rope_theta = v.parse().map_err(|e| format!("invalid --rope-theta: {e}"))?;
    }
    if has_flag(args, "--tie-embeddings") {
        cfg.tie_word_embeddings = true;
    }
    if has_flag(args, "--no-qk-norm") {
        cfg.qk_norm = false;
    }
    if has_flag(args, "--qkv-bias") {
        cfg.qkv_bias = true;
    }
    if let Some(v) = get_arg(args, "--act-fn") {
        cfg.act_fn = ActFn::from_str_name(&v);
    }
    if let Some(v) = get_arg(args, "--experts") {
        cfg.n_experts = v.parse().map_err(|e| format!("invalid --experts: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--top-k") {
        cfg.n_experts_per_tok = v.parse().map_err(|e| format!("invalid --top-k: {e}"))?;
    }
    if cfg.n_heads == 0 || cfg.dim % cfg.n_heads != 0 {
        return Err(format!("dim ({}) must be divisible by n_heads ({})", cfg.dim, cfg.n_heads));
    }
    if touched_heads {
        cfg.head_dim = cfg.dim / cfg.n_heads;
    }
    if cfg.n_kv_heads == 0 || cfg.n_heads % cfg.n_kv_heads != 0 {
        return Err(format!("n_heads ({}) must be divisible by n_kv_heads ({})", cfg.n_heads, cfg.n_kv_heads));
    }
    if cfg.n_experts_per_tok > cfg.n_experts {
        return Err(format!("--top-k ({}) cannot exceed --experts ({})", cfg.n_experts_per_tok, cfg.n_experts));
    }
    Ok(())
}

fn cmd_init(args: &[String]) -> Result<(), String> {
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

fn cmd_merge_lora(args: &[String]) -> Result<(), String> {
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

fn cmd_export_hf(args: &[String]) -> Result<(), String> {
    let out_dir = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out <hf_dir>")?);
    let use_bf16 = get_arg(args, "--dtype").as_deref() != Some("fp32");
    let (model, step) = load_model_from_args(args)?;
    save_hf_dir(&out_dir, &model, use_bf16)?;
    println!(
        "[Helium Export-HF] exported {} params (step={}, dtype={}) -> {}",
        model.config.param_count(),
        step,
        if use_bf16 { "bf16" } else { "fp32" },
        out_dir.display()
    );
    Ok(())
}

fn gpt2_byte_to_unicode() -> [char; 256] {
    let mut bs: Vec<u8> = (b'!'..=b'~').collect();
    bs.extend(0xa1u8..=0xacu8);
    bs.extend(0xaeu8..=0xffu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        table[b as usize] = char::from_u32(c).unwrap_or(' ');
    }
    table
}

fn tokenizer_to_gguf(tok: &Tokenizer, model_vocab_size: usize) -> GgufTokenizer {
    match tok {
        Tokenizer::Helium(bpe) => {
            let b2u = gpt2_byte_to_unicode();
            let target_vocab = bpe.vocab_size().max(model_vocab_size);
            let mut tokens = Vec::with_capacity(target_vocab);
            let mut token_types = Vec::with_capacity(target_vocab);

            for &s in &helium_tokenizer::SPECIAL_TOKENS {
                tokens.push(s.to_string());
                token_types.push(3i32); // control
            }
            for b in 0u8..=255u8 {
                tokens.push(b2u[b as usize].to_string());
                token_types.push(1i32); // normal
            }

            let mut merges = Vec::with_capacity(bpe.merges.len());
            for &(l, r, new_id) in &bpe.merges {
                let li = l as usize;
                let ri = r as usize;
                let ni = new_id as usize;
                let merged = if li < tokens.len() && ri < tokens.len() {
                    let m = format!("{} {}", tokens[li], tokens[ri]);
                    merges.push(m);
                    format!("{}{}", tokens[li], tokens[ri])
                } else {
                    format!("<|tok_{ni}|>")
                };
                if ni >= tokens.len() {
                    tokens.resize(ni + 1, String::new());
                    token_types.resize(ni + 1, 1i32);
                }
                tokens[ni] = merged;
                token_types[ni] = 1i32;
            }

            while tokens.len() < target_vocab {
                let id = tokens.len();
                tokens.push(format!("<|extra_{id}|>"));
                token_types.push(3i32);
            }

            GgufTokenizer {
                model: "gpt2".into(),
                tokens,
                scores: Vec::new(),
                token_types,
                merges,
                bos_token_id: helium_tokenizer::BOS_ID as u32,
                eos_token_id: helium_tokenizer::EOS_ID as u32,
            }
        }
        Tokenizer::Hf(hf) => {
            let target_vocab = hf.vocab_size().max(model_vocab_size);
            let mut tokens = vec![String::new(); target_vocab];
            let mut token_types = vec![1i32; target_vocab];

            for (s, &id) in &hf.token_to_id {
                if id >= 0 && (id as usize) < target_vocab {
                    tokens[id as usize] = s.clone();
                }
            }
            for (s, id) in &hf.added_tokens {
                if *id >= 0 && (*id as usize) < target_vocab {
                    tokens[*id as usize] = s.clone();
                    token_types[*id as usize] = 3i32;
                }
            }
            for i in 0..target_vocab {
                if tokens[i].is_empty() {
                    if i < hf.vocab.len() && !hf.vocab[i].is_empty() {
                        tokens[i] = hf.vocab[i]
                            .iter()
                            .map(|&b| hf.byte_to_unicode[b as usize])
                            .collect();
                    } else {
                        tokens[i] = format!("<|extra_{i}|>");
                        token_types[i] = 3i32;
                    }
                }
            }

            let mut ranked: Vec<(usize, u32, u32)> = hf
                .merge_ranks
                .iter()
                .map(|(&(l, r), &(rank, _))| (rank, l, r))
                .collect();
            ranked.sort_unstable_by_key(|&(rank, _, _)| rank);
            let merges: Vec<String> = ranked
                .into_iter()
                .filter_map(|(_, l, r)| {
                    let (li, ri) = (l as usize, r as usize);
                    if li < tokens.len() && ri < tokens.len() {
                        Some(format!("{} {}", tokens[li], tokens[ri]))
                    } else {
                        None
                    }
                })
                .collect();

            GgufTokenizer {
                model: if hf.is_metaspace { "llama".into() } else { "gpt2".into() },
                tokens,
                scores: Vec::new(),
                token_types,
                merges,
                bos_token_id: hf.bos_id.max(0) as u32,
                eos_token_id: hf.eos_id.max(0) as u32,
            }
        }
    }
}

fn cmd_export_gguf(args: &[String]) -> Result<(), String> {
    let out_path = PathBuf::from(get_arg(args, "--out").ok_or("Missing --out <model.gguf>")?);
    let quant_str = get_arg(args, "--quant").unwrap_or_else(|| "q8_0".into());
    let quant = GgufQuant::from_str_name(&quant_str)?;
    let model_name = get_arg(args, "--name");

    let t0 = Instant::now();
    let (model, step) = load_model_from_args(args)?;

    let gguf_tok = if get_arg(args, "--tok").is_some() || get_arg(args, "--hf-dir").is_some() {
        let tok = load_tokenizer_from_args(args)?;
        Some(tokenizer_to_gguf(&tok, model.config.vocab_size))
    } else {
        None
    };

    let report = export_gguf(
        &out_path,
        &model,
        gguf_tok.as_ref(),
        quant,
        model_name.as_deref(),
    )?;
    println!(
        "[Helium Export-GGUF] exported {} params (step={}, quant={}, tensors={}, kv={}, tok_vocab={}) -> {} ({:.2} MB) in {:.2}s",
        model.config.param_count(),
        step,
        quant.as_str(),
        report.tensor_count,
        report.metadata_kv_count,
        gguf_tok.as_ref().map(|t| t.tokens.len()).unwrap_or(0),
        out_path.display(),
        report.total_bytes as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f32(),
    );
    Ok(())
}

fn cmd_grpo(args: &[String]) -> Result<(), String> {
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

fn cmd_grpo_agent(args: &[String]) -> Result<(), String> {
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

fn cmd_dpo(args: &[String]) -> Result<(), String> {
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

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let port: u16 = get_arg(args, "--port")
        .unwrap_or_else(|| "8080".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let model_id = get_arg(args, "--model-id").unwrap_or_else(|| "helium-superfluid".into());
    let quant_scheme = parse_quantize_arg(args)?;
    let rag = match get_arg(args, "--rag") {
        Some(p) => Some(RagIndex::load(&PathBuf::from(p))?),
        None => None,
    };
    let rag_top_k: usize = get_arg(args, "--rag-top-k")
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);

    let tok = load_tokenizer_from_args(args)?;
    let (model, _) = load_model_from_args(args)?;
    let serve_model = match quant_scheme {
        Some(helium_core::QuantScheme::Q8_0) => {
            let q = helium_core::QuantizedTransformer::from_transformer(&model);
            drop(model);
            helium_serve::ServeModel::Q8(q)
        }
        Some(helium_core::QuantScheme::Q4_0) => {
            let q = helium_core::QuantizedTransformer::from_transformer_q4(&model);
            drop(model);
            helium_serve::ServeModel::Q4(q)
        }
        None => helium_serve::ServeModel::Fp32(model),
    };
    let addr = format!("127.0.0.1:{port}");
    serve(
        &addr,
        ServeState {
            model: serve_model,
            tok,
            model_id,
            rag,
            rag_top_k,
        },
    )
}

fn cmd_generate(args: &[String]) -> Result<(), String> {
    let raw_prompt = get_arg(args, "--prompt").ok_or("Missing --prompt")?;
    let max_tokens: usize = get_arg(args, "--max-tokens")
        .unwrap_or_else(|| "256".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let temp: f32 = get_arg(args, "--temp")
        .unwrap_or_else(|| "0.7".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let quant_scheme = parse_quantize_arg(args)?;
    let rag_top_k: usize = get_arg(args, "--rag-top-k")
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let prompt = if let Some(rag_path) = get_arg(args, "--rag") {
        let idx = RagIndex::load(&PathBuf::from(rag_path))?;
        let ctx = idx.format_context(&raw_prompt, rag_top_k, 1500);
        format!("{ctx}\n{raw_prompt}")
    } else {
        raw_prompt
    };

    let tok = load_tokenizer_from_args(args)?;
    let (model, step) = load_model_from_args(args)?;
    let sampler = SamplerConfig {
        temperature: temp,
        ..Default::default()
    };
    if let Some(scheme) = quant_scheme {
        let q = helium_core::QuantizedTransformer::from_transformer_with_scheme(&model, scheme);
        let params = model.config.param_count();
        let mem_mb = q.memory_bytes() as f64 / (1024.0 * 1024.0);
        drop(model);
        println!(
            "[Helium Generate] backend={} | quant={} ({:.1} MB) | step={} | params={}",
            backend_name(),
            q.quant_label(),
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
    let prompt = get_arg(args, "--prompt").ok_or("Missing --prompt")?;
    let workspace = PathBuf::from(get_arg(args, "--workspace").unwrap_or_else(|| ".".into()));
    let temp: f32 = get_arg(args, "--temp")
        .unwrap_or_else(|| "0.3".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let quant_scheme = parse_quantize_arg(args)?;

    let tok = load_tokenizer_from_args(args)?;
    let (model, step) = load_model_from_args(args)?;
    let skills_dir = get_arg(args, "--skills-dir").map(PathBuf::from);
    let rag_index = get_arg(args, "--rag").map(PathBuf::from);
    let rag_top_k = get_arg(args, "--rag-top-k")
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let mut cfg = AgentConfig {
        workspace: workspace.clone(),
        skills_dir,
        rag_index,
        rag_top_k,
        ..Default::default()
    };
    cfg.sampler.temperature = temp;
    if let Some(scheme) = quant_scheme {
        let q = helium_core::QuantizedTransformer::from_transformer_with_scheme(&model, scheme);
        let mem_mb = q.memory_bytes() as f64 / (1024.0 * 1024.0);
        drop(model);
        println!(
            "[Helium Agent] backend={} | quant={} ({:.1} MB) | step={} | temp={} | workspace={}",
            backend_name(),
            q.quant_label(),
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
    let workspace = PathBuf::from(get_arg(args, "--workspace").unwrap_or_else(|| ".".into()));
    let temp: f32 = get_arg(args, "--temp")
        .unwrap_or_else(|| "0.3".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let quant_scheme = parse_quantize_arg(args)?;

    let tok = load_tokenizer_from_args(args)?;
    let (model, step) = load_model_from_args(args)?;
    let skills_dir = get_arg(args, "--skills-dir").map(PathBuf::from);
    let rag_index = get_arg(args, "--rag").map(PathBuf::from);
    let rag_top_k = get_arg(args, "--rag-top-k")
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let mut cfg = AgentConfig {
        workspace: workspace.clone(),
        skills_dir,
        rag_index,
        rag_top_k,
        ..Default::default()
    };
    cfg.sampler.temperature = temp;
    if let Some(scheme) = quant_scheme {
        let q = helium_core::QuantizedTransformer::from_transformer_with_scheme(&model, scheme);
        let params = model.config.param_count();
        let mem_mb = q.memory_bytes() as f64 / (1024.0 * 1024.0);
        drop(model);
        println!(
            "[Helium Chat REPL] backend={} | quant={} ({:.1} MB) | step={} | params={} | workspace={}",
            backend_name(),
            q.quant_label(),
            mem_mb,
            step,
            params,
            workspace.display()
        );
        run_repl(&q, &tok, &cfg)?;
    } else {
        println!(
            "[Helium Chat REPL] backend={} | quant=fp32 | step={} | params={} | workspace={}",
            backend_name(),
            step,
            model.config.param_count(),
            workspace.display()
        );
        run_repl(&model, &tok, &cfg)?;
    }
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let (model, step) = load_model_from_args(args)?;
    let cfg = &model.config;
    let total = cfg.param_count();
    let embed = cfg.vocab_size * cfg.dim;
    let lm_head = if cfg.tie_word_embeddings { 0 } else { embed };
    let q_dim = cfg.n_heads * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let per_layer_attn = cfg.dim * q_dim + 2 * cfg.dim * kv_dim + q_dim * cfg.dim;
    let per_layer_mlp = 3 * cfg.dim * cfg.hidden_dim * cfg.n_experts.max(1);
    let per_layer_norm = 2 * cfg.dim;
    let fp32_mb = (total * 4) as f64 / (1024.0 * 1024.0);
    let bf16_mb = (total * 2) as f64 / (1024.0 * 1024.0);
    let q8_mb = helium_core::QuantizedTransformer::from_transformer(&model).memory_bytes() as f64
        / (1024.0 * 1024.0);
    let q4_mb = helium_core::QuantizedTransformer::from_transformer_q4(&model).memory_bytes() as f64
        / (1024.0 * 1024.0);

    println!("=== Helium Superfluid Model Inspection ===");
    println!("  step                : {step}");
    println!("  total_params        : {total} ({:.2}M)", total as f64 / 1e6);
    println!(
        "  architecture        : dim={}, hidden_dim={}, layers={}, heads={}/{} (GQA {}x), head_dim={}",
        cfg.dim,
        cfg.hidden_dim,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.n_heads / cfg.n_kv_heads.max(1),
        cfg.head_dim
    );
    println!(
        "  vocab / seq_len     : vocab={}, max_seq_len={}, rope_theta={:.1} (2x={:.1}, 4x={:.1})",
        cfg.vocab_size,
        cfg.max_seq_len,
        cfg.rope_theta,
        cfg.effective_rope_theta(2.0),
        cfg.effective_rope_theta(4.0)
    );
    println!(
        "  features            : act={}, qk_norm={}, qkv_bias={}, tie_emb={}, experts={}/{} top-k",
        cfg.act_fn.as_str(),
        cfg.qk_norm,
        cfg.qkv_bias,
        cfg.tie_word_embeddings,
        cfg.n_experts,
        cfg.n_experts_per_tok
    );
    println!(
        "  param_breakdown     : embed={:.2}M, attn={:.2}M, mlp/moe={:.2}M, norms={:.3}M, lm_head={:.2}M",
        embed as f64 / 1e6,
        (per_layer_attn * cfg.n_layers) as f64 / 1e6,
        (per_layer_mlp * cfg.n_layers) as f64 / 1e6,
        ((per_layer_norm * cfg.n_layers + cfg.dim) as f64) / 1e6,
        lm_head as f64 / 1e6
    );
    println!(
        "  memory_footprint    : fp32={fp32_mb:.1} MB | bf16={bf16_mb:.1} MB | q8_0={q8_mb:.1} MB | q4_0={q4_mb:.1} MB"
    );
    Ok(())
}

fn eval_suite_line<M: helium_core::InferModel>(
    model: &M,
    tok: &Tokenizer,
    line: &str,
    max_tokens: usize,
    sampler: &SamplerConfig,
    idx: usize,
) -> Result<(bool, bool, bool, usize), String> {
    let v = helium_core::json::parse_json(line)?;
    let prompt = v
        .get("prompt")
        .and_then(|x| x.as_str())
        .ok_or_else(|| format!("Suite line {}: missing \"prompt\"", idx + 1))?;
    let expected_tool = v.get("expected_tool").and_then(|x| x.as_str());
    let expected_contains = v.get("expected_contains").and_then(|x| x.as_str());

    let sys = if expected_tool.is_some() {
        "<|im_start|>system\nYou are Helium Superfluid, an autonomous coding AI.\nTools: read_file, write_file, edit_file, list_dir, grep_search, find_files, run_command.\nTo call a tool, output ONLY:\n<|tool_call|>{\"name\":\"list_dir\",\"path\":\".\"}<|/tool_call|>\nWait for <|tool_result|> before answering.<|im_end|>\n"
    } else {
        ""
    };
    let chat_prompt = format!("{sys}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    let out = generate_text(model, tok, &chat_prompt, max_tokens, sampler, 42 + idx as u64, false)?;
    let gen_toks = tok.encode(&out).len().max(1);

    let mut tool_json_ok = false;
    let mut tool_name_ok = expected_tool.is_none();
    if let (Some(s), Some(e)) = (out.find("<|tool_call|>"), out.find("<|/tool_call|>")) {
        if e > s + 13 {
            let body = out[s + 13..e].trim();
            if let Ok(tc) = helium_core::json::parse_json(body) {
                tool_json_ok = true;
                if let Some(exp) = expected_tool {
                    tool_name_ok = tc.get("name").and_then(|x| x.as_str()) == Some(exp);
                }
            }
        }
    }
    let contains_ok = expected_contains.is_none_or(|sub| out.contains(sub));
    Ok((tool_json_ok, tool_name_ok, contains_ok, gen_toks))
}

fn cmd_eval(args: &[String]) -> Result<(), String> {
    let tok = load_tokenizer_from_args(args)?;
    let (model, step) = load_model_from_args(args)?;
    let quant_scheme = parse_quantize_arg(args)?;

    if let Some(suite_path) = get_arg(args, "--suite") {
        let raw = fs::read_to_string(&suite_path).map_err(|e| e.to_string())?;
        let lines: Vec<&str> = raw.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        if lines.is_empty() {
            return Err("Eval suite JSONL is empty".into());
        }
        let max_tokens: usize = get_arg(args, "--max-tokens")
            .unwrap_or_else(|| "160".into())
            .parse()
            .map_err(|e| format!("{e}"))?;
        let temp: f32 = get_arg(args, "--temp")
            .unwrap_or_else(|| "0.2".into())
            .parse()
            .map_err(|e| format!("{e}"))?;
        let sampler = SamplerConfig {
            temperature: temp,
            ..Default::default()
        };
        let t0 = Instant::now();
        let (mut json_ok, mut tool_ok, mut cont_ok, mut total_toks) = (0usize, 0usize, 0usize, 0usize);
        let quant_label = if let Some(scheme) = quant_scheme {
            let q = helium_core::QuantizedTransformer::from_transformer_with_scheme(&model, scheme);
            let label = q.quant_label();
            drop(model);
            for (i, line) in lines.iter().enumerate() {
                let (j, t, c, nt) = eval_suite_line(&q, &tok, line, max_tokens, &sampler, i)?;
                json_ok += usize::from(j);
                tool_ok += usize::from(t);
                cont_ok += usize::from(c);
                total_toks += nt;
            }
            label
        } else {
            for (i, line) in lines.iter().enumerate() {
                let (j, t, c, nt) = eval_suite_line(&model, &tok, line, max_tokens, &sampler, i)?;
                json_ok += usize::from(j);
                tool_ok += usize::from(t);
                cont_ok += usize::from(c);
                total_toks += nt;
            }
            "fp32"
        };
        let dt = t0.elapsed().as_secs_f32().max(1e-4);
        let n = lines.len() as f32;
        println!(
            "[Helium Eval Suite] step={} | quant={} | cases={} | tool_json={:.1}% | tool_name={:.1}% | match={:.1}% | {:.1} tok/s",
            step,
            quant_label,
            lines.len(),
            100.0 * json_ok as f32 / n,
            100.0 * tool_ok as f32 / n,
            100.0 * cont_ok as f32 / n,
            total_toks as f32 / dt
        );
        return Ok(());
    }

    let seq_len: usize = get_arg(args, "--seq-len")
        .unwrap_or_else(|| "256".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let batch: usize = get_arg(args, "--batch-size")
        .unwrap_or_else(|| "4".into())
        .parse()
        .map_err(|e| format!("{e}"))?;
    let batches: usize = get_arg(args, "--batches")
        .unwrap_or_else(|| "16".into())
        .parse()
        .map_err(|e| format!("{e}"))?;

    let mut rng = helium_core::Rng::new(42);
    let mut loss_sum = 0.0f64;
    let mut total_valid = 0usize;
    let t0 = Instant::now();
    if let Some(bin_path) = get_arg(args, "--bin") {
        let ds = MmapTokenDataset::open(&PathBuf::from(bin_path))?;
        for _ in 0..batches {
            let (inputs, targets) = ds.sample_batch(batch, seq_len, &mut rng);
            let (l, v) = model.forward_loss(&inputs, &targets, batch, seq_len, -100);
            loss_sum += l as f64 * v as f64;
            total_valid += v;
        }
    } else {
        let data_path = PathBuf::from(get_arg(args, "--data").ok_or("Missing --data, --bin, or --suite")?);
        let text = collect_corpus_text(&data_path, 8 * 1024 * 1024)?;
        let ds = TokenDataset { tokens: tok.encode_parallel(&text, std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)) };
        for _ in 0..batches {
            let (inputs, targets) = ds.sample_batch(batch, seq_len, &mut rng);
            let (l, v) = model.forward_loss(&inputs, &targets, batch, seq_len, -100);
            loss_sum += l as f64 * v as f64;
            total_valid += v;
        }
    }
    let dt = t0.elapsed().as_secs_f32().max(1e-4);
    let avg_loss = (loss_sum / total_valid.max(1) as f64) as f32;
    println!(
        "[Helium Eval] step={} | params={} | batches={} | tokens={} | loss={:.4} | ppl={:.2} | {:.0} tok/s",
        step,
        model.config.param_count(),
        batches,
        total_valid,
        avg_loss,
        avg_loss.exp().min(99999.9),
        total_valid as f32 / dt
    );
    Ok(())
}

fn cmd_cuda_selftest(_args: &[String]) -> Result<(), String> {
    // Attention kernels first: tensor-core (mma) vs FP32 tiled on random inputs.
    println!("=== CUDA attention kernel selftest (mma vs tiled) ===");
    print!("{}", helium_train::cuda_attn_selftest()?);
    // Cover every CUDA-trainer layout variant: QK-norm on/off, QKV bias on/off, tied/untied head.
    let variants = [(true, false, false, 64), (false, true, true, 32), (true, true, false, 128)];
    for (qk, bias, tie, hd) in variants {
        println!("=== CUDA trainer selftest: qk_norm={qk} qkv_bias={bias} tie_embeddings={tie} head_dim={hd} ===");
        let report = helium_train::cuda_selftest(qk, bias, tie, hd)?;
        print!("{report}");
    }
    println!("[cuda-selftest] all variants PASS");
    Ok(())
}

fn cmd_cuda_attn_bench(args: &[String]) -> Result<(), String> {
    let num = |flag: &str, default: usize| -> Result<usize, String> {
        match get_arg(args, flag) {
            Some(v) => v.parse::<usize>().map_err(|_| format!("invalid {flag}: {v}")),
            None => Ok(default),
        }
    };
    let batch = num("--batch-size", 64)?;
    let seq = num("--seq-len", 512)?;
    let heads = num("--heads", 8)?;
    let kv_heads = num("--kv-heads", 2)?;
    let head_dim = num("--head-dim", 64)?;
    let iters = num("--iters", 10)?;
    let naive = args.iter().any(|a| a == "--naive");
    print!("{}", helium_train::cuda_attn_bench(batch, seq, heads, kv_heads, head_dim, iters, naive)?);
    Ok(())
}

fn cmd_fetch_bench(args: &[String]) -> Result<(), String> {
    let out = PathBuf::from(get_arg(args, "--out").unwrap_or_else(|| "artifacts/bench".into()));
    let limit: usize = get_arg(args, "--limit")
        .unwrap_or_else(|| "1000".into())
        .parse()
        .map_err(|e| format!("--limit: {e}"))?;
    bench::cmd_fetch_bench(&out, get_arg(args, "--tasks").as_deref(), limit)
}

fn cmd_eval_base(args: &[String]) -> Result<(), String> {
    let tok = load_tokenizer_from_args(args)?;
    let (model, step) = load_model_from_args(args)?;
    let limit: usize = get_arg(args, "--limit")
        .unwrap_or_else(|| "500".into())
        .parse()
        .map_err(|e| format!("--limit: {e}"))?;
    let seq_len: usize = get_arg(args, "--seq-len")
        .unwrap_or_else(|| "512".into())
        .parse()
        .map_err(|e| format!("--seq-len: {e}"))?;
    // --bpb may be repeated.
    let bpb_paths: Vec<PathBuf> = args
        .windows(2)
        .filter(|w| w[0] == "--bpb")
        .map(|w| PathBuf::from(&w[1]))
        .collect();
    let tasks = get_arg(args, "--tasks").map(PathBuf::from).or_else(|| {
        let d = PathBuf::from("artifacts/bench");
        d.is_dir().then_some(d)
    });
    if tasks.is_none() && bpb_paths.is_empty() {
        return Err("Nothing to evaluate: pass --tasks <dir|file.jsonl> (see `helium fetch-bench`) and/or --bpb <text>".into());
    }
    let json_out = get_arg(args, "--json-out").map(PathBuf::from);
    bench::cmd_eval_base(&model, &tok, step, tasks.as_deref(), limit, &bpb_paths, seq_len, json_out.as_deref())
}

fn cmd_preflight(args: &[String]) -> Result<(), String> {
    use std::collections::HashSet;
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
        let rows = (batch_size * seq_len) as f64;
        let (d, h, v) = (cfg.dim as f64, cfg.hidden_dim as f64, cfg.vocab_size as f64);
        let q = (cfg.n_heads * cfg.head_dim) as f64;
        let kv = (cfg.n_kv_heads * cfg.head_dim) as f64;
        let per_layer = 4.0 * d + 3.0 * q + 3.0 * kv + 3.0 * h + 2.0 * cfg.n_heads as f64 + 4.0;
        let global = 2.0 * v + 6.0 * d + 3.0 * h + 3.0 * q + 3.0 * kv;
        let act_bytes = rows * 4.0 * (cfg.n_layers as f64 * per_layer + global);
        let param_bytes = params as f64 * 16.0;
        let total_gb = (act_bytes + param_bytes) / 1e9;
        let gpu_gb: f64 = get_arg(args, "--gpu-mem-gb").and_then(|v| v.parse().ok()).unwrap_or(80.0);
        println!(
            "  gpu memory estimate : {:.1} GB (activations {:.1} GB @ {} rows/micro-batch + weights/grads/Adam {:.2} GB) of {:.0} GB",
            total_gb,
            act_bytes / 1e9,
            batch_size * seq_len,
            param_bytes / 1e9,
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
