//! CLI usage text, flag parsing, backend selection, and shared model/tokenizer loaders.

use helium_core::checkpoint::load_checkpoint;
use helium_core::gguf::{load_gguf, load_gguf_tokenizer, GgufTokenizer};
use helium_core::safetensors::{load_hf_config, load_hf_dir, load_safetensors};
use helium_core::{ActFn, ModelConfig, Transformer};
use helium_kernels::{auto_select_backend, set_backend, DeviceBackend};
use helium_tokenizer::Tokenizer;
use helium_train::TrainConfig;
use std::path::PathBuf;

pub const USAGE: &str = r#"Helium Superfluid (HSF) - Full-Stack Rust + C++20 LLM & Agentic AI Framework

USAGE:
  helium tokenize  --data <path> --out <tok.hsftok> [--vocab-size 2048]
  helium prepare   --data <path> --tok <tok> --out <tokens.bin>
  helium pack-cpt  [--data <dir>] [--packs <causal.jsonl>] [--rag <idx.hsfrag>] --tok <tok> --out <cpt.bin>
  helium init      --tok <tok> --out <ckpt.hsf> [--preset nano] [--dim N --layers N --heads N ...]
  helium train     (--data <path> | --bin <tokens.bin>) --tok <tok> --out <ckpt.hsf> [options]
  helium cook      --size <tiny|50m|150m|350m|750m|1b> (--corpus <path> | --bin <t.bin> | --dataset <preset|org/repo>) --out <dir> [--sft <j>] [--dpo <j>] [--export-gguf]
  helium cpt       (--ckpt <m.hsf> | --hf-dir <qwen_or_gemma_dir>) (--mix <a.bin:0.5,b.bin:0.5> | --bin <t.bin>) --out <cpt.hsf>
  helium sft       --data <sft.txt> --tok <tok> --out <ckpt.hsf> [options]
  helium lora      (--ckpt <base.hsf> | --hf-dir <dir>) --data <sft.txt> [--tok <tok>] --out <adapted.hsf> [--lora-out <adapter.hsflora>]
  helium merge-lora (--ckpt <base.hsf> | --hf-dir <dir>) --lora <adapter.hsflora> --out <merged.hsf>
  helium inspect   (--ckpt <ckpt.hsf> | --hf-dir <dir> | --gguf <model.gguf>)
  helium eval      (--ckpt <ckpt.hsf> | --hf-dir <dir> | --gguf <model.gguf>) (--data <path> | --bin <t.bin> | --suite <bench.jsonl>) [--tok <tok>] [--batches 16] [--quantize q8|q4]
  helium cuda-selftest   (GPU pods: cross-check CUDA trainer vs CPU reference before training)
  helium cuda-attn-bench [--batch-size 64] [--seq-len 512] [--heads 8] [--kv-heads 2] [--head-dim 64] [--iters 10] [--naive]
                         (GPU pods: time naive / tiled / mma attention fwd+bwd kernels)
  helium fetch-bench [--out artifacts/bench] [--tasks hellaswag,arc_easy,...] [--limit 1000]
  helium fetch-data --dataset <tinystories|fineweb-edu|cosmopedia|smoltalk|org/repo> --out <corpus.txt> [--max-mb 20] [--max-rows 5000] [--tok <tok>]
  helium eval-base (--ckpt <ckpt.hsf> | --hf-dir <dir> | --gguf <model.gguf>) [--tok <tok>] [--tasks artifacts/bench] [--limit 500] [--bpb <text_path>]... [--json-out r.json]
  helium preflight [--preset medium] [--tok <tok>] [--bin <shards_or.bin> | --data <path>] [--sft <sft.txt>] [--steps 3000] [--sft-steps 1200] [--batch-size 16] [--seq-len 256] [--gpu-hourly 2.09] [--dry-run]
  helium grpo      (--ckpt <base.hsf> | --hf-dir <dir>) --prompts <p.txt> [--tok <tok>] --verify <cmd> --out <rl.hsf>
  helium dpo       (--ckpt <base.hsf> | --hf-dir <dir>) --data <pairs.jsonl> [--tok <tok>] --out <dpo.hsf>
  helium rag       index --data <path> --out <idx.hsfrag> | query --index <idx.hsfrag> --query <text>
  helium export-hf (--ckpt <adapted.hsf> | --hf-dir <dir> | --gguf <model.gguf>) --out <hf_dir> [--dtype bf16|fp32]
  helium export-gguf (--ckpt <model.hsf> | --hf-dir <dir> | --gguf <model.gguf>) [--tok <tok.hsftok|dir>] [--peft-adapter <adapter.safetensors> [--nf4-base]] --out <model.gguf> [--quant q4_k|q4_0|q8_0|f16|bf16|f32]
  helium serve     (--ckpt <ckpt.hsf> | --hf-dir <dir> | --gguf <model.gguf>) [--tok <tok>] [--rag <idx.hsfrag> [--rag-min-score F]] [--repetition-penalty P] [--port 8080] [--quantize fp32|q8|q4]
  helium generate  (--ckpt <ckpt.hsf> | --hf-dir <dir> | --gguf <model.gguf>) [--tok <tok>] [--rag <idx.hsfrag>] [--quantize fp32|q8|q4] --prompt <text>
  helium agent     (--ckpt <ckpt.hsf> | --hf-dir <dir> | --gguf <model.gguf>) [--tok <tok>] [--rag <idx.hsfrag>] [--quantize fp32|q8|q4] --prompt <text>
  helium chat      (--ckpt <ckpt.hsf> | --hf-dir <dir> | --gguf <model.gguf>) [--tok <tok>] [--rag <idx.hsfrag>] [--workspace .] [--quantize fp32|q8|q4]
  helium bench     [--preset nano|small|qwen-0.5b|gemma-small] [--steps 5] [--backend auto|cpu|metal|cuda|tpu]
  helium moe       <fixture|convert|plan|eval|generate|chat|sft|dpo|grpo|serve> ...  (Qwen3-MoE QLoRA; `helium moe help`)

OPTIONS:
  --backend <auto|cpu|metal|cuda|tpu>     Compute backend (default: auto)
  --hf-dir <dir>                          HuggingFace model dir (Qwen2/2.5/3, Gemma/2, Llama)
  --gguf <model.gguf>                     GGUF v2/v3 model file (F32/F16/BF16/Q8_0/Q4_0/Q4_K; auto-loads embedded tokenizer)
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
  --optimizer <adamw|muon>                Optimizer: AdamW or hybrid Muon+AdamW (default: adamw)
  --muon-lr <LR>                          Muon learning rate for 2D projections (default: 0.02 or lr*20)
  --muon-momentum <M>                     Muon Nesterov momentum (default: 0.95)
  --doc-mask                              Block cross-document attention across EOS boundaries
  --z-loss <F>                            Router/softmax z-loss stabilization coefficient (e.g. 1e-4; default: 0)
  --spike-mult <F>                        Skip/flag gradient spikes > F * EMA(gnorm) after warmup (e.g. 10.0; default: 0)
  --ema-decay <F>                         EMA weight averaging decay during final 30% of training (e.g. 0.99; default: 0)
  --fp8                                   Enable FP8 (E4M3) mixed-precision GEMMs on Ada/Hopper/Blackwell (sm_89+)
  --devices <0|0,1|auto>                  CUDA device IDs for training / multi-GPU DDP (default: 0)
  --zero-stage <0|1>                      ZeRO optimizer sharding stage (0=DDP, 1=sharded optimizer; default: 0)
  --rank <R>                              LoRA rank (default: 16)
  --lr <LR>                               Peak learning rate (default: 6e-4; CPT default: 5e-5)
  --resume <ckpt.hsf>                     Resume weights/optimizer from checkpoint
  --max-tokens <N>                        Max new tokens for generation (default: 256)
  --temp <T>                              Sampling temperature (default: 0.7)
  --quantize <fp32|q8|q4>                 Inference weight precision (default: fp32; aliases: q8_0, q4_0)
  --threads <N>                           Override C++ kernel thread pool size
"#;

pub fn print_usage() {
    println!("{USAGE}");
}

pub fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

pub fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

pub fn parse_quantize_arg(args: &[String]) -> Result<Option<helium_core::QuantScheme>, String> {
    match get_arg(args, "--quantize").as_deref() {
        None | Some("fp32") | Some("f32") => Ok(None),
        Some("q8") | Some("q8_0") => Ok(Some(helium_core::QuantScheme::Q8_0)),
        Some("q4") | Some("q4_0") => Ok(Some(helium_core::QuantScheme::Q4_0)),
        Some(other) => Err(format!(
            "Unknown --quantize value '{other}' (expected: fp32, q8, q8_0, q4, q4_0)"
        )),
    }
}

pub fn configure_backend(args: &[String]) {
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

pub fn gguf_tokenizer_to_tokenizer(gt: &GgufTokenizer) -> Result<Tokenizer, String> {
    Tokenizer::from_gguf_parts(
        &gt.model,
        &gt.tokens,
        &gt.token_types,
        &gt.merges,
        gt.bos_token_id,
        gt.eos_token_id,
    )
}

pub fn load_model_from_args(args: &[String]) -> Result<(Transformer, usize), String> {
    if let Some(ckpt) = get_arg(args, "--ckpt") {
        return load_checkpoint(&PathBuf::from(ckpt), None);
    }
    if let Some(hf_dir) = get_arg(args, "--hf-dir") {
        let model = load_hf_dir(&PathBuf::from(hf_dir))?;
        return Ok((model, 0));
    }
    if let Some(gguf_path) = get_arg(args, "--gguf") {
        let (model, _tok) = load_gguf(&PathBuf::from(gguf_path))?;
        return Ok((model, 0));
    }
    if let (Some(st), Some(cfg_path)) = (get_arg(args, "--safetensors"), get_arg(args, "--hf-config")) {
        let cfg = load_hf_config(&PathBuf::from(cfg_path))?;
        let model = load_safetensors(&PathBuf::from(st), cfg)?;
        return Ok((model, 0));
    }
    Err("Provide --ckpt <file.hsf>, --hf-dir <model_dir>, --gguf <model.gguf>, or --safetensors <m.safetensors> --hf-config <config.json>".into())
}

pub fn load_tokenizer_from_args(args: &[String]) -> Result<Tokenizer, String> {
    if let Some(tok_p) = get_arg(args, "--tok") {
        return Tokenizer::load_auto(&PathBuf::from(tok_p));
    }
    if let Some(hf_dir) = get_arg(args, "--hf-dir") {
        return Tokenizer::load_auto(&PathBuf::from(hf_dir));
    }
    if let Some(gguf_path) = get_arg(args, "--gguf") {
        let gt = load_gguf_tokenizer(&PathBuf::from(&gguf_path))?.ok_or_else(|| {
            format!(
                "GGUF file '{gguf_path}' does not contain embedded tokenizer.ggml.tokens metadata; pass --tok <path>"
            )
        })?;
        return gguf_tokenizer_to_tokenizer(&gt);
    }
    Err("Missing --tok <tok.hsftok|tokenizer.json> (or pass --hf-dir / --gguf with embedded tokenizer)".into())
}

pub fn parse_train_cfg(args: &[String], default_out: &str) -> Result<TrainConfig, String> {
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
        cfg.muon_lr = cfg.lr * 20.0;
    }
    if let Some(v) = get_arg(args, "--min-lr") {
        cfg.min_lr = v.parse().map_err(|e| format!("--min-lr: {e}"))?;
    }
    match get_arg(args, "--optimizer").as_deref() {
        None | Some("adamw") => cfg.optimizer = helium_core::OptimizerKind::AdamW,
        Some("muon") => cfg.optimizer = helium_core::OptimizerKind::Muon,
        Some(other) => {
            return Err(format!(
                "Unknown --optimizer '{other}' (expected adamw|muon)"
            ))
        }
    }
    if let Some(v) = get_arg(args, "--muon-lr") {
        cfg.muon_lr = v.parse().map_err(|e| format!("--muon-lr: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--muon-momentum") {
        cfg.muon_momentum = v.parse().map_err(|e| format!("--muon-momentum: {e}"))?;
    }
    cfg.doc_mask = has_flag(args, "--doc-mask");
    if let Some(v) = get_arg(args, "--warmup") {
        cfg.warmup_steps = v.parse().map_err(|e| format!("--warmup: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--weight-decay") {
        cfg.weight_decay = v.parse().map_err(|e| format!("--weight-decay: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--grad-clip") {
        cfg.grad_clip = v.parse().map_err(|e| format!("--grad-clip: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--z-loss") {
        cfg.z_loss = v.parse().map_err(|e| format!("--z-loss: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--spike-mult") {
        cfg.spike_mult = v.parse().map_err(|e| format!("--spike-mult: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--ema-decay") {
        cfg.ema_decay = v.parse().map_err(|e| format!("--ema-decay: {e}"))?;
    }
    cfg.fp8 = has_flag(args, "--fp8");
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
    if let Some(v) = get_arg(args, "--zero-stage") {
        let stage: u8 = v
            .parse()
            .map_err(|e| format!("--zero-stage '{v}': {e} (expected 0 or 1)"))?;
        if stage > 1 {
            return Err(format!("Unsupported --zero-stage {stage} (expected 0 or 1)"));
        }
        cfg.zero_stage = stage;
    }
    cfg.checkpoint_out = PathBuf::from(
        get_arg(args, "--out").unwrap_or_else(|| default_out.to_string()),
    );
    cfg.resume_from = get_arg(args, "--resume").map(PathBuf::from);
    Ok(cfg)
}

/// Parse `--mix-weights pat=w,pat2=w2` into `(substring, multiplier)` pairs for shard sampling.
pub fn parse_mix_weights(spec: Option<&str>) -> Result<Vec<(String, f64)>, String> {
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

pub fn apply_arch_overrides(cfg: &mut ModelConfig, args: &[String]) -> Result<(), String> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use helium_core::{LrSchedule, QuantScheme};

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn test_parse_train_cfg_flags_and_errors() {
        // Defaults
        let def = parse_train_cfg(&args(&[]), "out/default.hsf").unwrap();
        assert_eq!(def.steps, 200);
        assert_eq!(def.batch_size, 4);
        assert_eq!(def.seq_len, 128);
        assert_eq!(def.grad_accum_steps, 1);
        assert_eq!(def.schedule, LrSchedule::Cosine);
        assert!(!def.grad_checkpoint);
        assert_eq!(def.devices, vec![0]);
        assert_eq!(def.zero_stage, 0);
        assert_eq!(def.checkpoint_out, PathBuf::from("out/default.hsf"));
        assert!(def.resume_from.is_none());

        // Full flag override with WSD schedule, grad checkpointing, and multi-device spec
        let custom = parse_train_cfg(
            &args(&[
                "--steps", "50",
                "--batch-size", "8",
                "--seq-len", "256",
                "--grad-accum", "4",
                "--lr", "1e-3",
                "--min-lr", "2e-4",
                "--warmup", "15",
                "--weight-decay", "0.05",
                "--grad-clip", "0.5",
                "--schedule", "wsd",
                "--wsd-decay", "0.15",
                "--grad-checkpoint",
                "--devices", "0,1",
                "--out", "custom/run.hsf",
                "--resume", "prev/ckpt.hsf",
                "--seed", "99",
            ]),
            "out/default.hsf",
        )
        .unwrap();
        assert_eq!(custom.steps, 50);
        assert_eq!(custom.batch_size, 8);
        assert_eq!(custom.seq_len, 256);
        assert_eq!(custom.grad_accum_steps, 4);
        assert!((custom.lr - 1e-3).abs() < 1e-7);
        assert!((custom.min_lr - 2e-4).abs() < 1e-7);
        assert_eq!(custom.warmup_steps, 15);
        assert!((custom.weight_decay - 0.05).abs() < 1e-7);
        assert!((custom.grad_clip - 0.5).abs() < 1e-7);
        assert_eq!(custom.schedule, LrSchedule::Wsd { decay_fraction: 0.15 });
        assert!(custom.grad_checkpoint);
        assert_eq!(custom.devices, vec![0, 1]);
        assert_eq!(custom.checkpoint_out, PathBuf::from("custom/run.hsf"));
        assert_eq!(custom.resume_from, Some(PathBuf::from("prev/ckpt.hsf")));
        assert_eq!(custom.seed, 99);

        // --lr without --min-lr sets min_lr = lr * 0.1 and muon_lr = lr * 20
        let lr_only = parse_train_cfg(&args(&["--lr", "2e-3"]), "x.hsf").unwrap();
        assert!((lr_only.min_lr - 2e-4).abs() < 1e-7);
        assert!((lr_only.muon_lr - 4e-2).abs() < 1e-7);

        // Muon + doc-mask flags
        let muon_cfg = parse_train_cfg(
            &args(&[
                "--optimizer", "muon",
                "--muon-lr", "0.03",
                "--muon-momentum", "0.92",
                "--doc-mask",
            ]),
            "x.hsf",
        )
        .unwrap();
        assert_eq!(muon_cfg.optimizer, helium_core::OptimizerKind::Muon);
        assert!((muon_cfg.muon_lr - 0.03).abs() < 1e-7);
        assert!((muon_cfg.muon_momentum - 0.92).abs() < 1e-7);
        assert!(muon_cfg.doc_mask);

        // ZeRO stage parsing
        let z0 = parse_train_cfg(&args(&["--zero-stage", "0"]), "x.hsf").unwrap();
        assert_eq!(z0.zero_stage, 0);
        let z1 = parse_train_cfg(&args(&["--zero-stage", "1", "--devices", "0,1"]), "x.hsf").unwrap();
        assert_eq!(z1.zero_stage, 1);
        assert_eq!(z1.devices, vec![0, 1]);

        // Error cases
        assert!(parse_train_cfg(&args(&["--zero-stage", "9"]), "x.hsf").is_err());
        assert!(parse_train_cfg(&args(&["--zero-stage", "two"]), "x.hsf").is_err());
        assert!(parse_train_cfg(&args(&["--optimizer", "sgd"]), "x.hsf").is_err());
        assert!(parse_train_cfg(&args(&["--schedule", "linear"]), "x.hsf").is_err());
        assert!(parse_train_cfg(&args(&["--devices", "0,0"]), "x.hsf").is_err());
        assert!(parse_train_cfg(&args(&["--devices", " , "]), "x.hsf").is_err());
        assert!(parse_train_cfg(&args(&["--devices", "0,gpu1"]), "x.hsf").is_err());
        assert!(parse_train_cfg(&args(&["--steps", "abc"]), "x.hsf").is_err());
        assert!(parse_train_cfg(&args(&["--lr", "nan_nope"]), "x.hsf").is_err());
        assert!(parse_train_cfg(&args(&["--schedule", "wsd", "--wsd-decay", "bad"]), "x.hsf").is_err());
    }

    #[test]
    fn test_parse_quantize_arg() {
        assert_eq!(parse_quantize_arg(&args(&[])).unwrap(), None);
        assert_eq!(parse_quantize_arg(&args(&["--quantize", "fp32"])).unwrap(), None);
        assert_eq!(parse_quantize_arg(&args(&["--quantize", "f32"])).unwrap(), None);
        assert_eq!(
            parse_quantize_arg(&args(&["--quantize", "q8"])).unwrap(),
            Some(QuantScheme::Q8_0)
        );
        assert_eq!(
            parse_quantize_arg(&args(&["--quantize", "q8_0"])).unwrap(),
            Some(QuantScheme::Q8_0)
        );
        assert_eq!(
            parse_quantize_arg(&args(&["--quantize", "q4"])).unwrap(),
            Some(QuantScheme::Q4_0)
        );
        assert_eq!(
            parse_quantize_arg(&args(&["--quantize", "q4_0"])).unwrap(),
            Some(QuantScheme::Q4_0)
        );
        assert!(parse_quantize_arg(&args(&["--quantize", "int2"])).is_err());
    }

    #[test]
    fn test_parse_mix_weights() {
        assert!(parse_mix_weights(None).unwrap().is_empty());
        let parsed = parse_mix_weights(Some("code=2.5, docs=0.5, wiki=0")).unwrap();
        assert_eq!(
            parsed,
            vec![
                ("code".to_string(), 2.5),
                ("docs".to_string(), 0.5),
                ("wiki".to_string(), 0.0),
            ]
        );
        assert!(parse_mix_weights(Some("missing_equals")).is_err());
        assert!(parse_mix_weights(Some("code=not_a_num")).is_err());
        assert!(parse_mix_weights(Some("code=-0.5")).is_err());
    }

    #[test]
    fn test_apply_arch_overrides() {
        let mut cfg = ModelConfig::nano(1024);
        apply_arch_overrides(
            &mut cfg,
            &args(&[
                "--dim", "128",
                "--layers", "4",
                "--heads", "8",
                "--kv-heads", "2",
                "--hidden-dim", "256",
                "--max-seq-len", "512",
                "--rope-theta", "50000",
                "--tie-embeddings",
                "--no-qk-norm",
                "--qkv-bias",
                "--act-fn", "gelu",
                "--experts", "4",
                "--top-k", "2",
            ]),
        )
        .unwrap();
        assert_eq!(cfg.dim, 128);
        assert_eq!(cfg.n_layers, 4);
        assert_eq!(cfg.n_heads, 8);
        assert_eq!(cfg.n_kv_heads, 2);
        assert_eq!(cfg.head_dim, 16);
        assert_eq!(cfg.hidden_dim, 256);
        assert_eq!(cfg.max_seq_len, 512);
        assert!((cfg.rope_theta - 50_000.0).abs() < 1e-3);
        assert!(cfg.tie_word_embeddings);
        assert!(!cfg.qk_norm);
        assert!(cfg.qkv_bias);
        assert_eq!(cfg.act_fn, ActFn::GeluTanh);
        assert_eq!(cfg.n_experts, 4);
        assert_eq!(cfg.n_experts_per_tok, 2);

        // Validation error cases
        let mut bad_dim = ModelConfig::nano(1024);
        assert!(apply_arch_overrides(&mut bad_dim, &args(&["--dim", "100", "--heads", "8"])).is_err());

        let mut bad_kv = ModelConfig::nano(1024);
        assert!(apply_arch_overrides(&mut bad_kv, &args(&["--heads", "8", "--kv-heads", "3"])).is_err());

        let mut bad_moe = ModelConfig::nano(1024);
        assert!(apply_arch_overrides(&mut bad_moe, &args(&["--experts", "2", "--top-k", "4"])).is_err());

        let mut bad_num = ModelConfig::nano(1024);
        assert!(apply_arch_overrides(&mut bad_num, &args(&["--layers", "nope"])).is_err());
    }
}
