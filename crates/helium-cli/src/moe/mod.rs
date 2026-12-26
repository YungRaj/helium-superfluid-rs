//! `helium moe <command>`: Qwen3-MoE QLoRA workflow (convert, plan, eval, generate, chat, sft, dpo, grpo,
//! serve) on the `helium_moe::gpu` runtime. `--backend cpu` runs the same code on the host emulation of the
//! device kernels (tiny models / tests); `--backend cuda` needs a build with `--features cuda`.

pub mod algo;
pub mod chat;
pub mod data;
pub mod engine;
pub mod reward;
pub mod serve;
pub mod train;
#[cfg(test)]
mod tests;

use chat::{model_aux_dir, Msg, ThinkMode, ThinkSplitter};
use data::FormatOpts;
use engine::{model_config, Engine, ModelOpts};
use helium_core::{RagIndex, SamplerConfig};
use helium_moe::gpu::plan::{self, Geometry};
use helium_moe::gpu::{Backend, HostBackend};
use helium_moe::{convert_hf_to_hsfq, inspect_hsfq, LinearFormat, WeightQuantFormat};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub const USAGE: &str = r#"helium moe — Qwen3-MoE, DeepSeek-V2/V3/V4, GLM-4.7/5, Kimi-K2/K2.5 & Gemma 1/2/3/4 QLoRA / Inference

USAGE: helium moe <command> [flags]

COMMANDS
  fixture   --out <dir> [--variant 0|1] [--deepseek | --deepseek-v2-lite | --deepseek-v4 | --gemma2 | --gemma3 | --gemma4 | --gemma4-moe | --gemma4-ple] [--seed N]
            tiny random Qwen3-MoE, DeepSeek, or Gemma 2/3/4 checkpoint + tokenizer
  convert   --model <hf_dir> --out <model.hsfq> [--quant nf4|mxfp4] [--format nf4|mxfp4|bf16|f32] [--jobs N]
            HF safetensors -> Helium quantized (.hsfq) file (auto-detects Qwen3/Dense/DeepSeek/GLM/Kimi/Gemma 1-4)
            --hf-repo <org/repo> [--revision main] --out <model.hsfq> [--quant nf4|mxfp4] [--download-dir d] [--keep 3] [--dl-jobs 3]
            [--jobs N] [--keep-shards] [--plan-only]   stream: download shards with curl, convert as they arrive,
            delete consumed shards (peak disk ~ .hsfq + a few shards; HF_TOKEN honoured)
  inspect   --model <model.hsfq>   display .hsfq metadata, quant format (nf4/mxfp4/bf16/f32), architecture and size
  plan      [--model | --preset] <hf_dir|config.json|model.hsfq|30b|235b|deepseek-v3|deepseek-v4-flash|glm-4.7-flash|glm-5|moonlight-16b|kimi-k2.5|gemma-2-9b|gemma-3-27b|gemma-4-e2b|gemma-4-26b-a4b|gemma-4-31b|...>
            [--quant nf4|mxfp4] [--batch 1] [--seq 2048] [--devices 0,1] [--split a,b] [--gpu-mem-gb 80[,80]]  per-device memory estimate (no GPU needed)
  eval      [--text <file> --ctx 1024 --max-windows 0 --batch 4] [--data <chat.jsonl>] [--prompt <text> --max-new 64]
  generate  --prompt <text> [--system <text>] [--max-new 256] [--n 1] [--raw] [--show-think]
            [--draft-model <hf_dir|model.hsfq> [--draft-devices 0[,1]] [--draft-split <layers,layers>] [--spec-k 4]]
            (auto-detects DeepSeek/GLM/Kimi and Gemma 1/2/3/4 HF dirs & .hsfq)
  bench     --model <hf_dir|model.hsfq> [--backend cuda|rocm|cpu] [--max-new 48] [--batch 4] [--prompt <text>]
            benchmark single-stream (B=1) vs true multi-sequence batched (B=N) decode across all model families
  chat      interactive REPL (/reset, /exit) [--system <text>] [--max-new 1024] [--show-think]
            (auto-detects DeepSeek/GLM/Kimi and Gemma 1/2/3/4 HF dirs & .hsfq)
  sft       --data <train.jsonl|text> --out <dir> [--eval-data <f> | --eval-frac 0.02] [--steps N | --epochs 1]
            [--batch 4] [--grad-accum 4] [--seq 2048] [--pack [--no-doc-mask]] [--train-on all|last] [--eval-every 50] [--save-every 100]
            [--group-by-length] [--max-batch-tokens N]   (similar-length rows per batch; cap rows x len per batch)
  dpo       --data <pairs.jsonl> --out <dir> [--steps 100] [--pairs 2] [--grad-accum 4] [--seq 2048] [--beta 0.1]
            [--label-smoothing 0] [--ref init|base]
  grpo      --prompts <prompts.jsonl> --out <dir> --reward <exact | regex:<pat> | cmd:<program args>>
            [--steps 100] [--prompts-per-step 4] [--group 8] [--max-new 512] [--temperature 1.0] [--top-p 1.0]
            [--ppo-epochs 1] [--micro 8] [--beta 0.04] [--clip 0.2] [--clip-high 0.2] [--loss-norm seq|token]
            [--adv std|mean] [--reward-timeout 60] [--reward-fail 0] [--reward-jobs 8] [--ref init|base] [--show-every 10]
            [--max-turns 1] [--tool-cmd <program args>] [--tool-timeout 30]
            (--reward-regex <pat> / --reward-cmd <cmd> are aliases)
  serve     [--host 127.0.0.1] [--port 8080] [--model-id <name>] [--max-ctx 8192] [--stream-chunk 16]
            [--chat-template auto|qwen|deepseek|llama3|mistral|gemma|gemma4|helium]
            [--prefix-cache-mb 256] [--no-prefix-cache]
            [--adapters name=path[,name2=path2]] (repeatable; multi-LoRA hot-swapping via OpenAI "model" field)
            [--vision-weights <vision.safetensors>] (optional ViT/SigLIP weights for OpenAI multimodal image_url)
            [--draft-model <hf_dir|model.hsfq> [--draft-devices 0[,1]] [--draft-split <layers,layers>] [--spec-k 4]]
            (auto-detects DeepSeek/GLM/Kimi and Gemma 1/2/3/4 HF dirs & .hsfq)

MODEL FLAGS (all commands except fixture/convert/plan)
  --model <hf_dir|model.hsfq>     --tokenizer <tokenizer.json|dir> (default: next to the model)   --quant nf4|mxfp4
  --backend cpu|cuda (default: cuda if built with --features cuda)   --devices 0[,1]   --split <layers,layers>
  --draft-model <hf_dir|model.hsfq>   --draft-devices 0[,1]   --draft-split <layers,layers>   --spec-k 4
  --lora-r 16 --lora-alpha 32 --lora-targets q,k,v,o[,mlp,experts] [--rslora]   --adapter <adapter.safetensors|peft_dir>
  --seed N   --lm-chunk N   --kv-page 16   --kv-f32   --kv-fp8   --max-seq N --max-batch N (work-buffer geometry)
CHAT / DATA FLAGS
  --no-think (Qwen3 enable_thinking=false)   --raw (no chat template)   --system <text>
  --rag <index.hsfrag> [--rag-top-k 3] [--rag-max-chars 1500] [--rag-min-score 0.0] [--rag-prob 1.0]  (chat / generate / serve / sft / dpo / grpo)
SAMPLING  --temperature 0.7 --top-p 0.95 --top-k 0 --min-p 0 --repetition-penalty 1.0 (greedy: --temperature 0)
OPTIMIZER --lr 1e-4 --min-lr 1e-5 --warmup 10 --weight-decay 0 --max-grad-norm 1.0 --log-every 1
"#;

/// Minimal flag parser (`--key value`, `--flag`).
#[derive(Clone, Debug)]
pub struct Args(pub Vec<String>);

impl Args {
    pub fn get(&self, k: &str) -> Option<String> {
        self.0.windows(2).find(|w| w[0] == k).map(|w| w[1].clone())
    }
    pub fn get_all(&self, k: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut i = 0;
        while i + 1 < self.0.len() {
            if self.0[i] == k {
                out.push(self.0[i + 1].clone());
                i += 2;
            } else {
                i += 1;
            }
        }
        out
    }
    pub fn has(&self, k: &str) -> bool {
        self.0.iter().any(|a| a == k)
    }
    pub fn num<T: std::str::FromStr>(&self, k: &str, d: T) -> Result<T, String> {
        match self.get(k) {
            Some(s) => s.parse().map_err(|_| format!("{k}: cannot parse '{s}'")),
            None => Ok(d),
        }
    }
    pub fn list(&self, k: &str) -> Result<Option<Vec<usize>>, String> {
        match self.get(k) {
            Some(s) => Ok(Some(s.split(',').map(|x| x.trim().parse::<usize>().map_err(|_| format!("{k}: bad list '{s}'"))).collect::<Result<_, _>>()?)),
            None => Ok(None),
        }
    }
    pub fn path(&self, k: &str) -> Result<PathBuf, String> {
        self.get(k).map(PathBuf::from).ok_or_else(|| format!("missing {k}"))
    }
}

/// A command body that runs on a loaded engine, whatever the backend.
pub trait WithEngine {
    type Out;
    fn run<B: Backend>(self, eng: Engine<B>) -> Result<Self::Out, String>;
}

/// Construct the backend named by `--backend`, load the model (and optional draft model) and run `c`.
pub fn dispatch<C: WithEngine>(o: &ModelOpts, max_batch: usize, max_seq: usize, c: C) -> Result<C::Out, String> {
    match o.backend.as_str() {
        "cpu" | "host" => {
            let nd = o.devices.iter().max().copied().unwrap_or(0) + 1;
            let mut eng = Engine::load(HostBackend::new(nd), o, max_batch, max_seq)?;
            if o.draft_model.is_some() {
                let d_nd = o.draft_devices.as_deref().unwrap_or(&[0]).iter().max().copied().unwrap_or(0) + 1;
                eng.load_draft(HostBackend::new(d_nd), o, max_batch, max_seq)?;
            }
            c.run(eng)
        }
        "cuda" => dispatch_cuda(o, max_batch, max_seq, c),
        b => Err(format!("unknown --backend '{b}' (cpu | cuda)")),
    }
}

#[cfg(feature = "cuda")]
fn dispatch_cuda<C: WithEngine>(o: &ModelOpts, max_batch: usize, max_seq: usize, c: C) -> Result<C::Out, String> {
    let be = helium_moe::gpu::cuda::CudaBackend::new()?;
    let mut eng = Engine::load(be, o, max_batch, max_seq)?;
    if o.draft_model.is_some() {
        let dbe = helium_moe::gpu::cuda::CudaBackend::new()?;
        eng.load_draft(dbe, o, max_batch, max_seq)?;
    }
    c.run(eng)
}

#[cfg(not(feature = "cuda"))]
fn dispatch_cuda<C: WithEngine>(_: &ModelOpts, _: usize, _: usize, _: C) -> Result<C::Out, String> {
    Err("this helium binary was built without CUDA; rebuild with `cargo build --release --features cuda` or use --backend cpu".into())
}

pub fn sampler_from(a: &Args, default_temp: f32) -> Result<SamplerConfig, String> {
    Ok(SamplerConfig {
        temperature: a.num("--temperature", default_temp)?,
        top_k: a.num("--top-k", 0)?,
        top_p: a.num("--top-p", if default_temp > 0.0 { 0.95 } else { 1.0 })?,
        min_p: a.num("--min-p", 0.0)?,
        repetition_penalty: a.num("--repetition-penalty", 1.0)?,
    })
}

fn load_rag(a: &Args) -> Result<Option<RagIndex>, String> {
    match a.get("--rag") {
        Some(p) => {
            let idx = RagIndex::load(Path::new(&p))?;
            println!("[moe] RAG index {p} loaded");
            Ok(Some(idx))
        }
        None => Ok(None),
    }
}

fn opt_cfg(a: &Args, default_lr: f32, default_steps: usize, mo: &ModelOpts) -> Result<train::OptCfg, String> {
    Ok(train::OptCfg {
        steps: a.num("--steps", default_steps)?,
        lr: a.num("--lr", default_lr)?,
        min_lr: a.num("--min-lr", default_lr / 10.0)?,
        warmup: a.num("--warmup", 10)?,
        weight_decay: a.num("--weight-decay", 0.0)?,
        max_grad_norm: a.num("--max-grad-norm", 1.0)?,
        beta1: a.num("--adam-beta1", 0.9)?,
        beta2: a.num("--adam-beta2", 0.999)?,
        log_every: a.num("--log-every", 1)?,
        save_every: a.num("--save-every", 0)?,
        out_dir: a.get("--out").map(PathBuf::from),
        base_model_name: a.get("--base-model-name").unwrap_or_else(|| mo.base_model_name()),
        seed: mo.seed,
    })
}

/// Entry point for `helium moe ...`.
pub fn cmd_moe(argv: &[String]) -> Result<(), String> {
    let Some(cmd) = argv.first() else {
        print!("{USAGE}");
        return Ok(());
    };
    let a = Args(argv[1..].to_vec());
    match cmd.as_str() {
        "fixture" => cmd_fixture(&a),
        "convert" => cmd_convert(&a),
        "inspect" => cmd_inspect(&a),
        "plan" => cmd_plan(&a),
        "eval" => cmd_eval(&a),
        "generate" => cmd_generate(&a),
        "bench" => cmd_bench(&a),
        "chat" => cmd_chat(&a),
        "sft" => cmd_sft(&a),
        "dpo" => cmd_dpo(&a),
        "grpo" => cmd_grpo(&a),
        "serve" => cmd_serve(&a),
        "help" | "--help" | "-h" => {
            print!("{USAGE}");
            Ok(())
        }
        o => Err(format!("unknown moe command '{o}'\n{USAGE}")),
    }
}

// ------------------------------------------------------------------------------------------------ fixture / convert / plan

fn print_bench_table(label: &str, backend: &str, batch: usize, tok1: usize, ms1: f64, tokb: usize, msb: f64) {
    let tps1 = if ms1 > 0.0 { tok1 as f64 / (ms1 / 1000.0) } else { 0.0 };
    let tpsb = if msb > 0.0 { tokb as f64 / (msb / 1000.0) } else { 0.0 };
    let sp = if tps1 > 0.0 { tpsb / tps1 } else { 0.0 };
    println!("\n| Model | Backend | Mode | Tokens | Wall (ms) | Throughput | Speedup |");
    println!("|---|---|---|---|---|---|---|");
    println!("| `{label}` | `{backend}` | Single (`B=1`) | {tok1} | {ms1:.1} | **{tps1:.1} tok/s** | 1.00× |");
    println!("| `{label}` | `{backend}` | Batched (`B={batch}`) | {tokb} | {msb:.1} | **{tpsb:.1} tok/s** | **{sp:.2}×** |");
}

struct BenchCmd {
    label: String,
    be_name: String,
    prompt_i32: Vec<i32>,
    max_new: usize,
    batch: usize,
}

impl WithEngine for BenchCmd {
    type Out = ();
    fn run<B: Backend>(self, mut eng: Engine<B>) -> Result<(), String> {
        let greedy = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
        let _ = eng.generate(std::slice::from_ref(&self.prompt_i32), 4, &greedy, 1)?;
        let t0 = Instant::now();
        let o1 = eng.generate(std::slice::from_ref(&self.prompt_i32), self.max_new, &greedy, 1)?;
        let ms1 = t0.elapsed().as_secs_f64() * 1000.0;
        let prompts = vec![self.prompt_i32.clone(); self.batch];
        let tb0 = Instant::now();
        let ob = eng.generate(&prompts, self.max_new, &greedy, 1)?;
        let msb = tb0.elapsed().as_secs_f64() * 1000.0;
        print_bench_table(&self.label, &self.be_name, self.batch, o1[0].tokens.len(), ms1, ob.iter().map(|g| g.tokens.len()).sum(), msb);
        Ok(())
    }
}

fn cmd_bench(a: &Args) -> Result<(), String> {
    let mo = ModelOpts::parse(a)?;
    let max_new: usize = a.num("--max-new", 48)?;
    let batch: usize = a.num("--batch", 4usize)?.max(1);
    let prompt_txt = a.get("--prompt").unwrap_or_else(|| "List five interesting facts about space exploration.".to_string());
    let greedy = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };

    let tok = chat::MoeTokenizer::load(&mo.tokenizer)?;
    let prompt_i32 = tok.encode(&prompt_txt);
    let prompt_u32: Vec<u32> = prompt_i32.iter().map(|&t| t as u32).collect();
    let label = mo.model.file_name().and_then(|s| s.to_str()).unwrap_or("model").to_string();

    if let Some(kind) = detect_gemma_kind(&mo.model) {
        let is_cuda = mo.backend != "cpu";
        #[cfg(feature = "cuda")]
        if is_cuda {
            let be = helium_moe::gpu::cuda::CudaBackend::new()?;
            let mut r = if mo.model.is_dir() {
                helium_moe::gemma_gpu::GemmaBackendRunner::load_hf_dir(be, &mo.model, LinearFormat::Bf16)?
            } else {
                helium_moe::gemma_gpu::GemmaBackendRunner::load_hsfq(be, &mo.model)?
            };
            let _ = r.generate_with_sampler(&prompt_u32, 4, &greedy, 1, &[], None, |_| {})?;
            let t0 = Instant::now();
            let o1 = r.generate_with_sampler(&prompt_u32, max_new, &greedy, 1, &[], None, |_| {})?;
            let ms1 = t0.elapsed().as_secs_f64() * 1000.0;
            let prompts: Vec<&[u32]> = vec![prompt_u32.as_slice(); batch];
            let max_news = vec![max_new; batch];
            let samplers = vec![greedy.clone(); batch];
            let seeds: Vec<u64> = (1..=batch as u64).collect();
            let stops: Vec<&[u32]> = vec![&[]; batch];
            let mut cbs: Vec<Box<dyn FnMut(u32) -> bool>> = (0..batch).map(|_| Box::new(|_: u32| true) as Box<dyn FnMut(u32) -> bool>).collect();
            let tb0 = Instant::now();
            let ob = r.generate_batch_concurrent(&prompts, &max_news, &samplers, &seeds, &stops, &mut cbs)?;
            let msb = tb0.elapsed().as_secs_f64() * 1000.0;
            print_bench_table(&format!("{label} ({kind})"), "gpu", batch, o1.len(), ms1, ob.iter().map(Vec::len).sum(), msb);
            return Ok(());
        }
        let _ = is_cuda;
        let be = helium_moe::gpu::HostBackend::new(1);
        let mut r = if mo.model.is_dir() {
            helium_moe::gemma_gpu::GemmaBackendRunner::load_hf_dir(be, &mo.model, LinearFormat::Bf16)?
        } else {
            helium_moe::gemma_gpu::GemmaBackendRunner::load_hsfq(be, &mo.model)?
        };
        let t0 = Instant::now();
        let o1 = r.generate_with_sampler(&prompt_u32, max_new, &greedy, 1, &[], None, |_| {})?;
        let ms1 = t0.elapsed().as_secs_f64() * 1000.0;
        let prompts: Vec<&[u32]> = vec![prompt_u32.as_slice(); batch];
        let max_news = vec![max_new; batch];
        let samplers = vec![greedy.clone(); batch];
        let seeds: Vec<u64> = (1..=batch as u64).collect();
        let stops: Vec<&[u32]> = vec![&[]; batch];
        let mut cbs: Vec<Box<dyn FnMut(u32) -> bool>> = (0..batch).map(|_| Box::new(|_: u32| true) as Box<dyn FnMut(u32) -> bool>).collect();
        let tb0 = Instant::now();
        let ob = r.generate_batch_concurrent(&prompts, &max_news, &samplers, &seeds, &stops, &mut cbs)?;
        let msb = tb0.elapsed().as_secs_f64() * 1000.0;
        print_bench_table(&format!("{label} ({kind})"), "cpu", batch, o1.len(), ms1, ob.iter().map(Vec::len).sum(), msb);
        return Ok(());
    }

    if let Some(kind) = detect_deepseek_kind(&mo.model) {
        if kind != "deepseek_v4" {
            let is_cuda = mo.backend != "cpu";
            #[cfg(feature = "cuda")]
            if is_cuda {
                let be = helium_moe::gpu::cuda::CudaBackend::new()?;
                let mut r = if mo.model.is_dir() {
                    helium_moe::deepseek_gpu::DeepSeekV3BackendRunner::load_hf_dir(be, &mo.model, LinearFormat::Bf16)?
                } else {
                    helium_moe::deepseek_gpu::DeepSeekV3BackendRunner::load_hsfq(be, &mo.model)?
                };
                let _ = r.generate_with_sampler(&prompt_u32, 4, &greedy, 1, &[], None, |_| {})?;
                let t0 = Instant::now();
                let o1 = r.generate_with_sampler(&prompt_u32, max_new, &greedy, 1, &[], None, |_| {})?;
                let ms1 = t0.elapsed().as_secs_f64() * 1000.0;
                let prompts: Vec<&[u32]> = vec![prompt_u32.as_slice(); batch];
                let tb0 = Instant::now();
                let ob = r.generate_batch(&prompts, max_new, &greedy, 1, &[])?;
                let msb = tb0.elapsed().as_secs_f64() * 1000.0;
                print_bench_table(&format!("{label} ({kind})"), "gpu", batch, o1.len(), ms1, ob.iter().map(Vec::len).sum(), msb);
                return Ok(());
            }
            let _ = is_cuda;
            let be = helium_moe::gpu::HostBackend::new(1);
            let mut r = if mo.model.is_dir() {
                helium_moe::deepseek_gpu::DeepSeekV3BackendRunner::load_hf_dir(be, &mo.model, LinearFormat::Bf16)?
            } else {
                helium_moe::deepseek_gpu::DeepSeekV3BackendRunner::load_hsfq(be, &mo.model)?
            };
            let t0 = Instant::now();
            let o1 = r.generate_with_sampler(&prompt_u32, max_new, &greedy, 1, &[], None, |_| {})?;
            let ms1 = t0.elapsed().as_secs_f64() * 1000.0;
            let prompts: Vec<&[u32]> = vec![prompt_u32.as_slice(); batch];
            let tb0 = Instant::now();
            let ob = r.generate_batch(&prompts, max_new, &greedy, 1, &[])?;
            let msb = tb0.elapsed().as_secs_f64() * 1000.0;
            print_bench_table(&format!("{label} ({kind})"), "cpu", batch, o1.len(), ms1, ob.iter().map(Vec::len).sum(), msb);
            return Ok(());
        }
    }

    let be_name = if mo.backend == "cpu" { "cpu".to_string() } else { "gpu".to_string() };
    dispatch(&mo, batch, a.num("--max-seq", 1024)?, BenchCmd { label, be_name, prompt_i32, max_new, batch })
}

/// Return the MLA+MoE / DeepSeek `model_type` if `path` is a DeepSeek-V2/V3/V4, GLM-4.7/5, or Kimi-K2/K2.5/Moonlight
/// HF directory or `.hsfq` file.
pub fn detect_deepseek_kind(path: &Path) -> Option<String> {
    let is_supported = |mt: &str| {
        helium_moe::deepseek::is_mla_moe_model_type(mt) || matches!(mt, "deepseek_v4" | "deepseek_v41")
    };
    if path.is_dir() {
        let cfg_path = path.join("config.json");
        let text = std::fs::read_to_string(&cfg_path).ok()?;
        let v = helium_core::json::parse_json(&text).ok()?;
        let mt = v.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
        if is_supported(mt) {
            return Some(mt.to_string());
        }
        if let Some(inner) = v.get("text_config").and_then(|tc| tc.get("model_type")).and_then(|x| x.as_str()) {
            if is_supported(inner) {
                return Some(if !mt.is_empty() { mt.to_string() } else { inner.to_string() });
            }
        }
        None
    } else {
        let mt = helium_moe::deepseek_gpu::detect_hsfq_model_type(path)?;
        if is_supported(&mt) {
            Some(mt)
        } else {
            None
        }
    }
}

/// Return `true` if `path` is a HuggingFace checkpoint directory or `.hsfq` file for DeepSeek-V2/V3/V4.
pub fn is_deepseek_dir(path: &Path) -> bool {
    detect_deepseek_kind(path).is_some()
}

/// Return the Gemma `model_type` if `path` is a Gemma 1/2/3/4 HF directory, `config.json`, or `.hsfq` file.
pub fn detect_gemma_kind(path: &Path) -> Option<String> {
    if path.is_dir() {
        let cfg = helium_moe::gemma::GemmaConfig::from_file(&path.join("config.json")).ok()?;
        Some(cfg.model_type)
    } else if path.extension().and_then(|e| e.to_str()) == Some("json") {
        let cfg = helium_moe::gemma::GemmaConfig::from_file(path).ok()?;
        Some(cfg.model_type)
    } else if helium_moe::gemma_gpu::detect_gemma_hsfq(path) {
        let cfg = helium_moe::gemma_gpu::inspect_gemma_hsfq_config(path).ok()?;
        Some(cfg.model_type)
    } else {
        None
    }
}

/// Return `true` if `path` is a Gemma 1/2/3/4 HF directory or `.hsfq` file.
pub fn is_gemma_dir(path: &Path) -> bool {
    detect_gemma_kind(path).is_some()
}

/// Write a tiny randomly initialized Gemma 2 / 3 / 4 / 4-MoE / 4-PLE HF directory + tiny tokenizer.
pub fn write_gemma_fixture(dir: &Path, variant: &str, seed: u64) -> Result<(), String> {
    use helium_moe::gemma::{GemmaConfig, GemmaModel};
    let cfg = GemmaConfig::tiny_fixture(variant)?;
    let model = GemmaModel::random_tiny(cfg, seed);
    model.save_hf_dir(dir, false)?;
    chat::write_tiny_tokenizer(dir)
}

/// Write a tiny randomly initialized DeepSeek-V4 HF directory (`config.json` + `model.safetensors` + tiny tokenizer).
pub fn write_deepseek_v4_fixture(dir: &Path, seed: u64) -> Result<(), String> {
    use helium_moe::deepseek_v4::{DeepSeekV4Config, DeepSeekV4Model};
    let cfg = DeepSeekV4Config::tiny_fixture();
    let model = DeepSeekV4Model::init_random(cfg, seed);
    model.save_hf_dir(dir, helium_moe::st::Dtype::F32)?;
    chat::write_tiny_tokenizer(dir)
}

/// Write a tiny randomly initialized DeepSeek-V3 (or DeepSeek-V2-Lite when `v2_lite == true`)
/// HuggingFace directory (`config.json` + `model.safetensors` + tiny tokenizer) into `dir`.
pub fn write_deepseek_fixture(dir: &Path, v2_lite: bool, seed: u64) -> Result<(), String> {
    use helium_moe::deepseek::{DeepSeekV3Config, DeepSeekV3Model, ScoringFunc};
    let mut cfg = DeepSeekV3Config {
        model_type: "deepseek_v3".into(),
        vocab_size: 384,
        hidden_size: 32,
        num_hidden_layers: 3,
        intermediate_size: 48,
        moe_intermediate_size: 24,
        num_attention_heads: 4,
        num_key_value_heads: 4,
        q_lora_rank: Some(16),
        kv_lora_rank: 12,
        qk_nope_head_dim: 8,
        qk_rope_head_dim: 4,
        v_head_dim: 8,
        n_routed_experts: 8,
        n_shared_experts: 1,
        num_experts_per_tok: 2,
        first_k_dense_replace: 1,
        routed_scaling_factor: 2.5,
        n_group: 2,
        topk_group: 1,
        scoring_func: ScoringFunc::Sigmoid,
        norm_topk_prob: true,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        rope_yarn_factor: 1.0,
        rope_orig_max_pos: 0,
        rope_beta_fast: 32.0,
        rope_beta_slow: 1.0,
        rope_mscale: 1.0,
        rope_mscale_all_dim: 0.0,
        max_position_embeddings: 1024,
        tie_word_embeddings: false,
        index_head_dim: 0,
        index_n_heads: 0,
        index_topk: 0,
    };
    if v2_lite {
        cfg.model_type = "deepseek_v2".into();
        cfg.q_lora_rank = None;
        cfg.scoring_func = ScoringFunc::Softmax;
        cfg.n_group = 1;
        cfg.topk_group = 1;
        cfg.norm_topk_prob = false;
        cfg.routed_scaling_factor = 1.0;
        cfg.n_shared_experts = 2;
    }
    let model = DeepSeekV3Model::random_tiny(cfg, seed);
    model.save_hf_dir(dir, helium_moe::st::Dtype::F32)?;
    chat::write_tiny_tokenizer(dir)
}

/// Write the tiny GPU-compatible fixture model + tokenizer into `dir`.
pub fn write_fixture(dir: &Path, variant: u32, seed: u64) -> Result<(), String> {
    let json = helium_moe::gpu::selftest::gpu_tiny_config_json(variant);
    helium_moe::fixture::write_tiny_checkpoint(dir, &json, &helium_moe::fixture::TinyCheckpointOpts { seed, ..Default::default() })?;
    chat::write_tiny_tokenizer(dir)
}

fn cmd_fixture(a: &Args) -> Result<(), String> {
    let dir = a.path("--out")?;
    let seed = a.num("--seed", 7)?;
    for (flag, variant, label) in [
        ("--gemma4-moe", "gemma4-moe", "Gemma 4 MoE"),
        ("--gemma4-ple", "gemma4-ple", "Gemma 4 PLE + Shared-KV"),
        ("--gemma4", "gemma4", "Gemma 4"),
        ("--gemma3", "gemma3", "Gemma 3"),
        ("--gemma2", "gemma2", "Gemma 2"),
    ] {
        if a.has(flag) {
            write_gemma_fixture(&dir, variant, seed)?;
            println!("wrote tiny {label} fixture (model + tokenizer + chat template) to {}", dir.display());
            return Ok(());
        }
    }
    if a.has("--deepseek-v4") {
        write_deepseek_v4_fixture(&dir, seed)?;
        println!("wrote tiny DeepSeek-V4 fixture (model + tokenizer + chat template) to {}", dir.display());
        return Ok(());
    }
    if a.has("--deepseek") || a.has("--deepseek-v2-lite") {
        let v2_lite = a.has("--deepseek-v2-lite");
        write_deepseek_fixture(&dir, v2_lite, seed)?;
        let label = if v2_lite { "DeepSeek-V2-Lite" } else { "DeepSeek-V3" };
        println!("wrote tiny {label} fixture (model + tokenizer + chat template) to {}", dir.display());
        return Ok(());
    }
    write_fixture(&dir, a.num("--variant", 0)?, seed)?;
    println!("wrote tiny Qwen3-MoE fixture (model + tokenizer + chat template) to {}", dir.display());
    Ok(())
}

fn cmd_convert(a: &Args) -> Result<(), String> {
    if a.get("--hf-repo").is_some() {
        return cmd_convert_stream(a);
    }
    let src = a.path("--model")?;
    let out = a.path("--out")?;
    let fmt = match a.get("--quant") {
        Some(q) => WeightQuantFormat::parse(&q)?.to_linear_format(),
        None => LinearFormat::parse(&a.get("--format").unwrap_or_else(|| "nf4".into()))?,
    };
    let t = Instant::now();
    let n = if is_gemma_dir(&src) {
        helium_moe::gemma_gpu::convert_gemma_hf_to_hsfq(&src, &out, fmt)?
    } else if let Some(ds_kind) = detect_deepseek_kind(&src) {
        if matches!(ds_kind.as_str(), "deepseek_v4" | "deepseek_v41") {
            helium_moe::deepseek_gpu::convert_deepseek_v4_to_hsfq(&src, &out, fmt)?
        } else {
            helium_moe::deepseek_gpu::convert_deepseek_v3_to_hsfq(&src, &out, fmt)?
        }
    } else if src.join("model.safetensors.index.json").is_file() || src.join("model.safetensors").is_file() {
        let o = helium_moe::convert::StreamOpts { fmt, jobs: a.num("--jobs", 0)?, verbose: true, ..Default::default() };
        helium_moe::convert::convert_local_dir(&src, &out, &o)?.bytes_written
    } else {
        convert_hf_to_hsfq(&src, &out, fmt)?
    };
    println!("[moe convert] wrote {} ({:.2} GB, {}) in {:.1}s", out.display(), n as f64 / 1e9, fmt.name(), t.elapsed().as_secs_f64());
    if !a.has("--no-copy-tokenizer") {
        let od = model_aux_dir(&out);
        for f in ["tokenizer.json", "tiktoken.model", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"] {
            let (s, d) = (src.join(f), od.join(f));
            if s.is_file() && !d.exists() {
                std::fs::copy(&s, &d).map_err(|e| format!("copy {f}: {e}"))?;
                println!("[moe convert] copied {f} -> {}", d.display());
            }
        }
    }
    Ok(())
}

/// `convert --hf-repo`: download shards with curl and convert them as they arrive, deleting consumed shards.
fn cmd_convert_stream(a: &Args) -> Result<(), String> {
    use helium_moe::convert::{convert_from_fetcher, index_total_size, parse_index, plan_stream, Fetcher, StreamOpts};
    let repo = a.get("--hf-repo").unwrap();
    let hub = helium_moe::hub::HfHub::new(&repo, &a.get("--revision").unwrap_or_else(|| "main".into()))?;
    let out = a.path("--out")?;
    let dl = a.get("--download-dir").map(PathBuf::from).unwrap_or_else(|| model_aux_dir(&out).join(".hf_download"));
    std::fs::create_dir_all(&dl).map_err(|e| format!("{}: {e}", dl.display()))?;
    let fmt = match a.get("--quant") {
        Some(q) => WeightQuantFormat::parse(&q)?.to_linear_format(),
        None => LinearFormat::parse(&a.get("--format").unwrap_or_else(|| "nf4".into()))?,
    };
    let keep: usize = a.num("--keep", 3)?;
    let o = StreamOpts {
        fmt,
        jobs: a.num("--jobs", 0)?,
        prefetch: keep.max(1),
        dl_jobs: a.num("--dl-jobs", keep.clamp(1, 4))?,
        group_bytes: a.num::<usize>("--group-gb", 4)? << 30,
        delete_shards: !a.has("--keep-shards"),
        verbose: true,
    };
    println!("[moe convert] {} @ {} -> {} (download dir {}, prefetch {}, {} parallel downloads, token: {})", hub.repo, hub.revision, out.display(), dl.display(), o.prefetch, o.dl_jobs, if hub.token.is_some() { "yes" } else { "no" });
    // small files first (tokenizer / template are copied next to the output)
    let od = model_aux_dir(&out);
    std::fs::create_dir_all(&od).map_err(|e| e.to_string())?;
    for f in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"] {
        let p = od.join(f);
        if p.is_file() {
            continue;
        }
        match hub.fetch(f, &p) {
            Ok(()) => println!("[moe convert] fetched {f}"),
            Err(e) if f == "config.json" || f == "tokenizer.json" => return Err(e),
            Err(_) => {}
        }
    }
    if let Ok(gcfg) = helium_moe::gemma::GemmaConfig::from_file(&od.join("config.json")) {
        let ip = dl.join("model.safetensors.index.json");
        let weight_map: std::collections::BTreeMap<String, String> = match hub.fetch("model.safetensors.index.json", &ip) {
            Ok(()) => {
                let txt = std::fs::read_to_string(&ip).map_err(|e| e.to_string())?;
                parse_index(&txt)?
            }
            Err(_) => {
                let sp = dl.join("model.safetensors");
                hub.fetch("model.safetensors", &sp)?;
                let sf = helium_moe::st::StFile::open(&sp)?;
                let mut m = std::collections::BTreeMap::new();
                for name in sf.tensors.keys() {
                    m.insert(name.clone(), "model.safetensors".to_string());
                }
                m
            }
        };
        if a.has("--plan-only") {
            let mut all_shards: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
            let mut text_shards: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
            for (k, sh) in &weight_map {
                all_shards.insert(sh.as_str());
                if !k.contains("vision_tower") && !k.contains("audio_tower") && !k.contains("embed_vision") && !k.contains("embed_audio") && !k.contains("multi_modal_projector") {
                    text_shards.insert(sh.as_str());
                }
            }
            println!(
                "[moe convert] Gemma ({}) plan: {}/{} text shards ({} vision/audio-only shards skipped)",
                gcfg.model_type,
                text_shards.len(),
                all_shards.len(),
                all_shards.len().saturating_sub(text_shards.len())
            );
            return Ok(());
        }
        let t = Instant::now();
        let rep = helium_moe::gemma_gpu::convert_gemma_from_fetcher(&gcfg, &weight_map, &hub, &dl, &out, &o)?;
        println!(
            "[moe convert] wrote Gemma ({}) {} ({:.2} GB, {}) in {:.1}s ({:.0}s waiting for downloads); {} shards",
            gcfg.model_type,
            out.display(),
            rep.bytes_written as f64 / 1e9,
            fmt.name(),
            t.elapsed().as_secs_f64(),
            rep.wait_secs,
            rep.shards,
        );
        return Ok(());
    }
    if a.has("--plan-only") {
        let cfg = helium_moe::Qwen3MoeConfig::from_file(&od.join("config.json"))?;
        let ip = dl.join("model.safetensors.index.json");
        hub.fetch("model.safetensors.index.json", &ip)?;
        let txt = std::fs::read_to_string(&ip).map_err(|e| e.to_string())?;
        let plan = plan_stream(&cfg, &parse_index(&txt)?)?;
        let total = index_total_size(&txt).unwrap_or(0);
        let per = total as f64 / plan.order.len().max(1) as f64;
        println!(
            "[moe convert] plan: {} shards ({:.1} GB total, ~{:.2} GB each); at most {} shards live at once -> peak shard disk ~{:.1} GB with --keep {}",
            plan.order.len(),
            total as f64 / 1e9,
            per / 1e9,
            plan.max_live,
            (plan.max_live + keep + 1) as f64 * per / 1e9,
            keep
        );
        if let Err(e) = helium_moe::gpu::check_supported(&cfg) {
            println!("[moe convert] WARNING: GPU runtime: {e}");
        } else {
            println!("[moe convert] architecture supported by the GPU runtime");
        }
        return Ok(());
    }
    let t = Instant::now();
    let (rep, cfg) = convert_from_fetcher(&hub, &dl, &out, &o)?;
    println!(
        "[moe convert] wrote {} ({:.2} GB, {}) in {:.1}s ({:.0}s waiting for downloads); {} shards, peak {} on disk ({:.1} GB)",
        out.display(),
        rep.bytes_written as f64 / 1e9,
        fmt.name(),
        t.elapsed().as_secs_f64(),
        rep.wait_secs,
        rep.shards,
        rep.peak_resident_shards,
        rep.peak_resident_bytes as f64 / 1e9
    );
    if let Err(e) = helium_moe::gpu::check_supported(&cfg) {
        println!("[moe convert] WARNING: the GPU runtime will not load this model: {e}");
    }
    Ok(())
}

fn cmd_inspect(a: &Args) -> Result<(), String> {
    let path = match a.get("--model") {
        Some(p) => PathBuf::from(p),
        None => match a.0.first() {
            Some(p) if !p.starts_with('-') => PathBuf::from(p),
            _ => return Err("missing --model <model.hsfq>".into()),
        },
    };
    if helium_moe::gemma_gpu::detect_gemma_hsfq(&path) {
        let (cfg, fmt, n_tensors, file_bytes) = helium_moe::gemma_gpu::inspect_gemma_hsfq_info(&path)?;
        let bpw = WeightQuantFormat::from_linear_format(fmt)
            .map(|q| format!("{:.2} bpw", q.bits_per_weight()))
            .unwrap_or_else(|| match fmt {
                LinearFormat::Bf16 => "16.00 bpw".into(),
                LinearFormat::F32 => "32.00 bpw".into(),
                _ => String::new(),
            });
        let extra = if cfg.enable_moe_block {
            format!("MoE {}x{} (top-{}) + dense {}", cfg.num_experts, cfg.moe_intermediate_size, cfg.top_k_experts, cfg.intermediate_size)
        } else if cfg.hidden_size_per_layer_input > 0 {
            format!("dense {} + PLE {} + {} shared-KV", cfg.intermediate_size, cfg.hidden_size_per_layer_input, cfg.num_kv_shared_layers)
        } else {
            format!("dense mlp {}", cfg.intermediate_size)
        };
        println!("file: {}", path.display());
        println!("format: {} (v1)", helium_moe::gemma_gpu::HSFQ_GEMMA_FORMAT);
        println!("quant: {} ({bpw})", fmt.name());
        println!(
            "model: {} ({:?}) | hidden {} | layers {} | {} | vocab {}",
            cfg.model_type, cfg.version, cfg.hidden_size, cfg.num_hidden_layers, extra, cfg.vocab_size
        );
        println!("tensors: {} | size: {:.2} MB ({} bytes)", n_tensors, file_bytes as f64 / 1e6, file_bytes);
        return Ok(());
    }
    if let Ok(dinfo) = helium_moe::deepseek_gpu::inspect_deepseek_hsfq(&path) {
        let bpw = WeightQuantFormat::from_linear_format(dinfo.linear_format)
            .map(|q| format!("{:.2} bpw", q.bits_per_weight()))
            .unwrap_or_else(|| match dinfo.linear_format {
                LinearFormat::Bf16 => "16.00 bpw".into(),
                LinearFormat::F32 => "32.00 bpw".into(),
                _ => String::new(),
            });
        println!("file: {}", path.display());
        println!("format: {} (v{})", dinfo.format, dinfo.version);
        println!("quant: {} ({bpw})", dinfo.linear_format.name());
        match dinfo.kind {
            helium_moe::deepseek_gpu::DeepSeekHsfqKind::V3(c) => {
                println!(
                    "model: {} | hidden {} | layers {} | {} experts x {} (top-{}, shared {}) | vocab {}",
                    c.model_type, c.hidden_size, c.num_hidden_layers, c.n_routed_experts, c.moe_intermediate_size, c.num_experts_per_tok, c.n_shared_experts, c.vocab_size
                );
            }
            helium_moe::deepseek_gpu::DeepSeekHsfqKind::V4(c) => {
                println!(
                    "model: {} | hidden {} | layers {} ({} hash) | {} experts x {} (top-{}, shared {}) | mHC x{} | CSA head_dim {} | vocab {}",
                    c.model_type, c.hidden_size, c.num_hidden_layers, c.num_hash_layers, c.n_routed_experts, c.moe_intermediate_size, c.num_experts_per_tok, c.n_shared_experts, c.hc_mult, c.head_dim, c.vocab_size
                );
            }
        }
        println!("tensors: {} | size: {:.2} MB ({} bytes)", dinfo.num_tensors, dinfo.file_bytes as f64 / 1e6, dinfo.file_bytes);
        return Ok(());
    }
    let info = inspect_hsfq(&path)?;
    let bpw = WeightQuantFormat::from_linear_format(info.linear_format)
        .map(|q| format!("{:.2} bpw", q.bits_per_weight()))
        .unwrap_or_else(|| match info.linear_format {
            LinearFormat::Bf16 => "16.00 bpw".into(),
            LinearFormat::F32 => "32.00 bpw".into(),
            _ => String::new(),
        });
    let ffn_desc = if info.config.is_dense() {
        format!("dense mlp {}", info.config.intermediate_size)
    } else {
        format!("{} experts x {} (top-{})", info.config.num_experts, info.config.moe_intermediate_size, info.config.num_experts_per_tok)
    };
    println!("file: {}", path.display());
    println!("format: {} (v{})", info.format, info.version);
    println!("quant: {} ({bpw})", info.linear_format.name());
    println!(
        "model: {} | hidden {} | layers {} | {} | vocab {}",
        info.config.model_type, info.config.hidden_size, info.config.num_hidden_layers, ffn_desc, info.config.vocab_size
    );
    println!("tensors: {} | size: {:.2} MB ({} bytes)", info.num_tensors, info.file_bytes as f64 / 1e6, info.file_bytes);
    Ok(())
}

fn cmd_plan(a: &Args) -> Result<(), String> {
    let model_arg = a
        .get("--preset")
        .or_else(|| a.get("--model"))
        .unwrap_or_else(|| "30b".into());
    let quant = match a.get("--quant") {
        Some(q) => WeightQuantFormat::parse(&q)?,
        None => {
            let p = Path::new(&model_arg);
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("hsfq") {
                inspect_hsfq(p)
                    .ok()
                    .and_then(|i| WeightQuantFormat::from_linear_format(i.linear_format))
                    .or_else(|| {
                        helium_moe::deepseek_gpu::inspect_deepseek_hsfq(p)
                            .ok()
                            .and_then(|i| WeightQuantFormat::from_linear_format(i.linear_format))
                    })
                    .or_else(|| {
                        helium_moe::gemma_gpu::inspect_gemma_hsfq_info(p)
                            .ok()
                            .and_then(|(_, fmt, _, _)| WeightQuantFormat::from_linear_format(fmt))
                    })
                    .unwrap_or_default()
            } else {
                WeightQuantFormat::Nf4
            }
        }
    };

    // Gemma 1 / 2 / 3 / 4 preset or checkpoint planning path
    let gemma_cfg = helium_moe::gemma::GemmaConfig::preset(&model_arg).or_else(|| {
        let p = Path::new(&model_arg);
        if p.is_dir() {
            helium_moe::gemma::GemmaConfig::from_file(&p.join("config.json")).ok()
        } else if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("json") {
            helium_moe::gemma::GemmaConfig::from_file(p).ok()
        } else if p.is_file() && helium_moe::gemma_gpu::detect_gemma_hsfq(p) {
            helium_moe::gemma_gpu::inspect_gemma_hsfq_config(p).ok()
        } else {
            None
        }
    });
    if let Some(cfg) = gemma_cfg {
        let batch: usize = a.num("--batch", 1)?;
        let seq: usize = a.num("--seq", 2048)?;
        let devices = a.list("--devices")?.unwrap_or_else(|| vec![0]);
        let mems: Vec<f64> = a
            .get("--gpu-mem-gb")
            .unwrap_or_else(|| "80".into())
            .split(',')
            .map(|s| s.trim().parse::<f64>().map_err(|_| format!("--gpu-mem-gb: bad value '{s}'")))
            .collect::<Result<_, _>>()?;
        let caps: Vec<u64> = (0..devices.len())
            .map(|i| (mems[i.min(mems.len() - 1)] * (1u64 << 30) as f64) as u64)
            .collect();
        let split = match a.list("--split")? {
            Some(s) => s,
            None => match plan::gemma_auto_split(&cfg, batch, seq, &caps, quant) {
                Ok(s) => s,
                Err(e) => {
                    println!("auto split failed: {e}");
                    let l = cfg.num_hidden_layers;
                    let n = devices.len();
                    (0..n).map(|i| l / n + usize::from(i < l % n)).collect()
                }
            },
        };
        let est = plan::gemma_estimate(&cfg, batch, seq, &devices, &split, quant)?;
        println!("quant: {} ({:.2} bpw)", quant.name(), quant.bits_per_weight());
        print!("{}", plan::gemma_format_report(&cfg, batch, seq, quant, &est));
        return Ok(());
    }

    // DeepSeek-V4 preset or checkpoint planning path
    let v4_cfg = plan::deepseek_v4_preset_config(&model_arg).or_else(|| {
        let p = Path::new(&model_arg);
        if p.is_dir() {
            helium_moe::deepseek_v4::DeepSeekV4Config::from_file(&p.join("config.json")).ok()
        } else if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("hsfq") {
            match helium_moe::deepseek_gpu::inspect_deepseek_hsfq(p).ok()?.kind {
                helium_moe::deepseek_gpu::DeepSeekHsfqKind::V4(c) => Some(c),
                _ => None,
            }
        } else {
            None
        }
    });
    if let Some(cfg) = v4_cfg {
        let batch: usize = a.num("--batch", 1)?;
        let seq: usize = a.num("--seq", 2048)?;
        let devices = a.list("--devices")?.unwrap_or_else(|| vec![0]);
        let mems: Vec<f64> = a
            .get("--gpu-mem-gb")
            .unwrap_or_else(|| "80".into())
            .split(',')
            .map(|s| s.trim().parse::<f64>().map_err(|_| format!("--gpu-mem-gb: bad value '{s}'")))
            .collect::<Result<_, _>>()?;
        let caps: Vec<u64> = (0..devices.len())
            .map(|i| (mems[i.min(mems.len() - 1)] * (1u64 << 30) as f64) as u64)
            .collect();
        let split = match a.list("--split")? {
            Some(s) => s,
            None => match plan::deepseek_v4_auto_split(&cfg, batch, seq, &caps, quant) {
                Ok(s) => s,
                Err(e) => {
                    println!("auto split failed: {e}");
                    let l = cfg.num_hidden_layers;
                    let n = devices.len();
                    (0..n).map(|i| l / n + usize::from(i < l % n)).collect()
                }
            },
        };
        let est = plan::deepseek_v4_estimate(&cfg, batch, seq, &devices, &split, quant)?;
        println!("quant: {} ({:.2} bpw)", quant.name(), quant.bits_per_weight());
        print!("{}", plan::deepseek_v4_format_report(&cfg, batch, seq, quant, &est));
        return Ok(());
    }

    // MLA+MoE (DeepSeek-V2/V3/R1, GLM-4.7-Flash, GLM-5/5.3, Moonlight-16B, Kimi-K2/K2.5) planning path
    let v3_cfg = plan::deepseek_preset_config(&model_arg).or_else(|| {
        let p = Path::new(&model_arg);
        if p.is_dir() {
            helium_moe::deepseek::DeepSeekV3Config::from_file(&p.join("config.json")).ok()
        } else if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("json") {
            helium_moe::deepseek::DeepSeekV3Config::from_file(p).ok()
        } else if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("hsfq") {
            match helium_moe::deepseek_gpu::inspect_deepseek_hsfq(p).ok()?.kind {
                helium_moe::deepseek_gpu::DeepSeekHsfqKind::V3(c) => Some(c),
                _ => None,
            }
        } else {
            None
        }
    });
    if let Some(cfg) = v3_cfg {
        let batch: usize = a.num("--batch", 1)?;
        let seq: usize = a.num("--seq", 2048)?;
        let devices = a.list("--devices")?.unwrap_or_else(|| vec![0]);
        let mems: Vec<f64> = a
            .get("--gpu-mem-gb")
            .unwrap_or_else(|| "80".into())
            .split(',')
            .map(|s| s.trim().parse::<f64>().map_err(|_| format!("--gpu-mem-gb: bad value '{s}'")))
            .collect::<Result<_, _>>()?;
        let caps: Vec<u64> = (0..devices.len())
            .map(|i| (mems[i.min(mems.len() - 1)] * (1u64 << 30) as f64) as u64)
            .collect();
        let split = match a.list("--split")? {
            Some(s) => s,
            None => match plan::deepseek_auto_split(&cfg, batch, seq, &caps) {
                Ok(s) => s,
                Err(e) => {
                    println!("auto split failed: {e}");
                    let l = cfg.num_hidden_layers;
                    let n = devices.len();
                    (0..n).map(|i| l / n + usize::from(i < l % n)).collect()
                }
            },
        };
        let est = plan::deepseek_estimate(&cfg, batch, seq, &devices, &split)?;
        println!("quant: {} ({:.2} bpw)", quant.name(), quant.bits_per_weight());
        print!("{}", plan::deepseek_format_report(&cfg, batch, seq, &est));
        return Ok(());
    }

    let cfg = match plan::preset_config_json(&model_arg) {
        Some(json) => helium_moe::Qwen3MoeConfig::from_json_str(&json)?,
        None => model_config(Path::new(&model_arg))?,
    };
    let r: usize = a.num("--lora-r", 16)?;
    let lc = helium_moe::LoraConfig {
        r,
        alpha: a.num("--lora-alpha", 2.0 * r as f32)?,
        targets: helium_moe::LoraTargets::from_list(&a.get("--lora-targets").unwrap_or_else(|| "q,k,v,o".into()))?,
        rslora: a.has("--rslora"),
    };
    let g = Geometry::new(&cfg, a.num("--batch", 1)?, a.num("--seq", 2048)?, a.num("--lm-chunk", 0)?)
        .with_micro_batches(a.num("--micro-batches", 1)?);
    let devices = a.list("--devices")?.unwrap_or_else(|| vec![0]);
    let mems: Vec<f64> = a
        .get("--gpu-mem-gb")
        .unwrap_or_else(|| "80".into())
        .split(',')
        .map(|s| s.trim().parse::<f64>().map_err(|_| format!("--gpu-mem-gb: bad value '{s}'")))
        .collect::<Result<_, _>>()?;
    let caps: Vec<u64> = (0..devices.len()).map(|i| (mems[i.min(mems.len() - 1)] * (1u64 << 30) as f64) as u64).collect();
    let split = match a.list("--split")? {
        Some(s) => s,
        None => match plan::auto_split_quant(&cfg, &lc, &g, &caps, quant) {
            Ok(s) => s,
            Err(e) => {
                println!("auto split failed: {e}");
                let l = cfg.num_hidden_layers;
                let n = devices.len();
                (0..n).map(|i| l / n + usize::from(i < l % n)).collect()
            }
        },
    };
    let est = plan::estimate_quant(&cfg, &lc, &g, &devices, &split, quant)?;
    println!("quant: {} ({:.2} bpw)", quant.name(), quant.bits_per_weight());
    print!("{}", plan::format_report(&cfg, &g, &est));
    let mut fits = true;
    for (d, t) in plan::per_device_totals(&est) {
        let cap = caps[devices.iter().position(|&x| x == d).unwrap_or(0)];
        let ok = t <= cap;
        fits &= ok;
        println!("device {d}: {:.2} GiB of {:.0} GiB {}", t as f64 / (1u64 << 30) as f64, cap as f64 / (1u64 << 30) as f64, if ok { "OK" } else { "DOES NOT FIT" });
    }
    let dl: Vec<String> = devices.iter().map(|d| d.to_string()).collect();
    let sl: Vec<String> = split.iter().map(|d| d.to_string()).collect();
    println!("flags: --devices {} --split {}  ({})", dl.join(","), sl.join(","), if fits { "fits" } else { "over budget" });
    println!("note: generation adds a KV cache (bf16) of 2 * layers * kv_heads * head_dim * 2 B per token per sequence.");
    Ok(())
}

// ------------------------------------------------------------------------------------------------ eval / generate / chat

struct EvalCmd {
    a: Args,
}

impl WithEngine for EvalCmd {
    type Out = ();
    fn run<B: Backend>(self, mut eng: Engine<B>) -> Result<(), String> {
        let a = &self.a;
        if let Some(t) = a.get("--text") {
            let text = std::fs::read_to_string(&t).map_err(|e| format!("{t}: {e}"))?;
            let t0 = Instant::now();
            let ids = eng.tok.encode(&text);
            println!("[eval] {t}: {} chars -> {} tokens ({:.1}s)", text.len(), ids.len(), t0.elapsed().as_secs_f64());
            let ctx = a.num("--ctx", eng.max_seq)?;
            let t1 = Instant::now();
            let (nll, n, w) = eng.stream_nll(&ids, ctx, a.num("--max-windows", 0)?, a.num("--batch", eng.max_batch)?)?;
            let el = t1.elapsed().as_secs_f64();
            println!(
                "[eval] perplexity {:.4} (nll/token {:.4}) over {n} tokens in {w} windows of {ctx} | {:.1}s, {:.0} tok/s",
                algo::perplexity(nll, n),
                nll / n.max(1) as f64,
                el,
                n as f64 / el.max(1e-9)
            );
        }
        if let Some(d) = a.get("--data") {
            let rag = load_rag(a)?;
            let fo = format_opts(a, &eng, rag.as_ref());
            let (exs, skipped) = data::load_sft(Path::new(&d), &fo, eng.max_seq)?;
            let rows = train::rows_of(&exs, eng.max_seq, false);
            let bs = a.num("--batch", eng.max_batch)?;
            let l = train::eval_rows(&mut eng, &rows, bs, 0)?;
            println!("[eval] {d}: {} examples ({skipped} skipped), assistant-token loss {l:.4}, ppl {:.3}", exs.len(), l.exp());
        }
        if let Some(p) = a.get("--prompt") {
            let sampler = sampler_from(a, 0.0)?;
            let rag = load_rag(a)?;
            let ids = prompt_ids(a, &eng, &p, None, rag.as_ref())?;
            let t0 = Instant::now();
            let out = eng.generate(&[ids], a.num("--max-new", 64)?, &sampler, eng_seed(a))?;
            let el = t0.elapsed().as_secs_f64();
            println!("[eval] prompt: {p:?}\n[eval] completion ({} tokens, {:.1} tok/s): {}", out[0].tokens.len(), out[0].tokens.len() as f64 / el.max(1e-9), eng.decode_completion(&out[0].tokens));
        }
        Ok(())
    }
}

fn eng_seed(a: &Args) -> u64 {
    a.num("--seed", 1234u64).unwrap_or(1234)
}

fn format_opts<'a, B: Backend>(a: &'a Args, eng: &'a Engine<B>, rag: Option<&'a RagIndex>) -> FormatOpts<'a> {
    FormatOpts {
        tok: &eng.tok,
        tmpl: &eng.tmpl,
        train_all_assistant: a.get("--train-on").as_deref() != Some("last"),
        raw: a.has("--raw"),
        enable_thinking: !a.has("--no-think"),
        rag,
        rag_top_k: a.num("--rag-top-k", 3).unwrap_or(3),
        rag_max_chars: a.num("--rag-max-chars", 1500).unwrap_or(1500),
        rag_min_score: a.num("--rag-min-score", 0.0f32).unwrap_or(0.0),
        rag_prob: a.num("--rag-prob", 1.0f64).unwrap_or(1.0).clamp(0.0, 1.0),
        rag_seed: eng_seed(a),
        system: None,
    }
}

/// Encode a user prompt with the chat template (or raw), optional system prompt / RAG / history.
fn render_prompt_ids(
    a: &Args,
    tok: &chat::MoeTokenizer,
    tmpl: &chat::ChatTemplate,
    user: &str,
    history: Option<&[Msg]>,
    rag: Option<&RagIndex>,
) -> Result<Vec<i32>, String> {
    if a.has("--raw") {
        return Ok(tok.encode(user));
    }
    let mut msgs: Vec<Msg> = Vec::new();
    if let Some(s) = a.get("--system") {
        msgs.push(Msg::new("system", &s));
    }
    if let Some(h) = history {
        msgs.extend_from_slice(h);
    }
    msgs.push(Msg::new("user", user));
    let _ = data::augment_with_rag_min(
        &mut msgs,
        rag,
        a.num("--rag-top-k", 3)?,
        a.num("--rag-max-chars", 1500)?,
        a.num("--rag-min-score", 0.0f32)?,
    );
    Ok(tok.encode(&tmpl.prompt(&msgs, !a.has("--no-think"))))
}

fn prompt_ids<B: Backend>(a: &Args, eng: &Engine<B>, user: &str, history: Option<&[Msg]>, rag: Option<&RagIndex>) -> Result<Vec<i32>, String> {
    render_prompt_ids(a, &eng.tok, &eng.tmpl, user, history, rag)
}

fn decode_completion_tokens(tok: &chat::MoeTokenizer, stops: &[i32], toks: &[i32]) -> String {
    let end = if toks.last().is_some_and(|t| stops.contains(t)) {
        toks.len() - 1
    } else {
        toks.len()
    };
    tok.decode(&toks[..end])
}

fn load_moe_vision_encoder(
    a: &Args,
    lm_dim: usize,
) -> Result<Option<Arc<helium_core::vision::VisionEncoder>>, String> {
    let Some(vw) = a.get("--vision-weights") else {
        return Ok(None);
    };
    let path = PathBuf::from(&vw);
    let dim = lm_dim.max(8);
    if path.is_dir() {
        let enc = helium_core::vision::VisionEncoder::load_hf_dir(&path, dim)?;
        println!(
            "[moe] loaded vision encoder from HF dir {} (img={}px, patch={}, tokens={}, lm_dim={})",
            path.display(),
            enc.config.image_size,
            enc.config.patch_size,
            enc.config.num_visual_tokens(),
            enc.config.lm_hidden_size
        );
        return Ok(Some(Arc::new(enc)));
    }
    let candidates = [
        helium_core::vision::VisionConfig::gemma4_siglip(dim),
        helium_core::vision::VisionConfig::gemma3_siglip_896(dim),
        {
            let mut c = helium_core::vision::VisionConfig::siglip_so400m_384();
            c.lm_hidden_size = dim;
            c
        },
        {
            let mut c = helium_core::vision::VisionConfig::qwen2_5_vl_tiny();
            c.lm_hidden_size = dim;
            c
        },
        {
            let mut c = helium_core::vision::VisionConfig::tiny_fixture();
            c.lm_hidden_size = dim;
            c
        },
    ];
    let mut last_err = String::new();
    let mut loaded = None;
    for cfg in candidates {
        match helium_core::vision::VisionEncoder::load_safetensors(&path, cfg) {
            Ok(e) => {
                loaded = Some(e);
                break;
            }
            Err(e) => last_err = e,
        }
    }
    let enc = loaded.ok_or_else(|| format!("failed to load vision weights {}: {last_err}", path.display()))?;
    eprintln!(
        "[moe serve] loaded VisionEncoder weights from {} (visual_tokens={}, lm_dim={})",
        path.display(),
        enc.config.num_visual_tokens(),
        enc.config.lm_hidden_size
    );
    Ok(Some(Arc::new(enc)))
}

fn load_deepseek_bundle(
    o: &ModelOpts,
) -> Result<(serve::DeepSeekServeModel, chat::MoeTokenizer, chat::ChatTemplate, Vec<i32>), String> {
    load_deepseek_bundle_with_options(o, Vec::new(), 256)
}

fn load_deepseek_bundle_with_options(
    o: &ModelOpts,
    adapters: Vec<(String, PathBuf)>,
    prefix_cache_mb: usize,
) -> Result<(serve::DeepSeekServeModel, chat::MoeTokenizer, chat::ChatTemplate, Vec<i32>), String> {
    let t0 = Instant::now();
    let tok = chat::MoeTokenizer::load(&o.tokenizer)?;
    let aux = model_aux_dir(&o.model);
    let tdir = if o.tokenizer.is_dir() {
        o.tokenizer.clone()
    } else {
        o.tokenizer.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| aux.clone())
    };
    let mut tmpl = chat::ChatTemplate::from_dir(&tdir)
        .or_else(|_| chat::ChatTemplate::from_dir(&aux))
        .unwrap_or_default();
    let gemma_kind = detect_gemma_kind(&o.model);
    let ds_kind = if gemma_kind.is_none() { detect_deepseek_kind(&o.model) } else { None };
    let kind = gemma_kind
        .clone()
        .or(ds_kind)
        .ok_or_else(|| format!("{} is not a DeepSeek/GLM/Kimi or Gemma checkpoint", o.model.display()))?;
    let is_gemma = gemma_kind.is_some();
    let is_v4 = !is_gemma && matches!(kind.as_str(), "deepseek_v4" | "deepseek_v41");
    if tmpl.source == "builtin qwen3" {
        match kind.as_str() {
            "gemma4" | "gemma4_text" => tmpl = chat::ChatTemplate::gemma4(true),
            "gemma" | "gemma2" | "gemma3" | "gemma3_text" => tmpl = chat::ChatTemplate::gemma(),
            "deepseek_v4" | "deepseek_v41" => tmpl = chat::ChatTemplate::deepseek_v4(),
            "glm4_moe_lite" | "glm_moe_dsa" => tmpl = chat::ChatTemplate::glm(),
            "kimi_k2" => tmpl = chat::ChatTemplate::kimi(false),
            "kimi_k25" => tmpl = chat::ChatTemplate::kimi(true),
            _ => {}
        }
    }
    let use_runner = !o.model.is_dir() || !adapters.is_empty() || o.adapter.is_some() || o.draft_model.is_some() || o.backend == "cuda" || o.devices.len() > 1;
    let model = if !use_runner {
        if is_gemma {
            serve::DeepSeekServeModel::GemmaFp32(helium_moe::gemma::GemmaModel::load_hf_dir(&o.model)?)
        } else if is_v4 {
            serve::DeepSeekServeModel::V4Fp32(helium_moe::deepseek_v4::DeepSeekV4Model::load_hf_dir(&o.model)?)
        } else {
            serve::DeepSeekServeModel::V3Fp32(helium_moe::deepseek::DeepSeekV3Model::load_hf_dir(&o.model)?)
        }
    } else if is_gemma {
        let handle = match o.backend.as_str() {
            "cuda" => spawn_gemma_cuda(o, adapters, prefix_cache_mb)?,
            _ => {
                let nd = o.devices.iter().max().copied().unwrap_or(0) + 1;
                serve::DsQuantHandle::spawn_gemma_with_backend(
                    o.model.clone(),
                    o.adapter.clone(),
                    adapters,
                    o.draft_model.clone(),
                    o.spec_k,
                    prefix_cache_mb,
                    o.devices.clone(),
                    o.split.clone(),
                    o.quant,
                    move || Ok(HostBackend::new(nd)),
                )?
            }
        };
        serve::DeepSeekServeModel::Quant(handle)
    } else if is_v4 {
        let handle = match o.backend.as_str() {
            "cuda" => spawn_v4_cuda(o, adapters, prefix_cache_mb)?,
            _ => {
                let nd = o.devices.iter().max().copied().unwrap_or(0) + 1;
                serve::DsQuantHandle::spawn_v4_with_backend(
                    o.model.clone(),
                    adapters,
                    prefix_cache_mb,
                    o.devices.clone(),
                    o.split.clone(),
                    o.quant,
                    move || Ok(HostBackend::new(nd)),
                )?
            }
        };
        serve::DeepSeekServeModel::Quant(handle)
    } else {
        let handle = match o.backend.as_str() {
            "cuda" => spawn_v3_cuda(o, adapters, prefix_cache_mb)?,
            _ => {
                let nd = o.devices.iter().max().copied().unwrap_or(0) + 1;
                serve::DsQuantHandle::spawn_v3_with_backend(
                    o.model.clone(),
                    adapters,
                    prefix_cache_mb,
                    o.devices.clone(),
                    o.split.clone(),
                    o.quant,
                    move || Ok(HostBackend::new(nd)),
                )?
            }
        };
        serve::DeepSeekServeModel::Quant(handle)
    };

    if tok.vocab_size() > model.vocab_size() {
        return Err(format!(
            "tokenizer has {} tokens but the DeepSeek model vocab is {}",
            tok.vocab_size(),
            model.vocab_size()
        ));
    }
    let mut stops = chat::stop_ids(&tok, Some(&aux), &[]);
    if tdir != aux {
        stops.extend(chat::stop_ids(&tok, Some(&tdir), &[]));
    }
    for s in ["<｜end▁of▁sentence｜>", "</s>", "<|EOT|>", "<end_of_turn>", "<turn|>", "<eos>"] {
        if let Some(id) = tok.token_id(s) {
            if !stops.contains(&id) {
                stops.push(id);
            }
        }
    }
    stops.sort_unstable();
    stops.dedup();
    let family_label = if model.model_type().starts_with("gemma") { "Gemma" } else { "DeepSeek" };
    eprintln!(
        "[moe] loaded {family_label} ({}) {} (vocab {}, KV compression {:.1}x) in {:.2}s | template: {:?} ({}) | stops {:?}",
        model.model_type(),
        o.model.display(),
        model.vocab_size(),
        model.kv_compression_ratio(),
        t0.elapsed().as_secs_f64(),
        tmpl.mode,
        tmpl.source,
        stops
    );
    Ok((model, tok, tmpl, stops))
}

fn cmd_generate_deepseek(a: &Args, o: &ModelOpts) -> Result<(), String> {
    let p = a.get("--prompt").ok_or("missing --prompt")?;
    let (model, tok, tmpl, stops) = load_deepseek_bundle(o)?;
    let rag = load_rag(a)?;
    let ids = render_prompt_ids(a, &tok, &tmpl, &p, None, rag.as_ref())?;
    let prompt_u32: Vec<u32> = ids.iter().map(|&t| t as u32).collect();
    let stops_u32: Vec<u32> = stops.iter().filter_map(|&t| u32::try_from(t).ok()).collect();
    let sampler = sampler_from(a, 0.7)?;
    let n: usize = a.num("--n", 1)?;
    let max_new: usize = a.num("--max-new", 256)?;
    let seed = eng_seed(a);
    let t0 = Instant::now();
    let mut outs: Vec<(Vec<i32>, bool)> = Vec::with_capacity(n);
    let mut agg_spec: Option<helium_moe::gpu::SpeculativeStats> = None;
    for i in 0..n {
        let toks_u32 = model.generate_with_format(&prompt_u32, max_new, &sampler, seed.wrapping_add(i as u64), &stops_u32, &helium_serve::ResponseFormat::Text, &[], |_| {})?;
        if let Some(st) = model.last_spec_stats() {
            let acc = agg_spec.get_or_insert_with(Default::default);
            acc.generated_tokens += st.generated_tokens;
            acc.target_steps += st.target_steps;
            acc.draft_tokens_proposed += st.draft_tokens_proposed;
            acc.draft_tokens_accepted += st.draft_tokens_accepted;
            acc.acceptance_rate = if acc.draft_tokens_proposed > 0 {
                acc.draft_tokens_accepted as f32 / acc.draft_tokens_proposed as f32
            } else {
                0.0
            };
        }
        let toks: Vec<i32> = toks_u32.into_iter().map(|t| t as i32).collect();
        let finished = toks.last().is_some_and(|t| stops.contains(t));
        outs.push((toks, finished));
    }
    let el = t0.elapsed().as_secs_f64();
    let total: usize = outs.iter().map(|(t, _)| t.len()).sum();
    for (i, (toks, finished)) in outs.iter().enumerate() {
        if n > 1 {
            println!("--- sample {i} ({} tokens, {}):", toks.len(), if *finished { "stop" } else { "length" });
        }
        let text = decode_completion_tokens(&tok, &stops, toks);
        let content = if a.has("--raw") {
            text
        } else {
            print_split(tmpl.mode, a.has("--show-think"), &text)
        };
        println!("{content}");
    }
    let tag_label = if model.model_type().starts_with("gemma") { "gemma" } else { "deepseek" };
    if let Some(st) = agg_spec {
        eprintln!(
            "[moe {tag_label}] ({}) prompt {} tokens, generated {total} tokens in {el:.2}s ({:.1} tok/s) | spec-k {} | target_steps {} | accepted {}/{} ({:.1}%)",
            model.model_type(),
            ids.len(),
            total as f64 / el.max(1e-9),
            o.spec_k,
            st.target_steps,
            st.draft_tokens_accepted,
            st.draft_tokens_proposed,
            st.acceptance_rate * 100.0
        );
    } else {
        eprintln!(
            "[moe {tag_label}] ({}) prompt {} tokens, generated {total} tokens in {el:.2}s ({:.1} tok/s) | KV compression {:.1}x",
            model.model_type(),
            ids.len(),
            total as f64 / el.max(1e-9),
            model.kv_compression_ratio(),
        );
    }
    Ok(())
}

fn cmd_chat_deepseek(a: &Args, o: &ModelOpts) -> Result<(), String> {
    let (model, tok, tmpl, stops) = load_deepseek_bundle(o)?;
    let stops_u32: Vec<u32> = stops.iter().filter_map(|&t| u32::try_from(t).ok()).collect();
    let sampler = sampler_from(a, 0.7)?;
    let max_new: usize = a.num("--max-new", 1024)?;
    let mut history: Vec<Msg> = Vec::new();
    let rag = load_rag(a)?;
    println!(
        "[moe chat] DeepSeek ({}) KV compression {:.1}x; template {:?}; thinking {}. /reset clears history, /exit quits.",
        model.model_type(),
        model.kv_compression_ratio(),
        tmpl.mode,
        if a.has("--no-think") { "off" } else { "on" }
    );
    let stdin = std::io::stdin();
    let mut turn = 0u64;
    loop {
        print!("\nuser> ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let line = line.trim_end_matches(['\n', '\r']);
        match line.trim() {
            "" => continue,
            "/exit" | "/quit" => break,
            "/reset" => {
                history.clear();
                println!("(history cleared)");
                continue;
            }
            _ => {}
        }
        let ids = render_prompt_ids(a, &tok, &tmpl, line, Some(&history), rag.as_ref())?;
        let prompt_u32: Vec<u32> = ids.iter().map(|&t| t as u32).collect();
        let t0 = Instant::now();
        let toks_u32 = model.generate_with_format(&prompt_u32, max_new, &sampler, eng_seed(a).wrapping_add(turn), &stops_u32, &helium_serve::ResponseFormat::Text, &[], |_| {})?;
        turn += 1;
        let toks: Vec<i32> = toks_u32.into_iter().map(|t| t as i32).collect();
        let text = decode_completion_tokens(&tok, &stops, &toks);
        print!("assistant> ");
        let content = if a.has("--raw") {
            text
        } else {
            print_split(tmpl.mode, a.has("--show-think"), &text)
        };
        println!("{content}");
        eprintln!("({} tokens, {:.1} tok/s)", toks.len(), toks.len() as f64 / t0.elapsed().as_secs_f64().max(1e-9));
        history.push(Msg::new("user", line));
        history.push(Msg::new("assistant", &content));
    }
    Ok(())
}

fn print_split(eng_mode: ThinkMode, show_think: bool, text: &str) -> String {
    let mut sp = ThinkSplitter::new(eng_mode == ThinkMode::Always, eng_mode != ThinkMode::Off);
    let mut pieces = sp.feed(text);
    pieces.extend(sp.finish());
    let mut content = String::new();
    let mut reasoning = String::new();
    for (r, t) in pieces {
        if r { reasoning.push_str(&t) } else { content.push_str(&t) }
    }
    if show_think && !reasoning.trim().is_empty() {
        println!("<think>\n{}\n</think>", reasoning.trim_matches('\n'));
    }
    content
}

struct GenerateCmd {
    a: Args,
}

impl WithEngine for GenerateCmd {
    type Out = ();
    fn run<B: Backend>(self, mut eng: Engine<B>) -> Result<(), String> {
        let a = &self.a;
        let p = a.get("--prompt").ok_or("missing --prompt")?;
        let rag = load_rag(a)?;
        let ids = prompt_ids(a, &eng, &p, None, rag.as_ref())?;
        let sampler = sampler_from(a, 0.7)?;
        let n: usize = a.num("--n", 1)?;
        let max_new: usize = a.num("--max-new", 256)?;
        let seed = eng_seed(a);
        let t0 = Instant::now();
        let (outs, spec_stats) = if eng.draft.is_some() {
            let mut outs = Vec::with_capacity(n);
            let mut agg = helium_moe::gpu::SpeculativeStats::default();
            for i in 0..n {
                let (o, st) = eng.generate_speculative(&ids, max_new, &sampler, seed.wrapping_add(i as u64))?;
                agg.generated_tokens += st.generated_tokens;
                agg.target_steps += st.target_steps;
                agg.draft_tokens_proposed += st.draft_tokens_proposed;
                agg.draft_tokens_accepted += st.draft_tokens_accepted;
                outs.push(o);
            }
            agg.acceptance_rate = if agg.draft_tokens_proposed > 0 {
                agg.draft_tokens_accepted as f32 / agg.draft_tokens_proposed as f32
            } else {
                0.0
            };
            (outs, Some(agg))
        } else if n > 1 {
            (eng.generate_n(&ids, n, max_new, &sampler, seed)?, None)
        } else {
            (eng.generate(&[ids.clone()], max_new, &sampler, seed)?, None)
        };
        let el = t0.elapsed().as_secs_f64();
        let total: usize = outs.iter().map(|o| o.tokens.len()).sum();
        for (i, o) in outs.iter().enumerate() {
            if n > 1 {
                println!("--- sample {i} ({} tokens, {}):", o.tokens.len(), if o.finished { "stop" } else { "length" });
            }
            let text = eng.decode_completion(&o.tokens);
            let content = if a.has("--raw") { text } else { print_split(eng.tmpl.mode, a.has("--show-think"), &text) };
            println!("{content}");
        }
        if let Some(st) = spec_stats {
            eprintln!(
                "[moe] prompt {} tokens, generated {total} tokens in {el:.2}s ({:.1} tok/s) | spec-k {} | target_steps {} | accepted {}/{} ({:.1}%)",
                ids.len(),
                total as f64 / el.max(1e-9),
                eng.spec_k,
                st.target_steps,
                st.draft_tokens_accepted,
                st.draft_tokens_proposed,
                st.acceptance_rate * 100.0
            );
        } else {
            eprintln!("[moe] prompt {} tokens, generated {total} tokens in {el:.2}s ({:.1} tok/s)", ids.len(), total as f64 / el.max(1e-9));
        }
        Ok(())
    }
}

struct ChatCmd {
    a: Args,
}

impl WithEngine for ChatCmd {
    type Out = ();
    fn run<B: Backend>(self, mut eng: Engine<B>) -> Result<(), String> {
        let a = &self.a;
        let sampler = sampler_from(a, 0.7)?;
        let max_new: usize = a.num("--max-new", 1024)?;
        let mut history: Vec<Msg> = Vec::new();
        let rag = load_rag(a)?;
        println!("[moe chat] template {:?}; thinking {}. /reset clears history, /exit quits.", eng.tmpl.mode, if a.has("--no-think") { "off" } else { "on" });
        let stdin = std::io::stdin();
        let mut turn = 0u64;
        loop {
            print!("\nuser> ");
            let _ = std::io::stdout().flush();
            let mut line = String::new();
            if stdin.lock().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
                break;
            }
            let line = line.trim_end_matches(['\n', '\r']);
            match line.trim() {
                "" => continue,
                "/exit" | "/quit" => break,
                "/reset" => {
                    history.clear();
                    println!("(history cleared)");
                    continue;
                }
                _ => {}
            }
            let ids = prompt_ids(a, &eng, line, Some(&history), rag.as_ref())?;
            let t0 = Instant::now();
            let out = eng.generate(&[ids], max_new, &sampler, eng_seed(a).wrapping_add(turn))?;
            turn += 1;
            let text = eng.decode_completion(&out[0].tokens);
            print!("assistant> ");
            let content = print_split(eng.tmpl.mode, a.has("--show-think"), &text);
            println!("{content}");
            eprintln!("({} tokens, {:.1} tok/s)", out[0].tokens.len(), out[0].tokens.len() as f64 / t0.elapsed().as_secs_f64().max(1e-9));
            history.push(Msg::new("user", line));
            // the Qwen3 template drops reasoning from past assistant turns
            history.push(Msg::new("assistant", &content));
        }
        Ok(())
    }
}

fn cmd_eval(a: &Args) -> Result<(), String> {
    let o = ModelOpts::parse(a)?;
    if is_deepseek_dir(&o.model) || is_gemma_dir(&o.model) {
        return dispatch_deepseek_trainer(&o, DeepSeekEvalCmd { a: a.clone() });
    }
    let ctx: usize = a.num("--ctx", 1024)?;
    dispatch(&o, a.num("--max-batch", a.num("--batch", 4)?)?, a.num("--max-seq", ctx)?, EvalCmd { a: a.clone() })
}

fn cmd_generate(a: &Args) -> Result<(), String> {
    let o = ModelOpts::parse(a)?;
    if is_deepseek_dir(&o.model) || is_gemma_dir(&o.model) {
        return cmd_generate_deepseek(a, &o);
    }
    dispatch(&o, a.num("--max-batch", 1)?, a.num("--max-seq", 1024)?, GenerateCmd { a: a.clone() })
}

fn cmd_chat(a: &Args) -> Result<(), String> {
    let o = ModelOpts::parse(a)?;
    if is_deepseek_dir(&o.model) || is_gemma_dir(&o.model) {
        return cmd_chat_deepseek(a, &o);
    }
    dispatch(&o, a.num("--max-batch", 1)?, a.num("--max-seq", 1024)?, ChatCmd { a: a.clone() })
}

// ------------------------------------------------------------------------------------------------ training commands

struct SftCmd {
    a: Args,
}

impl WithEngine for SftCmd {
    type Out = train::SftReport;
    fn run<B: Backend>(self, mut eng: Engine<B>) -> Result<train::SftReport, String> {
        let a = &self.a;
        let seq = eng.max_seq;
        let rag = load_rag(a)?;
        let sys = a.get("--system");
        let (mut exs, eval) = {
            let mut fo = format_opts(a, &eng, rag.as_ref());
            fo.system = sys.as_deref();
            let (mut exs, skipped) = data::load_sft(&a.path("--data")?, &fo, seq + 1)?;
            println!("[sft] loaded {} examples ({skipped} skipped)", exs.len());
            if let Some(p) = a.get("--dump-examples") {
                data::dump_examples(Path::new(&p), &exs, &eng.tok, 3)?;
                println!("[sft] wrote first rendered examples (targets wrapped in [[T]]...[[/T]]) -> {p}");
            }
            let eval = match a.get("--eval-data") {
                Some(p) => data::load_sft(Path::new(&p), &fo, seq + 1)?.0,
                None => {
                    let frac: f64 = a.num("--eval-frac", 0.0)?;
                    let n_eval = ((exs.len() as f64) * frac).round() as usize;
                    let mut r = algo::SplitMix(eng_seed(a) ^ 0xE7A1);
                    r.shuffle(&mut exs);
                    exs.split_off(exs.len() - n_eval.min(exs.len().saturating_sub(1)))
                }
            };
            (exs, eval)
        };
        if exs.is_empty() {
            return Err("no training examples".into());
        }
        let o = ModelOpts::parse(a)?;
        let batch: usize = a.num("--batch", eng.max_batch)?;
        let accum: usize = a.num("--grad-accum", 1)?;
        let group = a.has("--group-by-length");
        let max_tokens: usize = a.num("--max-batch-tokens", 0)?;
        let mut opt = opt_cfg(a, 1e-4, 0, &o)?;
        if opt.steps == 0 {
            let epochs: f64 = a.num("--epochs", 1.0)?;
            let lens: Vec<usize> = train::rows_of(&exs, seq, a.has("--pack")).iter().map(|r| r.0.len()).collect();
            opt.steps = train::planned_steps(&lens, batch, accum, group, max_tokens, epochs, opt.seed);
        }
        exs.retain(|e| e.n_targets() > 0);
        let c = train::SftCfg {
            opt,
            batch,
            grad_accum: accum,
            seq,
            pack: a.has("--pack"),
            doc_mask: a.has("--pack") && !a.has("--no-doc-mask"),
            eval_every: a.num("--eval-every", 50)?,
            eval_max_batches: a.num("--eval-batches", 0)?,
            group_by_length: group,
            max_batch_tokens: max_tokens,
        };
        train::sft(&mut eng, &c, &exs, &eval)
    }
}

fn cmd_sft(a: &Args) -> Result<(), String> {
    let o = ModelOpts::parse(a)?;
    let r = if is_deepseek_dir(&o.model) || is_gemma_dir(&o.model) {
        dispatch_deepseek_trainer(&o, DeepSeekSftCmd { a: a.clone(), o: o.clone() })?
    } else {
        dispatch(&o, a.num("--max-batch", a.num("--batch", 4)?)?, a.num("--max-seq", a.num("--seq", 2048)?)?, SftCmd { a: a.clone() })?
    };
    if let (Some(f), Some(l)) = (r.losses.first(), r.losses.last()) {
        println!("[sft] done: loss {f:.4} -> {l:.4}");
    }
    Ok(())
}

struct DpoCmd {
    a: Args,
}

impl WithEngine for DpoCmd {
    type Out = train::DpoReport;
    fn run<B: Backend>(self, mut eng: Engine<B>) -> Result<train::DpoReport, String> {
        let a = &self.a;
        let rag = load_rag(a)?;
        let pairs = {
            let mut fo = format_opts(a, &eng, rag.as_ref());
            let sys = a.get("--system");
            fo.system = sys.as_deref();
            data::load_jsonl(&a.path("--data")?, |l| data::encode_dpo_record(&fo, l))?
        };
        let o = ModelOpts::parse(a)?;
        let c = train::DpoCfg {
            opt: opt_cfg(a, 5e-6, 100, &o)?,
            pairs: a.num("--pairs", (eng.max_batch / 2).max(1))?,
            grad_accum: a.num("--grad-accum", 1)?,
            seq: eng.max_seq,
            beta: a.num("--beta", 0.1)?,
            label_smoothing: a.num("--label-smoothing", 0.0)?,
            ref_base: a.get("--ref").as_deref() == Some("base"),
        };
        train::dpo(&mut eng, &c, &pairs)
    }
}

fn cmd_dpo(a: &Args) -> Result<(), String> {
    let o = ModelOpts::parse(a)?;
    let r = if is_deepseek_dir(&o.model) || is_gemma_dir(&o.model) {
        dispatch_deepseek_trainer(&o, DeepSeekDpoCmd { a: a.clone(), o: o.clone() })?
    } else {
        let pairs: usize = a.num("--pairs", 2)?;
        dispatch(&o, a.num("--max-batch", 2 * pairs)?, a.num("--max-seq", a.num("--seq", 2048)?)?, DpoCmd { a: a.clone() })?
    };
    if let (Some(f), Some(l)) = (r.margins.first(), r.margins.last()) {
        println!("[dpo] done: reward margin {f:.4} -> {l:.4}");
    }
    Ok(())
}

pub fn reward_from(a: &Args) -> Result<reward::Reward, String> {
    let spec = if let Some(r) = a.get("--reward-cmd") {
        format!("cmd:{r}")
    } else if let Some(r) = a.get("--reward-regex") {
        format!("regex:{r}")
    } else {
        a.get("--reward").unwrap_or_else(|| "exact".into())
    };
    reward::Reward::parse(&spec, a.num("--reward-timeout", 60.0)?, a.num("--reward-fail", 0.0)?)
}

pub fn grpo_cfg(a: &Args, mo: &ModelOpts) -> Result<train::GrpoCfg, String> {
    let clip: f64 = a.num("--clip", 0.2)?;
    let max_turns: usize = a.num("--max-turns", 1)?.max(1);
    let tool = match a.get("--tool-cmd") {
        Some(cmd) => Some(reward::ToolRunner::parse(&cmd, a.num("--tool-timeout", 30.0)?)?),
        None => None,
    };
    Ok(train::GrpoCfg {
        opt: opt_cfg(a, 1e-5, 100, mo)?,
        prompts_per_step: a.num("--prompts-per-step", 4)?,
        group: a.num("--group", 8)?,
        max_new: a.num("--max-new", 512)?,
        sampler: sampler_from(a, 1.0).map(|mut s| {
            s.top_p = a.num("--top-p", 1.0).unwrap_or(1.0);
            s
        })?,
        ppo_epochs: a.num("--ppo-epochs", 1)?,
        micro: a.num("--micro", 8)?,
        algo: algo::GrpoConfig {
            eps_lo: clip,
            eps_hi: a.num("--clip-high", clip)?,
            beta: a.num("--beta", 0.04)?,
            norm: match a.get("--loss-norm").as_deref() {
                None | Some("seq") => algo::LossNorm::Seq,
                Some("token") => algo::LossNorm::Token,
                Some(x) => return Err(format!("--loss-norm: '{x}' (seq | token)")),
            },
        },
        scale_std: a.get("--adv").as_deref() != Some("mean"),
        reward_jobs: a.num("--reward-jobs", 8)?,
        ref_base: a.get("--ref").as_deref() == Some("base"),
        show_every: a.num("--show-every", 10)?,
        max_turns,
        tool,
        enable_thinking: !a.has("--no-think"),
        raw: a.has("--raw"),
    })
}

struct GrpoCmd {
    a: Args,
}

impl WithEngine for GrpoCmd {
    type Out = train::GrpoReport;
    fn run<B: Backend>(self, mut eng: Engine<B>) -> Result<train::GrpoReport, String> {
        let a = &self.a;
        let rag = load_rag(a)?;
        let prompts = {
            let mut fo = format_opts(a, &eng, rag.as_ref());
            let sys = a.get("--system");
            fo.system = sys.as_deref();
            let think = !a.has("--no-think");
            data::load_jsonl(&a.path("--prompts")?, |l| data::encode_grpo_record(&fo, l, think))?
        };
        let o = ModelOpts::parse(a)?;
        let c = grpo_cfg(a, &o)?;
        let reward = reward_from(a)?;
        let too_long = prompts.iter().filter(|p| p.tokens.len() + c.max_new > eng.max_seq + 1).count();
        if too_long > 0 {
            println!("[grpo] warning: {too_long} prompts + max_new exceed --max-seq {}; their completions are truncated for training", eng.max_seq);
        }
        train::grpo(&mut eng, &c, &prompts, &reward)
    }
}

fn cmd_grpo(a: &Args) -> Result<(), String> {
    let o = ModelOpts::parse(a)?;
    let max_new: usize = a.num("--max-new", 512)?;
    let max_turns: usize = a.num("--max-turns", 1)?.max(1);
    let micro: usize = a.num("--micro", 8)?;
    let max_seq = a.num("--max-seq", a.num("--max-prompt", 1024)? + max_new * max_turns)?;
    let r = if is_deepseek_dir(&o.model) || is_gemma_dir(&o.model) {
        dispatch_deepseek_trainer(&o, DeepSeekGrpoCmd { a: a.clone(), o: o.clone(), max_seq })?
    } else {
        dispatch(&o, a.num("--max-batch", micro)?, max_seq, GrpoCmd { a: a.clone() })?
    };
    if let (Some(f), Some(l)) = (r.mean_rewards.first(), r.mean_rewards.last()) {
        println!("[grpo] done: mean reward {f:.4} -> {l:.4}");
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ DeepSeek training dispatch

fn load_deepseek_tok_tmpl_stops(
    o: &ModelOpts,
) -> Result<(chat::MoeTokenizer, chat::ChatTemplate, Vec<i32>), String> {
    let tok = chat::MoeTokenizer::load(&o.tokenizer)?;
    let aux = model_aux_dir(&o.model);
    let tdir = if o.tokenizer.is_dir() {
        o.tokenizer.clone()
    } else {
        o.tokenizer.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| aux.clone())
    };
    let mut tmpl = chat::ChatTemplate::from_dir(&tdir)
        .or_else(|_| chat::ChatTemplate::from_dir(&aux))
        .unwrap_or_default();
    if tmpl.source == "builtin qwen3" {
        if let Some(kind) = detect_gemma_kind(&o.model).or_else(|| detect_deepseek_kind(&o.model)) {
            match kind.as_str() {
                "gemma4" | "gemma4_text" => tmpl = chat::ChatTemplate::gemma4(true),
                "gemma" | "gemma2" | "gemma3" | "gemma3_text" => tmpl = chat::ChatTemplate::gemma(),
                "deepseek_v4" | "deepseek_v41" => tmpl = chat::ChatTemplate::deepseek_v4(),
                "glm4_moe_lite" | "glm_moe_dsa" => tmpl = chat::ChatTemplate::glm(),
                "kimi_k2" => tmpl = chat::ChatTemplate::kimi(false),
                "kimi_k25" => tmpl = chat::ChatTemplate::kimi(true),
                _ => {}
            }
        }
    }
    let mut stops = chat::stop_ids(&tok, Some(&aux), &[]);
    if tdir != aux {
        stops.extend(chat::stop_ids(&tok, Some(&tdir), &[]));
    }
    for s in ["<｜end▁of▁sentence｜>", "</s>", "<|EOT|>", "<end_of_turn>", "<turn|>", "<eos>"] {
        if let Some(id) = tok.token_id(s) {
            if !stops.contains(&id) {
                stops.push(id);
            }
        }
    }
    stops.sort_unstable();
    stops.dedup();
    Ok((tok, tmpl, stops))
}

fn load_deepseek_trainer<B: Backend>(
    o: &ModelOpts,
    mut make_backend: impl FnMut() -> Result<B, String>,
) -> Result<(train::DeepSeekTrainer<B>, chat::MoeTokenizer, chat::ChatTemplate, Vec<i32>), String> {
    use helium_moe::deepseek_gpu::{
        DeepSeekV3BackendRunner, DeepSeekV3PipeRunner, DeepSeekV4BackendRunner, DeepSeekV4PipeRunner,
    };
    use helium_moe::gemma_gpu::{GemmaBackendRunner, GemmaPipeRunner};
    let (tok, tmpl, stops) = load_deepseek_tok_tmpl_stops(o)?;
    let is_gemma = is_gemma_dir(&o.model);
    let kind = if is_gemma {
        detect_gemma_kind(&o.model).unwrap()
    } else {
        detect_deepseek_kind(&o.model)
            .ok_or_else(|| format!("{} is not a DeepSeek or Gemma checkpoint", o.model.display()))?
    };
    let is_v4 = !is_gemma && matches!(kind.as_str(), "deepseek_v4" | "deepseek_v41");
    let multi = o.devices.len() > 1;
    let r = o.lora.r.max(1);
    let alpha = o.lora.alpha;

    let mut trainer = if multi {
        let mut backends = Vec::with_capacity(o.devices.len());
        for _ in 0..o.devices.len() {
            backends.push(make_backend()?);
        }
        if is_gemma {
            let include_mlp = o.lora.targets.dense_mlp;
            let pipe = if o.model.is_dir() {
                GemmaPipeRunner::from_hf_dir_sharded_with_devices(
                    &o.model,
                    o.quant,
                    backends,
                    &o.devices,
                    o.split.as_deref(),
                    r,
                    alpha,
                    include_mlp,
                    o.seed,
                )?
            } else {
                GemmaPipeRunner::from_hsfq_sharded_with_devices(
                    &o.model,
                    backends,
                    &o.devices,
                    o.split.as_deref(),
                    r,
                    alpha,
                    include_mlp,
                    o.seed,
                )?
            };
            train::DeepSeekTrainer::GemmaPipe(pipe)
        } else if is_v4 {
            let pipe = if o.model.is_dir() {
                DeepSeekV4PipeRunner::from_hf_dir_sharded_with_devices(
                    &o.model,
                    o.quant,
                    backends,
                    &o.devices,
                    o.split.as_deref(),
                    r,
                    alpha,
                    o.seed,
                )?
            } else {
                DeepSeekV4PipeRunner::from_hsfq_sharded_with_devices(
                    &o.model,
                    backends,
                    &o.devices,
                    o.split.as_deref(),
                    r,
                    alpha,
                    o.seed,
                )?
            };
            train::DeepSeekTrainer::V4Pipe(pipe)
        } else {
            let pipe = if o.model.is_dir() {
                DeepSeekV3PipeRunner::from_hf_dir_sharded_with_devices(
                    &o.model,
                    o.quant,
                    backends,
                    &o.devices,
                    o.split.as_deref(),
                    r,
                    alpha,
                    o.seed,
                )?
            } else {
                DeepSeekV3PipeRunner::from_hsfq_sharded_with_devices(
                    &o.model,
                    backends,
                    &o.devices,
                    o.split.as_deref(),
                    r,
                    alpha,
                    o.seed,
                )?
            };
            train::DeepSeekTrainer::V3Pipe(pipe)
        }
    } else {
        let be = make_backend()?;
        if is_gemma {
            let mut runner = if o.model.is_dir() {
                GemmaBackendRunner::load_hf_dir(be, &o.model, o.quant)?
            } else {
                GemmaBackendRunner::load_hsfq(be, &o.model)?
            };
            runner.init_lora(r, alpha, o.lora.targets.dense_mlp, o.seed);
            train::DeepSeekTrainer::GemmaSingle(runner)
        } else if is_v4 {
            let mut runner = if o.model.is_dir() {
                DeepSeekV4BackendRunner::load_hf_dir(be, &o.model, o.quant)?
            } else {
                DeepSeekV4BackendRunner::load_hsfq(be, &o.model)?
            };
            runner.init_lora(r, alpha, o.seed);
            train::DeepSeekTrainer::V4Single(runner)
        } else {
            let mut runner = if o.model.is_dir() {
                DeepSeekV3BackendRunner::load_hf_dir(be, &o.model, o.quant)?
            } else {
                DeepSeekV3BackendRunner::load_hsfq(be, &o.model)?
            };
            runner.init_lora(r, alpha, o.seed);
            train::DeepSeekTrainer::V3Single(runner)
        }
    };

    if let Some(ref p) = o.adapter {
        let file = if p.is_dir() {
            if p.join("adapter_model.safetensors").is_file() {
                p.join("adapter_model.safetensors")
            } else if p.join("lora.safetensors").is_file() {
                p.join("lora.safetensors")
            } else {
                p.join("adapter.safetensors")
            }
        } else {
            p.clone()
        };
        trainer.load_lora(&file)?;
        println!("[moe deepseek] loaded adapter {}", file.display());
    }
    if tok.vocab_size() > trainer.vocab_size() {
        return Err(format!(
            "tokenizer has {} tokens but the DeepSeek model vocab is {}",
            tok.vocab_size(),
            trainer.vocab_size()
        ));
    }
    Ok((trainer, tok, tmpl, stops))
}

trait WithDeepSeekTrainer {
    type Out;
    fn run<B: Backend>(
        self,
        trainer: train::DeepSeekTrainer<B>,
        tok: chat::MoeTokenizer,
        tmpl: chat::ChatTemplate,
        stops: Vec<i32>,
    ) -> Result<Self::Out, String>;
}

fn dispatch_deepseek_trainer<C: WithDeepSeekTrainer>(o: &ModelOpts, c: C) -> Result<C::Out, String> {
    match o.backend.as_str() {
        "cpu" | "host" => {
            let nd = o.devices.iter().max().copied().unwrap_or(0) + 1;
            let (trainer, tok, tmpl, stops) = load_deepseek_trainer(o, || Ok(HostBackend::new(nd)))?;
            c.run(trainer, tok, tmpl, stops)
        }
        "cuda" => dispatch_deepseek_trainer_cuda(o, c),
        b => Err(format!("unknown --backend '{b}' (cpu | cuda)")),
    }
}

#[cfg(feature = "cuda")]
fn spawn_v3_cuda(
    o: &ModelOpts,
    adapters: Vec<(String, PathBuf)>,
    prefix_cache_mb: usize,
) -> Result<serve::DsQuantHandle, String> {
    serve::DsQuantHandle::spawn_v3_with_backend(
        o.model.clone(),
        adapters,
        prefix_cache_mb,
        o.devices.clone(),
        o.split.clone(),
        o.quant,
        helium_moe::gpu::cuda::CudaBackend::new,
    )
}

#[cfg(not(feature = "cuda"))]
fn spawn_v3_cuda(
    _: &ModelOpts,
    _: Vec<(String, PathBuf)>,
    _: usize,
) -> Result<serve::DsQuantHandle, String> {
    Err("this helium binary was built without CUDA; rebuild with `cargo build --release --features cuda` or use --backend cpu".into())
}

#[cfg(feature = "cuda")]
fn spawn_v4_cuda(
    o: &ModelOpts,
    adapters: Vec<(String, PathBuf)>,
    prefix_cache_mb: usize,
) -> Result<serve::DsQuantHandle, String> {
    serve::DsQuantHandle::spawn_v4_with_backend(
        o.model.clone(),
        adapters,
        prefix_cache_mb,
        o.devices.clone(),
        o.split.clone(),
        o.quant,
        helium_moe::gpu::cuda::CudaBackend::new,
    )
}

#[cfg(not(feature = "cuda"))]
fn spawn_v4_cuda(
    _: &ModelOpts,
    _: Vec<(String, PathBuf)>,
    _: usize,
) -> Result<serve::DsQuantHandle, String> {
    Err("this helium binary was built without CUDA; rebuild with `cargo build --release --features cuda` or use --backend cpu".into())
}

#[cfg(feature = "cuda")]
fn spawn_gemma_cuda(
    o: &ModelOpts,
    adapters: Vec<(String, PathBuf)>,
    prefix_cache_mb: usize,
) -> Result<serve::DsQuantHandle, String> {
    serve::DsQuantHandle::spawn_gemma_with_backend(
        o.model.clone(),
        o.adapter.clone(),
        adapters,
        o.draft_model.clone(),
        o.spec_k,
        prefix_cache_mb,
        o.devices.clone(),
        o.split.clone(),
        o.quant,
        helium_moe::gpu::cuda::CudaBackend::new,
    )
}

#[cfg(not(feature = "cuda"))]
fn spawn_gemma_cuda(
    _: &ModelOpts,
    _: Vec<(String, PathBuf)>,
    _: usize,
) -> Result<serve::DsQuantHandle, String> {
    Err("this helium binary was built without CUDA; rebuild with `cargo build --release --features cuda` or use --backend cpu".into())
}

#[cfg(feature = "cuda")]
fn dispatch_deepseek_trainer_cuda<C: WithDeepSeekTrainer>(o: &ModelOpts, c: C) -> Result<C::Out, String> {
    let (trainer, tok, tmpl, stops) = load_deepseek_trainer(o, helium_moe::gpu::cuda::CudaBackend::new)?;
    c.run(trainer, tok, tmpl, stops)
}

#[cfg(not(feature = "cuda"))]
fn dispatch_deepseek_trainer_cuda<C: WithDeepSeekTrainer>(_: &ModelOpts, _: C) -> Result<C::Out, String> {
    Err("this helium binary was built without CUDA; rebuild with `cargo build --release --features cuda` or use --backend cpu".into())
}

fn format_opts_raw<'a>(
    a: &'a Args,
    tok: &'a chat::MoeTokenizer,
    tmpl: &'a chat::ChatTemplate,
    rag: Option<&'a RagIndex>,
    system: Option<&'a str>,
) -> FormatOpts<'a> {
    FormatOpts {
        tok,
        tmpl,
        train_all_assistant: a.get("--train-on").as_deref() != Some("last"),
        raw: a.has("--raw"),
        enable_thinking: !a.has("--no-think"),
        rag,
        rag_top_k: a.num("--rag-top-k", 3).unwrap_or(3),
        rag_max_chars: a.num("--rag-max-chars", 1500).unwrap_or(1500),
        rag_min_score: a.num("--rag-min-score", 0.0f32).unwrap_or(0.0),
        rag_prob: a.num("--rag-prob", 1.0f64).unwrap_or(1.0).clamp(0.0, 1.0),
        rag_seed: eng_seed(a),
        system,
    }
}

struct DeepSeekEvalCmd {
    a: Args,
}

impl WithDeepSeekTrainer for DeepSeekEvalCmd {
    type Out = ();
    fn run<B: Backend>(
        self,
        mut trainer: train::DeepSeekTrainer<B>,
        tok: chat::MoeTokenizer,
        tmpl: chat::ChatTemplate,
        stops: Vec<i32>,
    ) -> Result<(), String> {
        let a = &self.a;
        let ctx: usize = a.num("--ctx", 1024)?;
        if let Some(t) = a.get("--text") {
            let text = std::fs::read_to_string(&t).map_err(|e| format!("{t}: {e}"))?;
            let ids = tok.encode(&text);
            let max_w: usize = a.num("--max-windows", 0)?;
            let mut nll = 0.0f64;
            let mut n_tok = 0usize;
            let mut w = 0usize;
            let t1 = Instant::now();
            let mut pos = 0usize;
            while pos + 1 < ids.len() {
                if max_w > 0 && w >= max_w {
                    break;
                }
                let end = (pos + ctx + 1).min(ids.len());
                let inp: Vec<u32> = ids[pos..end - 1].iter().map(|&x| x as u32).collect();
                let tgt: Vec<i32> = ids[pos + 1..end].to_vec();
                let lp = trainer.forward_logprobs(&inp, &tgt)?;
                for &l in &lp {
                    nll -= l as f64;
                    n_tok += 1;
                }
                w += 1;
                pos = end - 1;
            }
            let el = t1.elapsed().as_secs_f64();
            println!(
                "[eval] perplexity {:.4} (nll/token {:.4}) over {n_tok} tokens in {w} windows of {ctx} | {:.1}s, {:.0} tok/s",
                algo::perplexity(nll, n_tok),
                nll / n_tok.max(1) as f64,
                el,
                n_tok as f64 / el.max(1e-9)
            );
        }
        if let Some(d) = a.get("--data") {
            let rag = load_rag(a)?;
            let fo = format_opts_raw(a, &tok, &tmpl, rag.as_ref(), None);
            let (exs, skipped) = data::load_sft(Path::new(&d), &fo, ctx)?;
            let rows = train::rows_of(&exs, ctx, false);
            let mut nll = 0.0f64;
            let mut n_tok = 0usize;
            for (inp, tgt) in &rows {
                let lp = trainer.forward_logprobs(inp, tgt)?;
                for (&l, &t) in lp.iter().zip(tgt.iter()) {
                    if t != -100 && t >= 0 {
                        nll -= l as f64;
                        n_tok += 1;
                    }
                }
            }
            let l = if n_tok > 0 { nll / n_tok as f64 } else { f64::NAN };
            println!("[eval] {d}: {} examples ({skipped} skipped), assistant-token loss {l:.4}, ppl {:.3}", exs.len(), l.exp());
        }
        if let Some(p) = a.get("--prompt") {
            let sampler = sampler_from(a, 0.0)?;
            let rag = load_rag(a)?;
            let ids = render_prompt_ids(a, &tok, &tmpl, &p, None, rag.as_ref())?;
            let prompt_u32: Vec<u32> = ids.iter().map(|&t| t as u32).collect();
            let stops_u32: Vec<u32> = stops.iter().filter_map(|&t| u32::try_from(t).ok()).collect();
            let t0 = Instant::now();
            let out_u32 = trainer.generate_with_sampler(&prompt_u32, a.num("--max-new", 64)?, &sampler, eng_seed(a), &stops_u32)?;
            let out_i32: Vec<i32> = out_u32.into_iter().map(|t| t as i32).collect();
            let el = t0.elapsed().as_secs_f64();
            println!(
                "[eval] prompt: {p:?}\n[eval] completion ({} tokens, {:.1} tok/s): {}",
                out_i32.len(),
                out_i32.len() as f64 / el.max(1e-9),
                decode_completion_tokens(&tok, &stops, &out_i32)
            );
        }
        Ok(())
    }
}

struct DeepSeekSftCmd {
    a: Args,
    o: ModelOpts,
}

impl WithDeepSeekTrainer for DeepSeekSftCmd {
    type Out = train::SftReport;
    fn run<B: Backend>(
        self,
        mut trainer: train::DeepSeekTrainer<B>,
        tok: chat::MoeTokenizer,
        tmpl: chat::ChatTemplate,
        _stops: Vec<i32>,
    ) -> Result<train::SftReport, String> {
        let a = &self.a;
        let seq: usize = a.num("--max-seq", a.num("--seq", 2048)?)?;
        let rag = load_rag(a)?;
        let sys = a.get("--system");
        let fo = format_opts_raw(a, &tok, &tmpl, rag.as_ref(), sys.as_deref());
        let (mut exs, skipped) = data::load_sft(&a.path("--data")?, &fo, seq + 1)?;
        println!("[sft deepseek] loaded {} examples ({skipped} skipped)", exs.len());
        let eval = match a.get("--eval-data") {
            Some(p) => data::load_sft(Path::new(&p), &fo, seq + 1)?.0,
            None => {
                let frac: f64 = a.num("--eval-frac", 0.0)?;
                let n_eval = ((exs.len() as f64) * frac).round() as usize;
                let mut r = algo::SplitMix(eng_seed(a) ^ 0xE7A1);
                r.shuffle(&mut exs);
                exs.split_off(exs.len() - n_eval.min(exs.len().saturating_sub(1)))
            }
        };
        if exs.is_empty() {
            return Err("no training examples".into());
        }
        let batch: usize = a.num("--batch", 4)?;
        let accum: usize = a.num("--grad-accum", 1)?;
        let mut opt = opt_cfg(a, 1e-4, 0, &self.o)?;
        if opt.steps == 0 {
            let epochs: f64 = a.num("--epochs", 1.0)?;
            let rows = train::rows_of(&exs, seq, a.has("--pack")).len();
            opt.steps = ((rows as f64 * epochs) / (batch * accum) as f64).ceil().max(1.0) as usize;
        }
        exs.retain(|e| e.n_targets() > 0);
        let c = train::SftCfg {
            opt,
            batch,
            grad_accum: accum,
            seq,
            pack: a.has("--pack"),
            doc_mask: a.has("--pack") && !a.has("--no-doc-mask"),
            eval_every: a.num("--eval-every", 50)?,
            eval_max_batches: a.num("--eval-batches", 0)?,
            group_by_length: false, // DeepSeek path batches its own rows
            max_batch_tokens: 0,
        };
        train::sft_deepseek(&mut trainer, &c, &exs, &eval)
    }
}

struct DeepSeekDpoCmd {
    a: Args,
    o: ModelOpts,
}

impl WithDeepSeekTrainer for DeepSeekDpoCmd {
    type Out = train::DpoReport;
    fn run<B: Backend>(
        self,
        mut trainer: train::DeepSeekTrainer<B>,
        tok: chat::MoeTokenizer,
        tmpl: chat::ChatTemplate,
        _stops: Vec<i32>,
    ) -> Result<train::DpoReport, String> {
        let a = &self.a;
        let seq: usize = a.num("--max-seq", a.num("--seq", 2048)?)?;
        let rag = load_rag(a)?;
        let sys = a.get("--system");
        let fo = format_opts_raw(a, &tok, &tmpl, rag.as_ref(), sys.as_deref());
        let pairs = data::load_jsonl(&a.path("--data")?, |l| data::encode_dpo_record(&fo, l))?;
        let c = train::DpoCfg {
            opt: opt_cfg(a, 5e-6, 100, &self.o)?,
            pairs: a.num("--pairs", 2)?,
            grad_accum: a.num("--grad-accum", 1)?,
            seq,
            beta: a.num("--beta", 0.1)?,
            label_smoothing: a.num("--label-smoothing", 0.0)?,
            ref_base: a.get("--ref").as_deref() == Some("base"),
        };
        train::dpo_deepseek(&mut trainer, &c, &pairs)
    }
}

struct DeepSeekGrpoCmd {
    a: Args,
    o: ModelOpts,
    max_seq: usize,
}

impl WithDeepSeekTrainer for DeepSeekGrpoCmd {
    type Out = train::GrpoReport;
    fn run<B: Backend>(
        self,
        mut trainer: train::DeepSeekTrainer<B>,
        tok: chat::MoeTokenizer,
        tmpl: chat::ChatTemplate,
        stops: Vec<i32>,
    ) -> Result<train::GrpoReport, String> {
        let a = &self.a;
        let rag = load_rag(a)?;
        let sys = a.get("--system");
        let fo = format_opts_raw(a, &tok, &tmpl, rag.as_ref(), sys.as_deref());
        let think = !a.has("--no-think");
        let prompts = data::load_jsonl(&a.path("--prompts")?, |l| data::encode_grpo_record(&fo, l, think))?;
        let c = grpo_cfg(a, &self.o)?;
        let reward = reward_from(a)?;
        train::grpo_deepseek(&mut trainer, &tok, &tmpl, &stops, &c, &prompts, &reward, self.max_seq)
    }
}

// ------------------------------------------------------------------------------------------------ serve

/// Parse repeatable and/or comma-separated `--adapters name=path[,name2=path2]` specifications.
pub fn parse_adapters(a: &Args) -> Result<Vec<(String, PathBuf)>, String> {
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    for raw in a.get_all("--adapters") {
        for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (name, path) = item
                .split_once('=')
                .ok_or_else(|| format!("--adapters: expected name=path, got '{item}'"))?;
            let name = name.trim();
            let path = path.trim();
            if name.is_empty() || path.is_empty() {
                return Err(format!("--adapters: empty name or path in '{item}'"));
            }
            if name == "base" {
                return Err("--adapters: 'base' is reserved for the frozen base model".into());
            }
            if out.iter().any(|(n, _)| n == name) {
                return Err(format!("--adapters: duplicate adapter name '{name}'"));
            }
            out.push((name.to_string(), PathBuf::from(path)));
        }
    }
    Ok(out)
}

struct ServeWorker {
    stream_chunk: usize,
    prefix_cache_mb: usize,
    prefix_stats: Arc<serve::PrefixCacheCounters>,
    adapters: Vec<(String, PathBuf)>,
    has_default_adapter: bool,
    jobs: std::sync::mpsc::Receiver<serve::Job>,
    ready: std::sync::mpsc::Sender<Result<(chat::MoeTokenizer, chat::ChatTemplate, Vec<i32>, Vec<String>), String>>,
}

impl WithEngine for ServeWorker {
    type Out = ();
    fn run<B: Backend>(self, mut eng: Engine<B>) -> Result<(), String> {
        eng.model.set_prefix_cache_mb(self.prefix_cache_mb);
        for (name, path) in &self.adapters {
            let id = eng.model.register_lora_adapter(name, path)?;
            println!("[moe serve] registered LoRA adapter '{name}' (id={id}) from {}", path.display());
        }
        if !self.adapters.is_empty() && !self.has_default_adapter {
            eng.model.select_lora_adapter(None)?;
        }
        let registered = eng.model.registered_adapters();
        let _ = self.ready.send(Ok((eng.tok.clone(), eng.tmpl.clone(), eng.stops.clone(), registered)));
        serve::worker_loop_with_options(&mut eng, self.jobs, self.stream_chunk, Some(&self.prefix_stats), self.has_default_adapter);
        Ok(())
    }
}

/// Start the model worker thread and build the HTTP-side engine handle.
pub fn start_serve_engine(a: &Args) -> Result<(Arc<serve::MoeChat>, std::thread::JoinHandle<()>), String> {
    let mut o = ModelOpts::parse(a)?;
    let adapters = parse_adapters(a)?;
    let has_default_adapter = o.adapter.is_some();
    if !adapters.is_empty() && o.adapter.is_none() && !a.has("--lora-r") && !a.has("--lora-targets") {
        let cfg = o.config()?;
        let first_path = &adapters[0].1;
        let first_set = if first_path.is_dir() {
            helium_moe::LoraSet::import_peft(first_path, &cfg)?
        } else {
            helium_moe::LoraSet::load(first_path, &cfg)?.0
        };
        o.lora = first_set.config;
    }
    let (jtx, jrx) = std::sync::mpsc::channel();
    let (rtx, rrx) = std::sync::mpsc::channel();
    let stream_chunk: usize = a.num("--stream-chunk", 16)?;
    let prefix_cache_mb: usize = if a.has("--no-prefix-cache") { 0 } else { a.num("--prefix-cache-mb", 256)? };
    let prefix_stats = Arc::new(serve::PrefixCacheCounters::default());
    let mb: usize = a.num("--max-batch", 1)?;
    let ms: usize = a.num("--max-seq", 1024)?;
    let o2 = o.clone();
    let worker_stats = Arc::clone(&prefix_stats);
    let h = std::thread::spawn(move || {
        let ready = rtx.clone();
        if let Err(e) = dispatch(
            &o2,
            mb,
            ms,
            ServeWorker {
                stream_chunk,
                prefix_cache_mb,
                prefix_stats: worker_stats,
                adapters,
                has_default_adapter,
                jobs: jrx,
                ready: rtx,
            },
        ) {
            let _ = ready.send(Err(e.clone()));
            eprintln!("[moe serve] worker error: {e}");
        }
    });
    let (tok, tmpl, stops, registered_adapters) = rrx.recv().map_err(|_| "model worker exited during load")??;
    let cfg = o.config()?;
    let vision = load_moe_vision_encoder(a, cfg.hidden_size)?;
    let rag_min_score: f32 = match a.get("--rag-min-score") {
        Some(v) => v.parse().map_err(|e| format!("--rag-min-score '{v}': {e}"))?,
        None => std::env::var("HSF_RAG_MIN_SCORE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
    };
    let engine = serve::MoeChat {
        tx: std::sync::Mutex::new(jtx),
        tok,
        tmpl,
        stops,
        model_id: a.get("--model-id").unwrap_or_else(|| o.base_model_name()),
        adapters: registered_adapters,
        backend: o.backend.clone(),
        max_ctx: a.num("--max-ctx", cfg.max_position_embeddings.min(32768))?,
        hidden_size: cfg.hidden_size,
        default_think: !a.has("--no-think"),
        rag: load_rag(a)?,
        rag_top_k: a.num("--rag-top-k", 3)?,
        rag_max_chars: a.num("--rag-max-chars", 1500)?,
        rag_min_score,
        default_repetition_penalty: a.num("--repetition-penalty", 1.0f32)?.clamp(0.5, 2.0),
        system: a.get("--system"),
        vision,
        prefix_stats,
    };
    Ok((Arc::new(engine), h))
}

/// Load a DeepSeek-V2 / V3 / V4 model (HF dir or `.hsfq`) and build the HTTP-side engine handle.
pub fn start_deepseek_serve_engine(a: &Args) -> Result<Arc<serve::DeepSeekChat>, String> {
    let o = ModelOpts::parse(a)?;
    let adapters = parse_adapters(a)?;
    let prefix_cache_mb: usize = if a.has("--no-prefix-cache") { 0 } else { a.num("--prefix-cache-mb", 256)? };
    let (model, tok, tmpl, stops) = load_deepseek_bundle_with_options(&o, adapters, prefix_cache_mb)?;
    let max_ctx = a.num("--max-ctx", model.max_position_embeddings().min(32768))?;
    let registered_adapters = model.registered_adapters();
    let vision = load_moe_vision_encoder(a, model.hidden_size())?;
    let rag_min_score: f32 = match a.get("--rag-min-score") {
        Some(v) => v.parse().map_err(|e| format!("--rag-min-score '{v}': {e}"))?,
        None => std::env::var("HSF_RAG_MIN_SCORE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
    };
    let engine = serve::DeepSeekChat {
        model,
        tok,
        tmpl,
        stops,
        model_id: a.get("--model-id").unwrap_or_else(|| o.base_model_name()),
        adapters: registered_adapters,
        backend: o.backend.clone(),
        max_ctx,
        default_think: !a.has("--no-think"),
        rag: load_rag(a)?,
        rag_top_k: a.num("--rag-top-k", 3)?,
        rag_max_chars: a.num("--rag-max-chars", 1500)?,
        rag_min_score,
        default_repetition_penalty: a.num("--repetition-penalty", 1.0f32)?.clamp(0.5, 2.0),
        system: a.get("--system"),
        vision,
    };
    Ok(Arc::new(engine))
}

fn cmd_serve(a: &Args) -> Result<(), String> {
    let o = ModelOpts::parse(a)?;
    let dialect_override = match a.get("--chat-template") {
        Some(ct) => helium_serve::ModelDialect::from_str(&ct)?,
        None => None,
    };
    helium_serve::set_serve_dialect(dialect_override);
    if let Some(d) = dialect_override {
        println!("[moe serve] chat_template={}", d.as_str());
    }
    let addr = format!("{}:{}", a.get("--host").unwrap_or_else(|| "127.0.0.1".into()), a.num("--port", 8080u16)?);
    if is_deepseek_dir(&o.model) || is_gemma_dir(&o.model) {
        let engine = start_deepseek_serve_engine(a)?;
        return serve::serve_deepseek_engine(&addr, engine);
    }
    let (engine, _h) = start_serve_engine(a)?;
    serve::serve_moe_engine(&addr, engine)
}
