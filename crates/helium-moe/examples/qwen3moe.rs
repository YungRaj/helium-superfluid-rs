//! Qwen3-MoE utility (CPU reference path).
//!
//! ```text
//! cargo run --release -p helium-moe --example qwen3moe -- tiny <out_dir> [variant 0|1] [shards]
//! cargo run --release -p helium-moe --example qwen3moe -- convert <hf_dir> <out.hsfq> [nf4|bf16|f32]
//! cargo run --release -p helium-moe --example qwen3moe -- eval <hf_dir|model.hsfq> [--tokenizer <dir|tokenizer.json>]
//!        [--format nf4|bf16|f32] [--text <file>] [--ctx 256] [--max-windows 4] [--prompt "..."] [--max-new 32]
//!        [--adapter <helium.safetensors | peft_dir>]
//! ```
//! `eval` reports perplexity over `--text` (non-overlapping windows) and greedy-decodes `--prompt` — the
//! real-weight sanity check intended for a GPU pod / large-RAM box with an actual Qwen3-MoE checkpoint.

use helium_moe::fixture::{tiny_config_json, write_tiny_checkpoint, TinyCheckpointOpts};
use helium_moe::*;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn arg_val(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1).cloned())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("tiny") => {
            let dir = PathBuf::from(args.get(1).ok_or("tiny: missing out_dir")?);
            let variant = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
            let shards = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);
            write_tiny_checkpoint(&dir, &tiny_config_json(variant), &TinyCheckpointOpts { shards, ..Default::default() })?;
            println!("wrote tiny Qwen3-MoE (variant {variant}, {shards} shards) to {}", dir.display());
        }
        Some("convert") => {
            let src = PathBuf::from(args.get(1).ok_or("convert: missing hf_dir")?);
            let out = PathBuf::from(args.get(2).ok_or("convert: missing out.hsfq")?);
            let fmt = LinearFormat::parse(args.get(3).map(|s| s.as_str()).unwrap_or("nf4"))?;
            let t = Instant::now();
            let n = convert_hf_to_hsfq(&src, &out, fmt)?;
            println!("wrote {} ({:.2} GB) in {:.1}s", out.display(), n as f64 / 1e9, t.elapsed().as_secs_f64());
        }
        Some("eval") => eval(&args)?,
        _ => return Err("usage: qwen3moe tiny|convert|eval ... (see source header)".into()),
    }
    Ok(())
}

fn load(path: &Path, fmt: LinearFormat) -> Result<Qwen3MoeWeights, String> {
    if path.is_dir() {
        Qwen3MoeWeights::load_hf_dir(path, fmt)
    } else {
        Qwen3MoeWeights::load_hsfq(path)
    }
}

fn eval(args: &[String]) -> Result<(), String> {
    let model_path = PathBuf::from(args.get(1).ok_or("eval: missing model path")?);
    let fmt = LinearFormat::parse(&arg_val(args, "--format").unwrap_or_else(|| "nf4".into()))?;
    let t0 = Instant::now();
    let w = load(&model_path, fmt)?;
    eprintln!("loaded {} layers, {:.2} GB resident, in {:.1}s", w.layers.len(), w.nbytes() as f64 / 1e9, t0.elapsed().as_secs_f64());
    let lora = match arg_val(args, "--adapter") {
        Some(p) => {
            let p = PathBuf::from(p);
            Some(if p.is_dir() { LoraSet::import_peft(&p, &w.config)? } else { LoraSet::load(&p, &w.config)?.0 })
        }
        None => None,
    };
    let m = Qwen3MoeModel::new(&w, lora.as_ref());
    let tok_path = arg_val(args, "--tokenizer").map(PathBuf::from).unwrap_or_else(|| {
        if model_path.is_dir() { model_path.clone() } else { model_path.parent().unwrap_or(Path::new(".")).to_path_buf() }
    });
    let tok = helium_tokenizer::Tokenizer::load_auto(&tok_path).ok();
    if let Some(text_path) = arg_val(args, "--text") {
        let tok = tok.as_ref().ok_or("--text needs a tokenizer (--tokenizer)")?;
        let text = std::fs::read_to_string(&text_path).map_err(|e| e.to_string())?;
        let ids: Vec<u32> = tok.encode(&text).into_iter().map(|x| x as u32).collect();
        let ctx: usize = arg_val(args, "--ctx").and_then(|s| s.parse().ok()).unwrap_or(256);
        let maxw: usize = arg_val(args, "--max-windows").and_then(|s| s.parse().ok()).unwrap_or(4);
        let (mut nll, mut cnt) = (0.0f64, 0usize);
        for (wi, win) in ids.chunks(ctx).filter(|c| c.len() > 1).take(maxw).enumerate() {
            let t = win.len();
            let mut tg = vec![-100i32; t];
            for i in 0..t - 1 {
                tg[i] = win[i + 1] as i32;
            }
            let tw = Instant::now();
            let l = m.lm_loss(win, &tg, 1, t)? as f64;
            nll += l * (t - 1) as f64;
            cnt += t - 1;
            eprintln!("window {wi}: {t} tokens, loss {l:.4} ({:.1}s)", tw.elapsed().as_secs_f64());
        }
        println!("perplexity = {:.3} over {cnt} tokens", (nll / cnt.max(1) as f64).exp());
    }
    if let Some(prompt) = arg_val(args, "--prompt") {
        let tok = tok.as_ref().ok_or("--prompt needs a tokenizer (--tokenizer)")?;
        let max_new: usize = arg_val(args, "--max-new").and_then(|s| s.parse().ok()).unwrap_or(32);
        let ids: Vec<u32> = tok.encode(&prompt).into_iter().map(|x| x as u32).collect();
        let greedy = helium_core::SamplerConfig { temperature: 0.0, ..Default::default() };
        let tg = Instant::now();
        let out = m.generate(&ids, max_new, &greedy, 0, &w.config.eos_token_ids)?;
        let dec: Vec<i32> = out.iter().map(|&x| x as i32).collect();
        println!("{prompt}{}", tok.decode(&dec));
        eprintln!("{} tokens in {:.1}s", out.len(), tg.elapsed().as_secs_f64());
    }
    Ok(())
}
