//! End-to-end tests of the `helium moe` commands on the CPU host emulation of the GPU runtime, using the
//! tiny GPU-shaped fixture model (`helium_moe::gpu::selftest::gpu_tiny_config_json`) and the tiny byte-level
//! fixture tokenizer.

use super::algo::{GrpoConfig, LossNorm};
use super::data::{self, FormatOpts};
use super::engine::{Engine, ModelOpts};
use super::reward::Reward;
use super::train::{self, OptCfg};
use super::{dispatch, start_serve_engine, write_fixture, Args, WithEngine};
use helium_core::json::{parse_json, JsonValue};
use helium_core::SamplerConfig;
use helium_moe::gpu::{Backend, HostBackend, Input};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::OnceLock;

fn fixture_dir() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let d = std::env::temp_dir().join(format!("helium_moe_cli_fixture_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        write_fixture(&d, 0, 11).unwrap();
        d
    })
    .clone()
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("helium_moe_cli_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn args(extra: &[&str]) -> Args {
    let mut v: Vec<String> = vec!["--backend".into(), "cpu".into(), "--model".into(), fixture_dir().display().to_string(), "--lora-r".into(), "8".into(), "--seed".into(), "5".into()];
    v.extend(extra.iter().map(|s| s.to_string()));
    Args(v)
}

fn engine(extra: &[&str], mb: usize, ms: usize) -> Engine<HostBackend> {
    let o = ModelOpts::parse(&args(extra)).unwrap();
    Engine::load(HostBackend::new(1), &o, mb, ms).unwrap()
}

fn opt(steps: usize, lr: f32, out: Option<PathBuf>) -> OptCfg {
    OptCfg { steps, lr, min_lr: lr, warmup: 0, out_dir: out, log_every: 5, ..Default::default() }
}

fn fo<'a>(eng: &'a Engine<HostBackend>) -> FormatOpts<'a> {
    FormatOpts { tok: &eng.tok, tmpl: &eng.tmpl, train_all_assistant: true, raw: false, rag: None, rag_top_k: 3, rag_max_chars: 1000, system: None }
}

#[test]
fn eval_generate_and_hsfq_consistency() {
    let mut eng = engine(&[], 2, 64);
    // perplexity of text under a random model is finite and roughly vocab-sized
    let ids = eng.tok.encode("the quick brown fox jumps over the lazy dog. ".repeat(4).as_str());
    let (nll, n, w) = eng.stream_nll(&ids, 32, 0, 2).unwrap();
    let ppl = super::algo::perplexity(nll, n);
    assert!(n > 0 && w > 0 && ppl.is_finite() && ppl > 10.0 && ppl < 5000.0, "ppl {ppl}");
    // greedy generation is deterministic and respects max_new
    let p = eng.tok.encode(&eng.tmpl.prompt(&[super::chat::Msg::new("user", "hi")], false));
    let g = SamplerConfig { temperature: 0.0, ..Default::default() };
    let a = eng.generate(&[p.clone()], 6, &g, 1).unwrap();
    let b = eng.generate(&[p.clone()], 6, &g, 99).unwrap();
    assert_eq!(a[0].tokens, b[0].tokens);
    assert!(!a[0].tokens.is_empty() && a[0].tokens.len() <= 6);
    // .hsfq conversion gives the same model
    let d = tmp("hsfq");
    let hsfq = d.join("m.hsfq");
    super::cmd_moe(&["convert".into(), "--model".into(), fixture_dir().display().to_string(), "--out".into(), hsfq.display().to_string()]).unwrap();
    assert!(d.join("tokenizer.json").is_file(), "convert copies the tokenizer next to the .hsfq");
    let o = ModelOpts::parse(&Args(vec!["--backend".into(), "cpu".into(), "--model".into(), hsfq.display().to_string(), "--lora-r".into(), "8".into(), "--seed".into(), "5".into()])).unwrap();
    let mut e2 = Engine::load(HostBackend::new(1), &o, 2, 64).unwrap();
    let (nll2, n2, _) = e2.stream_nll(&ids, 32, 0, 2).unwrap();
    assert_eq!(n, n2);
    assert!((nll - nll2).abs() < 1e-3 * nll.abs(), "{nll} vs {nll2}");
    // plan works without a GPU
    super::cmd_moe(&["plan".into(), "--model".into(), "30b".into(), "--seq".into(), "2048".into(), "--devices".into(), "0,1".into()]).unwrap();
}

#[test]
fn sft_loss_decreases_and_resumes() {
    let out = tmp("sft");
    let mut eng = engine(&[], 4, 48);
    let data_path = out.join("train.jsonl");
    let mut f = std::fs::File::create(&data_path).unwrap();
    let pairs = [("one", "1"), ("two", "2"), ("three", "3"), ("four", "4"), ("five", "5"), ("six", "6"), ("seven", "7"), ("eight", "8")];
    for (q, a) in pairs {
        writeln!(f, r#"{{"messages":[{{"role":"user","content":"{q}"}},{{"role":"assistant","content":"{a}"}}]}}"#).unwrap();
    }
    writeln!(f, r#"{{"text":"plain text example"}}"#).unwrap();
    drop(f);
    let (exs, skipped) = data::load_sft(&data_path, &fo(&eng), 48).unwrap();
    assert_eq!((exs.len(), skipped), (9, 0));
    let c = train::SftCfg { opt: opt(16, 1e-2, Some(out.clone())), batch: 3, grad_accum: 2, seq: 48, pack: false, eval_every: 8, eval_max_batches: 0 };
    let rep = train::sft(&mut eng, &c, &exs, &exs[..4]).unwrap();
    let first = rep.losses[0];
    let last3 = rep.losses[rep.losses.len() - 3..].iter().sum::<f32>() / 3.0;
    assert!(last3 < 0.6 * first, "sft loss did not decrease enough: {first} -> {last3} ({:?})", rep.losses);
    assert_eq!(rep.evals.len(), 2);
    assert!(rep.evals[1].1 < rep.evals[0].1 + 1e-9);
    assert!(out.join("adapter.safetensors").is_file() && out.join("peft/adapter_model.safetensors").is_file() && out.join("peft/adapter_config.json").is_file());
    assert!(std::fs::read_to_string(out.join("metrics.jsonl")).unwrap().contains("\"eval_loss\""));
    let rows = train::rows_of(&exs[..4], 48, false);
    let l_trained = train::eval_rows(&mut eng, &rows, 4, 0).unwrap();
    assert!((l_trained - rep.evals[1].1).abs() < 1e-5);
    // resume: fresh engines with --adapter (Helium file / PEFT export) reproduce the trained eval loss
    let mut eng2 = engine(&["--adapter", &out.join("adapter.safetensors").display().to_string()], 4, 48);
    let l_resumed = train::eval_rows(&mut eng2, &rows, 4, 0).unwrap();
    let mut eng3 = engine(&["--adapter", &out.join("peft").display().to_string()], 4, 48);
    let l_peft = train::eval_rows(&mut eng3, &rows, 4, 0).unwrap();
    assert!((l_resumed - l_trained).abs() < 1e-4, "resumed {l_resumed} vs trained {l_trained}");
    assert!((l_resumed - l_peft).abs() < 1e-4, "helium adapter {l_resumed} vs PEFT export {l_peft}");
    assert_eq!(eng2.model.adam_step_count(), 16, "optimizer state restored");
    // packing mode trains too
    let cp = train::SftCfg { pack: true, opt: opt(2, 1e-2, None), ..c.clone() };
    train::sft(&mut eng, &cp, &exs, &[]).unwrap();
}

#[test]
fn dpo_margin_increases() {
    let out = tmp("dpo");
    let mut eng = engine(&[], 4, 48);
    let p = out.join("pairs.jsonl");
    let mut f = std::fs::File::create(&p).unwrap();
    for (q, c, r) in [("color?", "blue", "zzz"), ("animal?", "cat", "qqq"), ("fruit?", "apple", "xxx"), ("number?", "seven", "kkk")] {
        writeln!(f, r#"{{"prompt":"{q}","chosen":"{c}","rejected":"{r}"}}"#).unwrap();
    }
    drop(f);
    let pairs = {
        let fo = fo(&eng);
        data::load_jsonl(&p, |l| data::encode_dpo_record(&fo, l)).unwrap()
    };
    assert_eq!(pairs.len(), 4);
    let c = train::DpoCfg { opt: opt(12, 1e-2, Some(out.clone())), pairs: 2, grad_accum: 1, seq: 48, beta: 0.1, label_smoothing: 0.0, ref_base: false };
    let rep = train::dpo(&mut eng, &c, &pairs).unwrap();
    // fresh adapters: policy == reference at step 0 -> margin 0, loss ln 2
    assert!(rep.margins[0].abs() < 1e-3, "{:?}", rep.margins);
    assert!((rep.losses[0] - 2f64.ln()).abs() < 1e-3);
    let tail = rep.margins[rep.margins.len() - 3..].iter().sum::<f64>() / 3.0;
    assert!(tail > 0.05, "dpo margin did not increase: {:?}", rep.margins);
    assert!(rep.accuracies.last().copied().unwrap() >= 0.99);
    assert!(rep.losses.last().unwrap() < &rep.losses[0]);
    // the policy now prefers chosen over rejected relative to the base (LoRA disabled) model
    let b = data::pad_rows(&[data::example_row(&pairs[0].chosen, 48), data::example_row(&pairs[0].rejected, 48)], eng.pad_id, None);
    let lp = eng.logprobs(&b.tokens, &b.targets, 2, b.seq).unwrap();
    eng.model.set_lora_enabled(false);
    let lr = eng.logprobs(&b.tokens, &b.targets, 2, b.seq).unwrap();
    eng.model.set_lora_enabled(true);
    let s = super::algo::row_sums(&lp, 2, b.seq);
    let r = super::algo::row_sums(&lr, 2, b.seq);
    assert!((s[0] - r[0]) - (s[1] - r[1]) > 0.0);
}

/// Probability mass the model puts on single ASCII letters as the first answer token.
fn letter_mass<B: Backend>(eng: &mut Engine<B>, prompts: &[data::GrpoPrompt]) -> f64 {
    let letters: Vec<usize> = (b'A'..=b'Z').chain(b'a'..=b'z').map(|c| eng.tok.encode(&(c as char).to_string())[0] as usize).collect();
    let v = eng.cfg.vocab_size;
    let mut tot = 0.0;
    for p in prompts {
        let toks: Vec<u32> = p.tokens.iter().map(|&x| x as u32).collect();
        let lg = eng.model.forward_logits(Input::Tokens(&toks), 1, toks.len()).unwrap();
        let last = &lg[(toks.len() - 1) * v..toks.len() * v];
        let m = last.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let z: f64 = last.iter().map(|&x| ((x - m) as f64).exp()).sum();
        tot += letters.iter().map(|&i| ((last[i] - m) as f64).exp()).sum::<f64>() / z;
    }
    tot / prompts.len() as f64
}

#[test]
fn grpo_exact_match_reward_increases() {
    let out = tmp("grpo");
    let mut eng = engine(&[], 16, 40);
    let p = out.join("prompts.jsonl");
    let letters: Vec<String> = (b'a'..=b'z').map(|c| format!("\"{}\"", c as char)).collect();
    let mut f = std::fs::File::create(&p).unwrap();
    for q in ["pick a letter", "any letter", "letter please", "one letter"] {
        writeln!(f, r#"{{"prompt":"{q}","answer":[{}]}}"#, letters.join(",")).unwrap();
    }
    drop(f);
    let prompts = {
        let fo = fo(&eng);
        data::load_jsonl(&p, |l| data::encode_grpo_record(&fo, l, false)).unwrap()
    };
    assert_eq!(prompts[0].sample.answers.len(), 26);
    let before = letter_mass(&mut eng, &prompts);
    let mut c = train::GrpoCfg {
        opt: opt(1, 2e-2, None),
        prompts_per_step: 4,
        group: 16,
        max_new: 1,
        sampler: SamplerConfig { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 },
        ppo_epochs: 2,
        micro: 16,
        algo: GrpoConfig { eps_lo: 0.2, eps_hi: 0.28, beta: 0.01, norm: LossNorm::Seq },
        scale_std: true,
        reward_jobs: 4,
        ref_base: false,
        show_every: 0,
    };
    // on-policy sanity: with one PG epoch the first step sees policy == reference -> KL exactly 0
    c.ppo_epochs = 1;
    let mut fresh = engine(&[], 16, 40);
    let r = train::grpo(&mut fresh, &c, &prompts, &Reward::Exact).unwrap();
    assert!(r.kls[0].abs() < 1e-5, "KL at step 1 should be 0, got {}", r.kls[0]);
    drop(fresh);
    c.ppo_epochs = 2;
    c.opt = opt(10, 2e-2, Some(out.clone()));
    let rep = train::grpo(&mut eng, &c, &prompts, &Reward::Exact).unwrap();
    let after = letter_mass(&mut eng, &prompts);
    let r0 = rep.mean_rewards[..3].iter().sum::<f64>() / 3.0;
    let r1 = rep.mean_rewards[rep.mean_rewards.len() - 3..].iter().sum::<f64>() / 3.0;
    println!("letter mass {before:.4} -> {after:.4}; sampled reward {r0:.3} -> {r1:.3}; kl {:?}", rep.kls.last());
    assert!(after > before + 0.15 && after > 1.5 * before, "GRPO did not raise P(letter): {before} -> {after}");
    assert!(r1 > r0, "mean reward {r0} -> {r1}");
    assert!(rep.kls.iter().all(|k| k.is_finite() && *k >= 0.0));
    assert!(out.join("peft/adapter_config.json").is_file());
}

#[test]
fn serve_returns_well_formed_responses() {
    let a = args(&["--max-ctx", "200", "--stream-chunk", "3", "--max-seq", "64", "--model-id", "tiny-moe"]);
    let (engine, _worker) = start_serve_engine(&a).unwrap();
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap().to_string();
    let th = std::thread::spawn(move || helium_serve::serve_engine_listener(l, engine, Some(3)).unwrap());
    let post = |path: &str, body: &str| -> String {
        let mut s = std::net::TcpStream::connect(&addr).unwrap();
        s.write_all(format!("POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
        let mut o = String::new();
        s.read_to_string(&mut o).unwrap();
        o
    };
    let r = post("/v1/chat/completions", r#"{"model":"tiny-moe","messages":[{"role":"user","content":"hello"}],"max_tokens":7,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#);
    assert!(r.starts_with("HTTP/1.1 200 OK"), "{r}");
    let j = parse_json(&r[r.find("\r\n\r\n").unwrap() + 4..]).unwrap();
    assert_eq!(j.get("object").and_then(JsonValue::as_str), Some("chat.completion"));
    assert_eq!(j.get("model").and_then(JsonValue::as_str), Some("tiny-moe"));
    let ch = &j.get("choices").and_then(JsonValue::as_arr).unwrap()[0];
    let content = ch.get("message").and_then(|m| m.get("content")).and_then(JsonValue::as_str).unwrap().to_string();
    let fr = ch.get("finish_reason").and_then(JsonValue::as_str).unwrap();
    assert!(fr == "stop" || fr == "length");
    let u = j.get("usage").unwrap();
    let ct = u.get("completion_tokens").and_then(JsonValue::as_usize).unwrap();
    assert!((1..=7).contains(&ct), "completion tokens {ct}");
    assert!(u.get("prompt_tokens").and_then(JsonValue::as_usize).unwrap() > 5);
    // streaming: same greedy text, chunked SSE, terminated by [DONE]
    let r = post("/v1/chat/completions", r#"{"stream":true,"messages":[{"role":"user","content":"hello"}],"max_tokens":7,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#);
    let datas: Vec<&str> = r.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    assert_eq!(*datas.last().unwrap(), "[DONE]");
    let mut streamed = String::new();
    for d in &datas[..datas.len() - 1] {
        let j = parse_json(d).unwrap();
        assert_eq!(j.get("object").and_then(JsonValue::as_str), Some("chat.completion.chunk"));
        let delta = j.get("choices").and_then(JsonValue::as_arr).unwrap()[0].get("delta").unwrap().clone();
        if let Some(c) = delta.get("content").and_then(JsonValue::as_str) {
            streamed.push_str(c);
        }
    }
    assert_eq!(streamed, content, "streamed and non-streamed greedy outputs differ");
    let r = post("/v1/completions", r#"{"prompt":"abc","max_tokens":4,"temperature":0}"#);
    assert!(r.contains("\"object\":\"text_completion\"") && r.contains("\"usage\""), "{r}");
    th.join().unwrap();
}

struct Ping;
impl WithEngine for Ping {
    type Out = usize;
    fn run<B: Backend>(self, eng: Engine<B>) -> Result<usize, String> {
        Ok(eng.model.partitions().len())
    }
}

#[test]
fn dispatch_backends_and_split() {
    // two virtual devices with an explicit layer split
    let o = ModelOpts::parse(&args(&["--devices", "0,1", "--split", "2,2"])).unwrap();
    assert_eq!(dispatch(&o, 1, 16, Ping).unwrap(), 2);
    #[cfg(not(feature = "cuda"))]
    {
        let o = ModelOpts { backend: "cuda".into(), ..ModelOpts::parse(&args(&[])).unwrap() };
        assert!(dispatch(&o, 1, 16, Ping).err().unwrap().contains("without CUDA"));
    }
}
