//! End-to-end tests of the `helium moe` commands on the CPU host emulation of the GPU runtime, using the
//! tiny GPU-shaped fixture model (`helium_moe::gpu::selftest::gpu_tiny_config_json`) and the tiny byte-level
//! fixture tokenizer.

use super::algo::{self, GrpoConfig, LossNorm};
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
    FormatOpts { tok: &eng.tok, tmpl: &eng.tmpl, train_all_assistant: true, raw: false, enable_thinking: true, rag: None, rag_top_k: 3, rag_max_chars: 1000, rag_min_score: 0.0, rag_prob: 1.0, rag_seed: 0, system: None }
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
    let c = train::SftCfg { opt: opt(16, 1e-2, Some(out.clone())), batch: 3, grad_accum: 2, seq: 48, pack: false, doc_mask: false, eval_every: 8, eval_max_batches: 0, group_by_length: false, max_batch_tokens: 0 };
    let rep = train::sft(&mut eng, &c, &exs, &exs[..4]).unwrap();
    let first = rep.losses[0];
    let last3 = rep.losses[rep.losses.len() - 3..].iter().sum::<f32>() / 3.0;
    assert!(last3 < 0.6 * first, "sft loss did not decrease enough: {first} -> {last3} ({:?})", rep.losses);
    assert_eq!(rep.evals.len(), 2);
    assert!(rep.evals[1].1 < rep.evals[0].1 + 1e-9);
    assert!(out.join("adapter.safetensors").is_file() && out.join("peft/adapter_model.safetensors").is_file() && out.join("peft/adapter_config.json").is_file());
    assert!(out.join("best_adapter.safetensors").is_file() && out.join("best_peft/adapter_model.safetensors").is_file(), "best eval checkpoint must be saved");
    assert_eq!(rep.best_eval, Some(rep.evals[1]), "best_eval should track lowest eval_loss");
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
    // packing mode with cross-document attention masking trains cleanly too
    let cp = train::SftCfg { pack: true, doc_mask: true, opt: opt(2, 1e-2, None), ..c.clone() };
    train::sft(&mut eng, &cp, &exs, &[]).unwrap();
    // length-grouped + token-budgeted batching trains and lowers the loss as well
    let mut eng4 = engine(&[], 4, 48);
    let cg = train::SftCfg { group_by_length: true, max_batch_tokens: 40, opt: opt(16, 1e-2, None), ..c.clone() };
    let rg = train::sft(&mut eng4, &cg, &exs, &[]).unwrap();
    let g_last3 = rg.losses[rg.losses.len() - 3..].iter().sum::<f32>() / 3.0;
    assert!(g_last3 < 0.6 * rg.losses[0], "grouped sft loss did not decrease: {:?}", rg.losses);
}

fn plan_check(lens: &[usize], batch: usize, group: bool, max_tokens: usize, seed: u64) -> Vec<Vec<usize>> {
    let plan = train::plan_batches(lens, batch, group, max_tokens, &mut algo::SplitMix(seed));
    let mut seen: Vec<usize> = plan.iter().flatten().copied().collect();
    seen.sort_unstable();
    assert_eq!(seen, (0..lens.len()).collect::<Vec<_>>(), "every row exactly once per epoch");
    for b in &plan {
        assert!(!b.is_empty() && b.len() <= batch, "batch size {} out of 1..={batch}", b.len());
        let longest = b.iter().map(|&i| lens[i]).max().unwrap();
        assert!(max_tokens == 0 || b.len() == 1 || b.len() * longest <= max_tokens, "token budget exceeded");
    }
    plan
}

fn padded_positions(lens: &[usize], plan: &[Vec<usize>]) -> usize {
    plan.iter().map(|b| b.len() * b.iter().map(|&i| lens[i]).max().unwrap()).sum()
}

#[test]
fn plan_batches_covers_rows_and_respects_limits() {
    // bimodal lengths like the v2 iOS-security SFT mix: many ~150-token notes, some ~2,500-token diffs
    let mut r = algo::SplitMix(7);
    let lens: Vec<usize> = (0..2000).map(|_| if r.below(4) == 0 { 2000 + r.below(1000) } else { 100 + r.below(100) }).collect();
    for seed in 0..5 {
        let plain = plan_check(&lens, 8, false, 0, seed);
        let grouped = plan_check(&lens, 8, true, 0, seed);
        let budget = plan_check(&lens, 8, true, 8 * 1024, seed);
        assert_eq!(plain.len(), 250);
        assert_eq!(grouped.len(), 250, "grouping alone must not change the number of batches");
        let real: usize = lens.iter().sum();
        let (p, g) = (padded_positions(&lens, &plain), padded_positions(&lens, &grouped));
        assert!(g * 2 < p, "grouping should more than halve padded positions ({p} -> {g})");
        assert!((g as f64) < real as f64 * 1.10, "grouped padding overhead should be < 10% ({g} vs real {real})");
        assert!(budget.len() > grouped.len(), "long rows must be split into smaller batches under the budget");
    }
    // grouped batches are shuffled: lengths of consecutive batches are not monotonic
    let g = plan_check(&lens, 8, true, 0, 1);
    let firsts: Vec<usize> = g.iter().map(|b| lens[b[0]]).collect();
    assert!(firsts.windows(2).any(|w| w[0] < w[1]) && firsts.windows(2).any(|w| w[0] > w[1]));
    // planned_steps matches the plan length / accumulation
    assert_eq!(train::planned_steps(&lens, 8, 2, true, 0, 1.0, 3), 125);
    assert_eq!(train::planned_steps(&lens, 8, 1, false, 0, 2.0, 3), 500);
    // degenerate inputs
    assert!(train::plan_batches(&[], 4, true, 0, &mut algo::SplitMix(0)).is_empty());
    assert_eq!(plan_check(&[5000], 4, true, 100, 0), vec![vec![0]], "an over-budget row still trains alone");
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
        max_turns: 1,
        tool: None,
        enable_thinking: false,
        raw: false,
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

#[test]
fn serve_concurrent_batching_http() {
    let a = args(&["--max-ctx", "200", "--max-batch", "4", "--stream-chunk", "4", "--max-seq", "64", "--model-id", "tiny-moe"]);
    let (engine, _worker) = start_serve_engine(&a).unwrap();
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap().to_string();
    let th = std::thread::spawn(move || helium_serve::serve_engine_listener(l, engine, Some(3)).unwrap());

    let barrier = std::sync::Arc::new(std::sync::Barrier::new(3));
    let reqs = [
        (
            "/v1/chat/completions",
            r#"{"model":"tiny-moe","messages":[{"role":"user","content":"hello one"}],"max_tokens":6,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#,
        ),
        (
            "/v1/chat/completions",
            r#"{"stream":true,"model":"tiny-moe","messages":[{"role":"user","content":"hello two"}],"max_tokens":7,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#,
        ),
        (
            "/v1/completions",
            r#"{"model":"tiny-moe","prompt":"abc def","max_tokens":5,"temperature":0}"#,
        ),
    ];

    let handles: Vec<_> = reqs
        .into_iter()
        .map(|(path, body)| {
            let addr = addr.clone();
            let b = std::sync::Arc::clone(&barrier);
            std::thread::spawn(move || {
                b.wait();
                let mut s = std::net::TcpStream::connect(&addr).unwrap();
                s.write_all(format!("POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
                let mut o = String::new();
                s.read_to_string(&mut o).unwrap();
                o
            })
        })
        .collect();

    let responses: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();

    // 1. Non-streaming chat completion
    assert!(responses[0].starts_with("HTTP/1.1 200 OK"), "{}", responses[0]);
    let j0 = parse_json(&responses[0][responses[0].find("\r\n\r\n").unwrap() + 4..]).unwrap();
    assert_eq!(j0.get("object").and_then(JsonValue::as_str), Some("chat.completion"));
    let ct0 = j0.get("usage").and_then(|u| u.get("completion_tokens")).and_then(JsonValue::as_usize).unwrap();
    assert!((1..=6).contains(&ct0), "completion tokens {ct0}");

    // 2. Streaming chat completion
    assert!(responses[1].starts_with("HTTP/1.1 200 OK"), "{}", responses[1]);
    let datas: Vec<&str> = responses[1].lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    assert_eq!(*datas.last().unwrap(), "[DONE]");
    assert!(datas.len() >= 2, "expected at least one SSE chunk before [DONE]");
    for d in &datas[..datas.len() - 1] {
        let jc = parse_json(d).unwrap();
        assert_eq!(jc.get("object").and_then(JsonValue::as_str), Some("chat.completion.chunk"));
    }

    // 3. Text completion
    assert!(responses[2].starts_with("HTTP/1.1 200 OK"), "{}", responses[2]);
    let j2 = parse_json(&responses[2][responses[2].find("\r\n\r\n").unwrap() + 4..]).unwrap();
    assert_eq!(j2.get("object").and_then(JsonValue::as_str), Some("text_completion"));
    let ct2 = j2.get("usage").and_then(|u| u.get("completion_tokens")).and_then(JsonValue::as_usize).unwrap();
    assert!((1..=5).contains(&ct2), "completion tokens {ct2}");

    th.join().unwrap();
}

#[test]
fn serve_worker_batching_and_oversized_prompt_isolation() {
    let mut eng = engine(&["--kv-f32"], 4, 64);
    let greedy = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };

    let prompts = [
        (eng.tok.encode("alpha"), 5usize),
        (eng.tok.encode("beta gamma delta"), 7usize),
        (eng.tok.encode("one two"), 4usize),
    ];

    // Baseline single-request greedy outputs
    let expected: Vec<Vec<i32>> = prompts
        .iter()
        .map(|(p, n)| eng.generate(std::slice::from_ref(p), *n, &greedy, 42).unwrap().remove(0).tokens)
        .collect();

    // Enqueue 3 valid jobs + 1 oversized prompt exceeding max_position_embeddings before running worker_loop
    let (jtx, jrx) = std::sync::mpsc::channel();
    let mut receivers = Vec::new();
    for (p, n) in &prompts {
        let (etx, erx) = std::sync::mpsc::channel();
        jtx.send(super::serve::Job {
            prompt: p.clone(),
            visual_spans: Vec::new(),
            max_new: *n,
            sampler: greedy.clone(),
            seed: 42,
            response_format: helium_serve::ResponseFormat::Text,
            adapter: None,
            events: etx,
        })
        .unwrap();
        receivers.push(erx);
    }
    let (bad_tx, bad_rx) = std::sync::mpsc::channel();
    jtx.send(super::serve::Job {
        prompt: vec![1; eng.cfg.max_position_embeddings + 4],
        visual_spans: Vec::new(),
        max_new: 4,
        sampler: greedy.clone(),
        seed: 42,
        response_format: helium_serve::ResponseFormat::Text,
        adapter: None,
        events: bad_tx,
    })
    .unwrap();
    drop(jtx);

    super::serve::worker_loop(&mut eng, jrx, 3);

    // Oversized prompt must error cleanly without failing the rest of the batch
    match bad_rx.recv().unwrap() {
        super::serve::Ev::Err(msg) => assert!(msg.contains("context limit"), "unexpected error: {msg}"),
        _ => panic!("expected Ev::Err for oversized prompt"),
    }

    // All 3 valid requests must complete with exact greedy tokens matching single-request generation
    for (i, erx) in receivers.into_iter().enumerate() {
        let mut toks = Vec::new();
        let mut saw_done = false;
        while let Ok(ev) = erx.recv() {
            match ev {
                super::serve::Ev::Toks(t) => toks.extend(t),
                super::serve::Ev::Done { .. } => {
                    saw_done = true;
                    break;
                }
                super::serve::Ev::Err(e) => panic!("job {i} failed unexpectedly: {e}"),
            }
        }
        assert!(saw_done, "job {i} did not receive Done");
        assert_eq!(toks, expected[i], "batched greedy output for job {i} diverged from single-request output");
    }
}

struct Ping;
impl WithEngine for Ping {
    type Out = usize;
    fn run<B: Backend>(self, eng: Engine<B>) -> Result<usize, String> {
        Ok(eng.model.partitions().len())
    }
}

#[test]
fn multi_turn_trajectory_assembly_and_masking() {
    let prompt = [10, 11, 12, 13];
    let asst_1 = [20, 21, 22];
    let tool_1 = [30, 31, 32, 33];
    let asst_2 = [40, 41];
    let tool_2 = [50, 51];
    let asst_3 = [60, 61, 62];

    let mut traj = train::Trajectory::from_prompt(&prompt);
    traj.push_assistant(&asst_1);
    traj.push_tool_feedback(&tool_1);
    traj.push_assistant(&asst_2);
    traj.push_tool_feedback(&tool_2);
    traj.push_assistant(&asst_3);

    let full_len = prompt.len() + asst_1.len() + tool_1.len() + asst_2.len() + tool_2.len() + asst_3.len();
    assert_eq!(traj.tokens.len(), full_len);
    assert_eq!(traj.train.len(), full_len);
    assert_eq!(traj.n_targets(100), asst_1.len() + asst_2.len() + asst_3.len());

    let (inp, tg) = traj.to_row(100);
    assert_eq!(inp.len(), full_len - 1);
    assert_eq!(tg.len(), full_len - 1);

    for i in 0..tg.len() {
        assert_eq!(inp[i], traj.tokens[i] as u32);
        if traj.train[i + 1] {
            assert_eq!(tg[i], traj.tokens[i + 1], "assistant token at {} must align with targets[{i}]", i + 1);
        } else {
            assert_eq!(tg[i], -100, "prompt/tool token at {} must be masked to -100 at targets[{i}]", i + 1);
        }
    }
    // Check exact unmasked token sequence equals [asst_1, asst_2, asst_3]
    let unmasked: Vec<i32> = tg.iter().copied().filter(|&x| x != -100).collect();
    assert_eq!(unmasked, vec![20, 21, 22, 40, 41, 60, 61, 62]);

    // Truncation cleanly cuts at max_seq positions (e.g. max_seq = 12 keeps tokens[0..13], i.e. prompt + asst_1 + tool_1 + asst_2[0..2])
    let (inp_tr, tg_tr) = traj.to_row(12);
    assert_eq!(inp_tr.len(), 12);
    assert_eq!(tg_tr.len(), 12);
    let unmasked_tr: Vec<i32> = tg_tr.iter().copied().filter(|&x| x != -100).collect();
    assert_eq!(unmasked_tr, vec![20, 21, 22, 40, 41]);
    assert_eq!(traj.n_targets(12), 5);

    // ChatTemplate tool-feedback formatting
    let tmpl = super::chat::ChatTemplate::default();
    let fb_think = train::format_tool_feedback(&tmpl, "try again", false, true, false);
    assert_eq!(fb_think, "<|im_end|>\n<|im_start|>user\n[Tool Feedback]\ntry again<|im_end|>\n<|im_start|>assistant\n");
    let fb_nothink = train::format_tool_feedback(&tmpl, "try again", true, false, false);
    assert_eq!(fb_nothink, "\n<|im_start|>user\n[Tool Feedback]\ntry again<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    let fb_raw = train::format_tool_feedback(&tmpl, "try again", false, true, true);
    assert_eq!(fb_raw, "\n[Tool Feedback]\ntry again\n");
}

#[cfg(unix)]
#[test]
fn grpo_multi_turn_tool_use_e2e() {
    let out = tmp("grpo_mt");
    let p = out.join("prompts.jsonl");
    let mut f = std::fs::File::create(&p).unwrap();
    writeln!(f, r#"{{"prompt":"solve 1","answer":"a"}}"#).unwrap();
    writeln!(f, r#"{{"prompt":"solve 2","answer":"b"}}"#).unwrap();
    drop(f);

    // 2 virtual devices + --micro-batches 2 exercises GPipe pipelined GRPO updates as well as multi-turn batching
    let o = ModelOpts::parse(&args(&["--devices", "0,1", "--split", "2,2", "--micro-batches", "2"])).unwrap();
    let mut eng = Engine::load(HostBackend::new(2), &o, 2, 128).unwrap();
    let prompts = {
        let fo = fo(&eng);
        data::load_jsonl(&p, |l| data::encode_grpo_record(&fo, l, false)).unwrap()
    };

    // Turn 1 prints "try again"; Turn 2 prints "__DONE__" (testing early exit with max_turns = 3)
    let tool = super::reward::ToolRunner::parse(
        "/bin/sh -c 'if [ \"$HELIUM_TURN\" = \"1\" ]; then echo \"try again\"; else echo \"__DONE__\"; fi'",
        10.0,
    )
    .unwrap();
    // Reward checks HELIUM_TURNS_USED == 2 and adds a small variance based on completion length so advantages are non-zero
    let reward = Reward::parse(
        "cmd:/bin/sh -c 'x=$(cat); if [ \"$HELIUM_TURNS_USED\" = \"2\" ]; then echo ${#x}; else echo 0; fi'",
        10.0,
        0.0,
    )
    .unwrap();

    let c = train::GrpoCfg {
        opt: opt(2, 1e-2, Some(out.clone())),
        prompts_per_step: 2,
        group: 2,
        max_new: 4,
        sampler: SamplerConfig { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 },
        ppo_epochs: 2,
        micro: 2,
        algo: GrpoConfig { eps_lo: 0.2, eps_hi: 0.2, beta: 0.02, norm: LossNorm::Seq },
        scale_std: true,
        reward_jobs: 4,
        ref_base: false,
        show_every: 0,
        max_turns: 3,
        tool: Some(tool),
        enable_thinking: false,
        raw: false,
    };
    let rep = train::grpo(&mut eng, &c, &prompts, &reward).unwrap();
    assert_eq!(rep.mean_rewards.len(), 2);
    assert_eq!(rep.mean_turns, vec![2.0, 2.0], "turn 1 -> try again, turn 2 -> __DONE__");
    assert!(rep.mean_rewards.iter().all(|r| r.is_finite() && *r > 0.0), "rewards {:?}", rep.mean_rewards);
    assert!(rep.kls.iter().all(|k| k.is_finite() && *k >= 0.0), "kls {:?}", rep.kls);
    let metrics = std::fs::read_to_string(out.join("metrics.jsonl")).unwrap();
    assert!(metrics.contains("\"turns\":2"), "metrics should log turns: {metrics}");

    // Also test max_turns = 2 via CLI flag parser grpo_cfg
    let cli_a = args(&[
        "--max-turns", "2",
        "--tool-cmd", "/bin/sh -c 'echo \"try again\"'",
        "--tool-timeout", "15",
        "--no-think",
        "--steps", "1",
        "--prompts-per-step", "1",
        "--group", "2",
        "--max-new", "3",
        "--micro", "2",
    ]);
    let cli_mo = ModelOpts::parse(&cli_a).unwrap();
    let cli_cfg = super::grpo_cfg(&cli_a, &cli_mo).unwrap();
    assert_eq!(cli_cfg.max_turns, 2);
    assert!(cli_cfg.tool.is_some());
    assert!(!cli_cfg.enable_thinking);
    let mut eng2 = engine(&[], 2, 128);
    let rep2 = train::grpo(&mut eng2, &cli_cfg, &prompts, &Reward::Exact).unwrap();
    assert_eq!(rep2.mean_turns, vec![2.0]);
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

#[test]
fn speculative_generate_cli_matches_standard() {
    let dir = fixture_dir().display().to_string();
    let max_new = 9usize;
    let prompt_str = "hello speculative";

    // Standard greedy generation
    let mut base_eng = engine(&["--kv-f32"], 1, 64);
    let ids = base_eng.tok.encode(prompt_str);
    let greedy = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
    let base_out = base_eng.generate(&[ids.clone()], max_new, &greedy, 1234).unwrap();

    // Speculative greedy generation via dispatch (--draft-model <tiny> --spec-k 3)
    struct SpecCheck {
        ids: Vec<i32>,
        max_new: usize,
        greedy: SamplerConfig,
    }
    impl WithEngine for SpecCheck {
        type Out = (Vec<i32>, helium_moe::gpu::SpeculativeStats);
        fn run<B: Backend>(self, mut eng: Engine<B>) -> Result<Self::Out, String> {
            assert!(eng.draft.is_some());
            assert_eq!(eng.spec_k, 3);
            let (out, stats) = eng.generate_speculative(&self.ids, self.max_new, &self.greedy, 1234)?;
            Ok((out.tokens, stats))
        }
    }
    let spec_opts = ModelOpts::parse(&args(&["--draft-model", &dir, "--draft-devices", "0", "--spec-k", "3", "--kv-f32"])).unwrap();
    let (spec_toks, stats) = dispatch(&spec_opts, 1, 64, SpecCheck { ids, max_new, greedy }).unwrap();

    assert_eq!(spec_toks, base_out[0].tokens, "speculative CLI generation must match standard greedy generation");
    assert_eq!(stats.acceptance_rate, 1.0);
    assert!(stats.target_steps < stats.generated_tokens);

    // End-to-end `helium moe generate --backend cpu --model <tiny> --draft-model <tiny> --spec-k 3 --temperature 0`
    super::cmd_moe(&[
        "generate".into(),
        "--backend".into(),
        "cpu".into(),
        "--model".into(),
        dir.clone(),
        "--draft-model".into(),
        dir,
        "--spec-k".into(),
        "3".into(),
        "--temperature".into(),
        "0".into(),
        "--max-new".into(),
        "6".into(),
        "--max-seq".into(),
        "64".into(),
        "--prompt".into(),
        prompt_str.into(),
        "--raw".into(),
    ])
    .unwrap();
}

#[test]
fn tools_system_block_and_serve_http_with_tools() {
    assert_eq!(super::chat::render_tools_system_block(&[]), "");
    let tool = r#"{"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}"#.to_string();
    let block = super::chat::render_tools_system_block(std::slice::from_ref(&tool));
    assert!(block.starts_with("# Tools\n\nYou may call one or more functions"));
    assert!(block.contains("<tools>\n"));
    assert!(block.contains(&tool));
    assert!(block.contains("\n</tools>"));
    assert!(block.contains("<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"));

    // HTTP request with `"tools": [...]` against `helium moe serve` injects the tools block into the prompt
    let a = args(&["--max-ctx", "512", "--stream-chunk", "4", "--max-seq", "512", "--model-id", "tiny-moe"]);
    let (engine, _worker) = start_serve_engine(&a).unwrap();
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap().to_string();
    let th = std::thread::spawn(move || helium_serve::serve_engine_listener(l, engine, Some(2)).unwrap());
    let post = |body: &str| -> String {
        let mut s = std::net::TcpStream::connect(&addr).unwrap();
        s.write_all(
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .unwrap();
        let mut o = String::new();
        s.read_to_string(&mut o).unwrap();
        o
    };

    let r_plain = post(
        r#"{"model":"tiny-moe","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#,
    );
    assert!(r_plain.starts_with("HTTP/1.1 200 OK"), "{r_plain}");
    let j_plain = parse_json(&r_plain[r_plain.find("\r\n\r\n").unwrap() + 4..]).unwrap();
    let pt_plain = j_plain.get("usage").and_then(|u| u.get("prompt_tokens")).and_then(JsonValue::as_usize).unwrap();

    let r_tools = post(
        r#"{"model":"tiny-moe","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"read","description":"read","parameters":{"type":"object","properties":{"p":{"type":"string"}}}}}],"max_tokens":4,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#,
    );
    assert!(r_tools.starts_with("HTTP/1.1 200 OK"), "{r_tools}");
    let j_tools = parse_json(&r_tools[r_tools.find("\r\n\r\n").unwrap() + 4..]).unwrap();
    assert_eq!(j_tools.get("object").and_then(JsonValue::as_str), Some("chat.completion"));
    let pt_tools = j_tools.get("usage").and_then(|u| u.get("prompt_tokens")).and_then(JsonValue::as_usize).unwrap();
    assert!(
        pt_tools > pt_plain + 100,
        "expected Qwen3 # Tools system block to increase prompt_tokens significantly: plain={pt_plain}, with_tools={pt_tools}"
    );
    th.join().unwrap();
}

#[test]
fn deepseek_fixture_generate_and_serve_e2e() {
    // 1. Create tiny DeepSeek-V3 fixture via CLI (`helium moe fixture --deepseek --out <dir>`)
    let ds_dir = tmp("ds_v3_fixture");
    super::cmd_moe(&[
        "fixture".into(),
        "--deepseek".into(),
        "--out".into(),
        ds_dir.display().to_string(),
        "--seed".into(),
        "42".into(),
    ])
    .unwrap();
    assert!(super::is_deepseek_dir(&ds_dir), "DeepSeek-V3 fixture dir must be auto-detected");
    assert!(!super::is_deepseek_dir(&fixture_dir()), "Qwen3-MoE fixture dir must not be detected as DeepSeek");
    assert!(ds_dir.join("config.json").is_file());
    assert!(ds_dir.join("model.safetensors").is_file());
    assert!(ds_dir.join("tokenizer.json").is_file());
    assert!(ds_dir.join("tokenizer_config.json").is_file());

    // Also verify --deepseek-v2-lite fixture creation and auto-detection
    let v2_dir = tmp("ds_v2_lite_fixture");
    super::cmd_moe(&[
        "fixture".into(),
        "--deepseek-v2-lite".into(),
        "--out".into(),
        v2_dir.display().to_string(),
        "--seed".into(),
        "17".into(),
    ])
    .unwrap();
    assert!(super::is_deepseek_dir(&v2_dir), "DeepSeek-V2-Lite fixture dir must be auto-detected");

    // 2. Run `helium moe generate --model <dir> --prompt "hello" --max-new 8 --temperature 0`
    super::cmd_moe(&[
        "generate".into(),
        "--model".into(),
        ds_dir.display().to_string(),
        "--prompt".into(),
        "hello".into(),
        "--max-new".into(),
        "8".into(),
        "--temperature".into(),
        "0".into(),
        "--no-think".into(),
    ])
    .unwrap();

    // Verify deterministic greedy output directly from loaded model
    let ds_model = helium_moe::deepseek::DeepSeekV3Model::load_hf_dir(&ds_dir).unwrap();
    let ds_tok = super::chat::MoeTokenizer::load(&ds_dir).unwrap();
    let prompt_u32: Vec<u32> = ds_tok.encode("hello").into_iter().map(|t| t as u32).collect();
    let greedy = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0 };
    let g1 = ds_model.generate_with_sampler(&prompt_u32, 8, &greedy, 1, &[], |_| {}).unwrap();
    let g2 = ds_model.generate_with_sampler(&prompt_u32, 8, &greedy, 999, &[], |_| {}).unwrap();
    assert_eq!(g1, g2, "greedy DeepSeek generation must be deterministic across seeds");
    assert_eq!(g1.len(), 8);

    // 3. Start DeepSeekChat behind helium_serve::serve_engine_listener on 127.0.0.1:0
    let serve_args = Args(vec![
        "--model".into(),
        ds_dir.display().to_string(),
        "--model-id".into(),
        "tiny-ds-v3".into(),
        "--max-ctx".into(),
        "512".into(),
    ]);
    let engine = super::start_deepseek_serve_engine(&serve_args).unwrap();
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap().to_string();
    let th = std::thread::spawn(move || helium_serve::serve_engine_listener(l, engine, Some(4)).unwrap());

    let post = |path: &str, body: &str| -> String {
        let mut s = std::net::TcpStream::connect(&addr).unwrap();
        s.write_all(
            format!(
                "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .unwrap();
        let mut o = String::new();
        s.read_to_string(&mut o).unwrap();
        o
    };

    // 3a. Non-streaming /v1/chat/completions
    let r_chat = post(
        "/v1/chat/completions",
        r#"{"model":"tiny-ds-v3","messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#,
    );
    assert!(r_chat.starts_with("HTTP/1.1 200 OK"), "{r_chat}");
    let j_chat = parse_json(&r_chat[r_chat.find("\r\n\r\n").unwrap() + 4..]).unwrap();
    assert_eq!(j_chat.get("object").and_then(JsonValue::as_str), Some("chat.completion"));
    assert_eq!(j_chat.get("model").and_then(JsonValue::as_str), Some("tiny-ds-v3"));
    let ch = &j_chat.get("choices").and_then(JsonValue::as_arr).unwrap()[0];
    let content = ch.get("message").and_then(|m| m.get("content")).and_then(JsonValue::as_str).unwrap().to_string();
    let fr = ch.get("finish_reason").and_then(JsonValue::as_str).unwrap();
    assert!(fr == "stop" || fr == "length");
    let u = j_chat.get("usage").unwrap();
    let pt_plain = u.get("prompt_tokens").and_then(JsonValue::as_usize).unwrap();
    let ct = u.get("completion_tokens").and_then(JsonValue::as_usize).unwrap();
    assert!((1..=8).contains(&ct), "completion tokens {ct}");

    // 3b. SSE streaming /v1/chat/completions matches greedy output
    let r_sse = post(
        "/v1/chat/completions",
        r#"{"stream":true,"model":"tiny-ds-v3","messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#,
    );
    assert!(r_sse.starts_with("HTTP/1.1 200 OK"), "{r_sse}");
    let datas: Vec<&str> = r_sse.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    assert_eq!(*datas.last().unwrap(), "[DONE]");
    let mut streamed = String::new();
    for d in &datas[..datas.len() - 1] {
        let j = parse_json(d).unwrap();
        assert_eq!(j.get("object").and_then(JsonValue::as_str), Some("chat.completion.chunk"));
        let delta = j.get("choices").and_then(JsonValue::as_arr).unwrap()[0].get("delta").unwrap();
        if let Some(c) = delta.get("content").and_then(JsonValue::as_str) {
            streamed.push_str(c);
        }
    }
    assert_eq!(streamed, content, "DeepSeek streamed and non-streamed greedy outputs differ");

    // 3c. /v1/completions
    let r_comp = post("/v1/completions", r#"{"model":"tiny-ds-v3","prompt":"hello","max_tokens":6,"temperature":0}"#);
    assert!(r_comp.starts_with("HTTP/1.1 200 OK"), "{r_comp}");
    let j_comp = parse_json(&r_comp[r_comp.find("\r\n\r\n").unwrap() + 4..]).unwrap();
    assert_eq!(j_comp.get("object").and_then(JsonValue::as_str), Some("text_completion"));
    assert!(j_comp.get("usage").is_some());

    // 3d. /v1/chat/completions with OpenAI tools block
    let r_tools = post(
        "/v1/chat/completions",
        r#"{"model":"tiny-ds-v3","messages":[{"role":"user","content":"hello"}],"tools":[{"type":"function","function":{"name":"read","description":"read","parameters":{"type":"object","properties":{"p":{"type":"string"}}}}}],"max_tokens":4,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#,
    );
    assert!(r_tools.starts_with("HTTP/1.1 200 OK"), "{r_tools}");
    let j_tools = parse_json(&r_tools[r_tools.find("\r\n\r\n").unwrap() + 4..]).unwrap();
    let pt_tools = j_tools.get("usage").and_then(|u| u.get("prompt_tokens")).and_then(JsonValue::as_usize).unwrap();
    assert!(pt_tools > pt_plain + 100, "tools block should increase prompt_tokens: plain={pt_plain}, with_tools={pt_tools}");

    th.join().unwrap();
    let _ = std::fs::remove_dir_all(&ds_dir);
    let _ = std::fs::remove_dir_all(&v2_dir);
}

#[test]
fn mxfp4_cli_convert_inspect_plan_and_generate() {
    let d = tmp("mxfp4_cli");
    let hsfq = d.join("m_mxfp4.hsfq");
    super::cmd_moe(&[
        "convert".into(),
        "--model".into(),
        fixture_dir().display().to_string(),
        "--out".into(),
        hsfq.display().to_string(),
        "--quant".into(),
        "mxfp4".into(),
    ])
    .unwrap();
    assert!(hsfq.is_file());
    assert!(d.join("tokenizer.json").is_file());

    // inspect reports mxfp4
    let info = helium_moe::inspect_hsfq(&hsfq).unwrap();
    assert_eq!(info.linear_format, helium_moe::LinearFormat::MxFp4);
    super::cmd_moe(&["inspect".into(), "--model".into(), hsfq.display().to_string()]).unwrap();

    // plan with --quant mxfp4 (both preset and .hsfq auto-detection)
    super::cmd_moe(&[
        "plan".into(),
        "--model".into(),
        "30b".into(),
        "--quant".into(),
        "mxfp4".into(),
        "--seq".into(),
        "2048".into(),
        "--devices".into(),
        "0,1".into(),
    ])
    .unwrap();
    super::cmd_moe(&["plan".into(), "--model".into(), hsfq.display().to_string(), "--seq".into(), "64".into()]).unwrap();

    // load MXFP4 .hsfq and generate deterministically; compare with --quant mxfp4 direct HF load
    let o_hsfq = ModelOpts::parse(&Args(vec![
        "--backend".into(),
        "cpu".into(),
        "--model".into(),
        hsfq.display().to_string(),
        "--lora-r".into(),
        "8".into(),
        "--seed".into(),
        "5".into(),
    ]))
    .unwrap();
    let mut e_hsfq = Engine::load(HostBackend::new(1), &o_hsfq, 2, 64).unwrap();

    let o_hf = ModelOpts::parse(&Args(vec![
        "--backend".into(),
        "cpu".into(),
        "--model".into(),
        fixture_dir().display().to_string(),
        "--quant".into(),
        "mxfp4".into(),
        "--lora-r".into(),
        "8".into(),
        "--seed".into(),
        "5".into(),
    ]))
    .unwrap();
    let mut e_hf = Engine::load(HostBackend::new(1), &o_hf, 2, 64).unwrap();

    let p = e_hsfq.tok.encode("hello world");
    let g = SamplerConfig { temperature: 0.0, ..Default::default() };
    let out_hsfq = e_hsfq.generate(&[p.clone()], 6, &g, 1).unwrap();
    let out_hf = e_hf.generate(&[p], 6, &g, 1).unwrap();
    assert_eq!(out_hsfq[0].tokens.len(), 6);
    assert_eq!(out_hsfq[0].tokens, out_hf[0].tokens);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn deepseek_v4_cli_fixture_convert_mxfp4_inspect_generate_and_plan() {
    let d = tmp("dsv4_cli");
    let hf_dir = d.join("v4_hf");
    let hsfq = d.join("v4_mxfp4.hsfq");

    // 1. fixture --deepseek-v4
    super::cmd_moe(&[
        "fixture".into(),
        "--deepseek-v4".into(),
        "--out".into(),
        hf_dir.display().to_string(),
        "--seed".into(),
        "19".into(),
    ])
    .unwrap();
    assert!(super::is_deepseek_dir(&hf_dir));
    assert_eq!(super::detect_deepseek_kind(&hf_dir).as_deref(), Some("deepseek_v4"));

    // 2. convert --quant mxfp4
    super::cmd_moe(&[
        "convert".into(),
        "--model".into(),
        hf_dir.display().to_string(),
        "--out".into(),
        hsfq.display().to_string(),
        "--quant".into(),
        "mxfp4".into(),
    ])
    .unwrap();
    assert!(hsfq.is_file());
    assert!(super::is_deepseek_dir(&hsfq));
    assert_eq!(super::detect_deepseek_kind(&hsfq).as_deref(), Some("deepseek_v4"));

    // 3. inspect
    super::cmd_moe(&["inspect".into(), "--model".into(), hsfq.display().to_string()]).unwrap();

    // 4. generate from quantized .hsfq
    super::cmd_moe(&[
        "generate".into(),
        "--model".into(),
        hsfq.display().to_string(),
        "--prompt".into(),
        "hello".into(),
        "--max-new".into(),
        "4".into(),
        "--temperature".into(),
        "0".into(),
    ])
    .unwrap();

    // 5. plan --preset deepseek-v4-pro --quant mxfp4
    super::cmd_moe(&[
        "plan".into(),
        "--preset".into(),
        "deepseek-v4-pro".into(),
        "--quant".into(),
        "mxfp4".into(),
        "--devices".into(),
        "0,1,2,3,4,5,6,7".into(),
        "--gpu-mem-gb".into(),
        "192".into(),
        "--seq".into(),
        "4096".into(),
    ])
    .unwrap();

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn moe_serve_response_format_json_constraint() {
    use helium_serve::{ChatEngine, ChatMessage, ChatRequest, GenParams, JsonSchema, ResponseFormat};

    // Test MoeChat (Qwen3-MoE engine) with JsonObject & JsonSchema
    let a = Args(vec![
        "--backend".into(),
        "cpu".into(),
        "--model".into(),
        fixture_dir().display().to_string(),
        "--max-batch".into(),
        "1".into(),
        "--max-seq".into(),
        "256".into(),
        "--stream-chunk".into(),
        "2".into(),
    ]);
    let (engine, _handle) = super::start_serve_engine(&a).unwrap();

    // JsonObject constraint (non-streaming + delta capture)
    let req_obj = ChatRequest {
        messages: vec![ChatMessage { role: "user".into(), content: "hi".into(), ..Default::default() }],
        params: GenParams { max_tokens: 24, temperature: 0.0, top_p: 1.0, top_k: 0, seed: 7, repetition_penalty: None, stop: Vec::new() },
        enable_thinking: Some(false),
        tools: Vec::new(),
        response_format: ResponseFormat::JsonObject,
    };
    let mut streamed = String::new();
    let res_obj = engine
        .chat(&req_obj, &mut |d| {
            if let helium_serve::Delta::Content(s) = d {
                streamed.push_str(s);
            }
            true
        })
        .unwrap();
    assert_eq!(res_obj.content, streamed);
    assert!(
        res_obj.content.trim_start().starts_with('{'),
        "JsonObject constrained output must start with '{{', got {:?}",
        res_obj.content
    );

    // JsonSchema constraint on DeepSeek-V4 .hsfq via DeepSeekChat
    let d = tmp("dsv4_serve_json");
    let hf_dir = d.join("v4_hf");
    let hsfq = d.join("v4.hsfq");
    super::write_deepseek_v4_fixture(&hf_dir, 41).unwrap();
    helium_moe::deepseek_gpu::convert_deepseek_v4_to_hsfq(&hf_dir, &hsfq, helium_moe::LinearFormat::MxFp4).unwrap();
    std::fs::copy(hf_dir.join("tokenizer.json"), d.join("tokenizer.json")).unwrap();
    let ds_args = Args(vec!["--model".into(), hsfq.display().to_string()]);
    let ds_engine = super::start_deepseek_serve_engine(&ds_args).unwrap();
    let schema_json = helium_core::json::parse_json(
        r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}"#,
    )
    .unwrap();
    let schema = JsonSchema::from_json(&schema_json).unwrap();
    let req_schema = ChatRequest {
        messages: vec![ChatMessage { role: "user".into(), content: "status".into(), ..Default::default() }],
        params: GenParams { max_tokens: 24, temperature: 0.0, top_p: 1.0, top_k: 0, seed: 9, repetition_penalty: None, stop: Vec::new() },
        enable_thinking: Some(false),
        tools: Vec::new(),
        response_format: ResponseFormat::JsonSchema { name: "status".into(), schema, strict: true },
    };
    let res_ds = ds_engine.chat(&req_schema, &mut |_| true).unwrap();
    assert!(
        res_ds.content.trim_start().starts_with('{'),
        "DeepSeek-V4 JsonSchema output must start with '{{', got {:?}",
        res_ds.content
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn serve_prefix_cache_multiturn_parity_and_health() {
    let run_server = |extra: &[&str]| -> (String, String, JsonValue) {
        let mut flags = vec!["--max-ctx", "256", "--stream-chunk", "8", "--max-seq", "128", "--model-id", "tiny-moe"];
        flags.extend_from_slice(extra);
        let a = args(&flags);
        let (engine, _worker) = start_serve_engine(&a).unwrap();
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let th = std::thread::spawn(move || helium_serve::serve_engine_listener(l, engine, Some(3)).unwrap());

        let post = |path: &str, body: &str| -> String {
            let mut s = std::net::TcpStream::connect(&addr).unwrap();
            s.write_all(
                format!(
                    "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            )
            .unwrap();
            let mut o = String::new();
            s.read_to_string(&mut o).unwrap();
            o
        };
        let get = |path: &str| -> String {
            let mut s = std::net::TcpStream::connect(&addr).unwrap();
            s.write_all(format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes()).unwrap();
            let mut o = String::new();
            s.read_to_string(&mut o).unwrap();
            o
        };

        // Turn 1: system prompt + user turn 1 (>= 16 tokens so it is cached)
        let turn1_body = r#"{"model":"tiny-moe","messages":[{"role":"system","content":"You are a concise helpful assistant."},{"role":"user","content":"Hello there, please tell me a short greeting."}],"max_tokens":6,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#;
        let r1 = post("/v1/chat/completions", turn1_body);
        assert!(r1.starts_with("HTTP/1.1 200 OK"), "{r1}");
        let j1 = parse_json(&r1[r1.find("\r\n\r\n").unwrap() + 4..]).unwrap();
        let c1 = j1.get("choices").and_then(JsonValue::as_arr).unwrap()[0]
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(JsonValue::as_str)
            .unwrap()
            .to_string();

        // Turn 2: shares exact system prompt + turn-1 prefix, plus assistant + follow-up user turn
        let turn2_body = r#"{"model":"tiny-moe","messages":[{"role":"system","content":"You are a concise helpful assistant."},{"role":"user","content":"Hello there, please tell me a short greeting."},{"role":"assistant","content":"Hi!"},{"role":"user","content":"Now say goodbye."}],"max_tokens":6,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#;
        let r2 = post("/v1/chat/completions", turn2_body);
        assert!(r2.starts_with("HTTP/1.1 200 OK"), "{r2}");
        let j2 = parse_json(&r2[r2.find("\r\n\r\n").unwrap() + 4..]).unwrap();
        let c2 = j2.get("choices").and_then(JsonValue::as_arr).unwrap()[0]
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(JsonValue::as_str)
            .unwrap()
            .to_string();

        // Check /health exposes prefix cache counters alongside existing fields
        let rh = get("/health");
        assert!(rh.starts_with("HTTP/1.1 200 OK"), "{rh}");
        let jh = parse_json(&rh[rh.find("\r\n\r\n").unwrap() + 4..]).unwrap();

        th.join().unwrap();
        (c1, c2, jh)
    };

    let (cold1, cold2, health_cold) = run_server(&["--prefix-cache-mb", "0"]);
    let (warm1, warm2, health_warm) = run_server(&["--prefix-cache-mb", "64"]);

    assert_eq!(warm1, cold1, "turn-1 output must match with prefix cache enabled vs disabled");
    assert_eq!(warm2, cold2, "turn-2 output must match with prefix cache enabled vs disabled");

    // Existing /health fields preserved
    assert_eq!(health_warm.get("backend").and_then(JsonValue::as_str), Some("cpu"));
    assert_eq!(health_warm.get("family").and_then(JsonValue::as_str), Some("qwen3_moe"));
    assert_eq!(health_warm.get("max_context").and_then(JsonValue::as_usize), Some(256));

    // Prefix cache stats: warm server must have hit and saved prefill tokens; cold server must have 0 hits/saved
    let warm_hits = health_warm.get("prefix_cache_hits").and_then(JsonValue::as_usize).unwrap();
    let warm_saved = health_warm.get("saved_prefill_tokens").and_then(JsonValue::as_usize).unwrap();
    assert!(warm_hits >= 1, "expected prefix_cache_hits >= 1, got {warm_hits} (health={health_warm:?})");
    assert!(warm_saved > 0, "expected saved_prefill_tokens > 0, got {warm_saved} (health={health_warm:?})");

    let cold_hits = health_cold.get("prefix_cache_hits").and_then(JsonValue::as_usize).unwrap();
    let cold_saved = health_cold.get("saved_prefill_tokens").and_then(JsonValue::as_usize).unwrap();
    assert_eq!(cold_hits, 0);
    assert_eq!(cold_saved, 0);
}

#[test]
fn deepseek_v4_cli_sft_dpo_and_grpo_e2e() {
    let d = tmp("dsv4_train_e2e");
    let hf_dir = d.join("v4_hf");
    let hsfq = d.join("v4_mxfp4.hsfq");

    // 1. fixture --deepseek-v4
    super::cmd_moe(&[
        "fixture".into(),
        "--deepseek-v4".into(),
        "--out".into(),
        hf_dir.display().to_string(),
        "--seed".into(),
        "23".into(),
    ])
    .unwrap();

    // 2. convert --quant mxfp4
    super::cmd_moe(&[
        "convert".into(),
        "--model".into(),
        hf_dir.display().to_string(),
        "--out".into(),
        hsfq.display().to_string(),
        "--quant".into(),
        "mxfp4".into(),
    ])
    .unwrap();
    assert!(hsfq.is_file());

    // 3. SFT (with --devices 0,1 GPipe layer sharding) -> loss decreases & saves adapter
    let sft_data = d.join("sft.jsonl");
    {
        let mut f = std::fs::File::create(&sft_data).unwrap();
        for (q, a) in [("one", "1"), ("two", "2"), ("three", "3"), ("four", "4")] {
            writeln!(f, r#"{{"messages":[{{"role":"user","content":"{q}"}},{{"role":"assistant","content":"{a}"}}]}}"#).unwrap();
        }
    }
    let sft_out = d.join("sft_out");
    super::cmd_moe(&[
        "sft".into(),
        "--backend".into(),
        "cpu".into(),
        "--model".into(),
        hsfq.display().to_string(),
        "--devices".into(),
        "0,1".into(),
        "--data".into(),
        sft_data.display().to_string(),
        "--out".into(),
        sft_out.display().to_string(),
        "--lora-r".into(),
        "4".into(),
        "--lora-alpha".into(),
        "8".into(),
        "--lr".into(),
        "2e-2".into(),
        "--min-lr".into(),
        "2e-2".into(),
        "--warmup".into(),
        "0".into(),
        "--steps".into(),
        "6".into(),
        "--batch".into(),
        "2".into(),
        "--seq".into(),
        "48".into(),
    ])
    .unwrap();
    assert!(sft_out.join("adapter_model.safetensors").is_file());
    assert!(sft_out.join("adapter_config.json").is_file());
    let sft_metrics = std::fs::read_to_string(sft_out.join("metrics.jsonl")).unwrap();
    let sft_losses: Vec<f64> = sft_metrics
        .lines()
        .filter_map(|l| parse_json(l).ok())
        .filter_map(|j| j.get("loss").and_then(JsonValue::as_f64))
        .collect();
    assert_eq!(sft_losses.len(), 6);
    assert!(
        *sft_losses.last().unwrap() < sft_losses[0],
        "DeepSeek-V4 CLI SFT loss did not decrease: {:?}",
        sft_losses
    );

    // 4. DPO (with --devices 0,1 GPipe layer sharding) -> margin increases & saves adapter
    let dpo_data = d.join("dpo.jsonl");
    {
        let mut f = std::fs::File::create(&dpo_data).unwrap();
        for (q, c, r) in [("color?", "blue", "zzz"), ("animal?", "cat", "qqq")] {
            writeln!(f, r#"{{"prompt":"{q}","chosen":"{c}","rejected":"{r}"}}"#).unwrap();
        }
    }
    let dpo_out = d.join("dpo_out");
    super::cmd_moe(&[
        "dpo".into(),
        "--backend".into(),
        "cpu".into(),
        "--model".into(),
        hsfq.display().to_string(),
        "--devices".into(),
        "0,1".into(),
        "--data".into(),
        dpo_data.display().to_string(),
        "--out".into(),
        dpo_out.display().to_string(),
        "--lora-r".into(),
        "4".into(),
        "--lora-alpha".into(),
        "8".into(),
        "--lr".into(),
        "2e-2".into(),
        "--min-lr".into(),
        "2e-2".into(),
        "--warmup".into(),
        "0".into(),
        "--steps".into(),
        "6".into(),
        "--pairs".into(),
        "1".into(),
        "--seq".into(),
        "48".into(),
        "--beta".into(),
        "0.2".into(),
    ])
    .unwrap();
    assert!(dpo_out.join("adapter_model.safetensors").is_file());
    let dpo_metrics = std::fs::read_to_string(dpo_out.join("metrics.jsonl")).unwrap();
    let dpo_margins: Vec<f64> = dpo_metrics
        .lines()
        .filter_map(|l| parse_json(l).ok())
        .filter_map(|j| j.get("margin").and_then(JsonValue::as_f64))
        .collect();
    assert_eq!(dpo_margins.len(), 6);
    assert!(
        *dpo_margins.last().unwrap() > dpo_margins[0] + 0.05,
        "DeepSeek-V4 CLI DPO margin did not increase: {:?}",
        dpo_margins
    );

    // 5. GRPO (with --devices 0,1 GPipe layer sharding) -> completes & saves adapter
    let grpo_prompts = d.join("prompts.jsonl");
    {
        let mut f = std::fs::File::create(&grpo_prompts).unwrap();
        writeln!(f, r#"{{"prompt":"pick a","answer":"a"}}"#).unwrap();
        writeln!(f, r#"{{"prompt":"pick b","answer":"b"}}"#).unwrap();
    }
    let grpo_out = d.join("grpo_out");
    super::cmd_moe(&[
        "grpo".into(),
        "--backend".into(),
        "cpu".into(),
        "--model".into(),
        hsfq.display().to_string(),
        "--devices".into(),
        "0,1".into(),
        "--prompts".into(),
        grpo_prompts.display().to_string(),
        "--out".into(),
        grpo_out.display().to_string(),
        "--reward".into(),
        "exact".into(),
        "--lora-r".into(),
        "4".into(),
        "--lora-alpha".into(),
        "8".into(),
        "--lr".into(),
        "2e-2".into(),
        "--min-lr".into(),
        "2e-2".into(),
        "--warmup".into(),
        "0".into(),
        "--steps".into(),
        "2".into(),
        "--prompts-per-step".into(),
        "1".into(),
        "--group".into(),
        "2".into(),
        "--max-new".into(),
        "3".into(),
        "--beta".into(),
        "0.02".into(),
        "--no-think".into(),
    ])
    .unwrap();
    assert!(grpo_out.join("adapter_model.safetensors").is_file());
    assert!(grpo_out.join("metrics.jsonl").is_file());

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn serve_multi_lora_hot_swap_http_e2e() {
    let dir = tmp("multi_lora_serve");
    let cfg = super::engine::model_config(&fixture_dir()).unwrap();
    let lc = helium_moe::LoraConfig {
        r: 8,
        alpha: 16.0,
        targets: helium_moe::LoraTargets::default(),
        rslora: false,
    };
    let make_adapter = |seed: u64, scale: f32| -> helium_moe::LoraSet {
        let mut set = helium_moe::LoraSet::new(&cfg, lc.clone(), seed);
        let mut rng = helium_core::Rng::new(seed ^ 0xA5A5_5A5A);
        set.for_each_mut(|_, a| {
            for x in &mut a.b {
                *x = (rng.next_f32() * 2.0 - 1.0) * scale;
            }
        });
        set
    };
    let path_a = dir.join("a.safetensors");
    let path_b = dir.join("b.safetensors");
    make_adapter(101, 0.35).save(&path_a, None).unwrap();
    make_adapter(202, 0.35).save(&path_b, None).unwrap();

    // Verify repeatable --adapters parsing as well as comma-separated form.
    let rep_args = args(&[
        "--adapters",
        &format!("a={}", path_a.display()),
        "--adapters",
        &format!("b={}", path_b.display()),
    ]);
    let parsed_rep = super::parse_adapters(&rep_args).unwrap();
    assert_eq!(parsed_rep.len(), 2);
    assert_eq!(parsed_rep[0].0, "a");
    assert_eq!(parsed_rep[1].0, "b");

    let adapters_arg = format!("a={},b={}", path_a.display(), path_b.display());
    let a = args(&[
        "--max-ctx",
        "200",
        "--max-batch",
        "4",
        "--stream-chunk",
        "4",
        "--max-seq",
        "64",
        "--kv-f32",
        "--model-id",
        "tiny-moe",
        "--adapters",
        &adapters_arg,
    ]);
    let (engine, _worker) = start_serve_engine(&a).unwrap();
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap().to_string();
    // 7 sequential requests + 3 concurrent requests = 10 total
    let th = std::thread::spawn(move || super::serve::serve_moe_engine_listener(l, engine, Some(10)).unwrap());

    let get = |path: &str| -> String {
        let mut s = std::net::TcpStream::connect(&addr).unwrap();
        s.write_all(format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes()).unwrap();
        let mut o = String::new();
        s.read_to_string(&mut o).unwrap();
        o
    };
    let post = |path: &str, body: &str| -> String {
        let mut s = std::net::TcpStream::connect(&addr).unwrap();
        s.write_all(
            format!(
                "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .unwrap();
        let mut o = String::new();
        s.read_to_string(&mut o).unwrap();
        o
    };
    let chat_content = |model: &str| -> String {
        let body = format!(
            r#"{{"model":"{model}","messages":[{{"role":"user","content":"multi lora routing test prompt"}}],"max_tokens":12,"temperature":0,"chat_template_kwargs":{{"enable_thinking":false}}}}"#
        );
        let r = post("/v1/chat/completions", &body);
        assert!(r.starts_with("HTTP/1.1 200 OK"), "model={model}: {r}");
        let j = parse_json(&r[r.find("\r\n\r\n").unwrap() + 4..]).unwrap();
        assert_eq!(j.get("model").and_then(JsonValue::as_str), Some(model));
        j.get("choices").and_then(JsonValue::as_arr).unwrap()[0]
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(JsonValue::as_str)
            .unwrap()
            .to_string()
    };

    // 1. GET /v1/models lists base model + qualified and unqualified adapter IDs
    let r_models = get("/v1/models");
    assert!(r_models.starts_with("HTTP/1.1 200 OK"), "{r_models}");
    let jm = parse_json(&r_models[r_models.find("\r\n\r\n").unwrap() + 4..]).unwrap();
    let model_ids: Vec<String> = jm
        .get("data")
        .and_then(JsonValue::as_arr)
        .unwrap()
        .iter()
        .filter_map(|m| m.get("id").and_then(JsonValue::as_str).map(|s| s.to_string()))
        .collect();
    for expected in ["tiny-moe", "tiny-moe:a", "a", "tiny-moe:b", "b"] {
        assert!(model_ids.iter().any(|id| id == expected), "missing '{expected}' in /v1/models: {model_ids:?}");
    }

    // 2. Sequential routing across base, a, b, tiny-moe:a, base:b
    let out_base = chat_content("base");
    let out_a_1 = chat_content("a");
    let out_b_1 = chat_content("b");
    let out_a_2 = chat_content("tiny-moe:a");
    let out_b_2 = chat_content("base:b");

    assert_eq!(out_a_1, out_a_2, "adapter 'a' must be deterministic across 'a' and 'tiny-moe:a'");
    assert_eq!(out_b_1, out_b_2, "adapter 'b' must be deterministic across 'b' and 'base:b'");
    assert_ne!(out_a_1, out_b_1, "adapter 'a' and 'b' must produce distinct outputs");
    assert_ne!(out_a_1, out_base, "adapter 'a' and base must produce distinct outputs");
    assert_ne!(out_b_1, out_base, "adapter 'b' and base must produce distinct outputs");

    // 3. Unknown model returns 400 Bad Request
    let r_bad = post(
        "/v1/chat/completions",
        r#"{"model":"does-not-exist","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0}"#,
    );
    assert!(r_bad.starts_with("HTTP/1.1 400 Bad Request"), "{r_bad}");

    // 4. Concurrent requests targeting "a", "b", and "base" must never mix LoRA weights
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(3));
    let concurrent_models = ["a", "b", "base"];
    let handles: Vec<_> = concurrent_models
        .into_iter()
        .map(|m| {
            let addr = addr.clone();
            let bar = std::sync::Arc::clone(&barrier);
            std::thread::spawn(move || {
                bar.wait();
                let body = format!(
                    r#"{{"model":"{m}","messages":[{{"role":"user","content":"multi lora routing test prompt"}}],"max_tokens":12,"temperature":0,"chat_template_kwargs":{{"enable_thinking":false}}}}"#
                );
                let mut s = std::net::TcpStream::connect(&addr).unwrap();
                s.write_all(
                    format!(
                        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .unwrap();
                let mut o = String::new();
                s.read_to_string(&mut o).unwrap();
                assert!(o.starts_with("HTTP/1.1 200 OK"), "concurrent model={m}: {o}");
                let j = parse_json(&o[o.find("\r\n\r\n").unwrap() + 4..]).unwrap();
                j.get("choices").and_then(JsonValue::as_arr).unwrap()[0]
                    .get("message")
                    .and_then(|msg| msg.get("content"))
                    .and_then(JsonValue::as_str)
                    .unwrap()
                    .to_string()
            })
        })
        .collect();
    let conc_outs: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(conc_outs[0], out_a_1, "concurrent 'a' diverged from sequential 'a'");
    assert_eq!(conc_outs[1], out_b_1, "concurrent 'b' diverged from sequential 'b'");
    assert_eq!(conc_outs[2], out_base, "concurrent 'base' diverged from sequential 'base'");

    th.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v4_serve_multi_lora_and_vision_image_url_e2e() {
    use helium_core::vision::{encode_base64, RgbImage, VisionConfig, VisionEncoder};
    use helium_moe::deepseek_gpu::DeepSeekV4BackendRunner;
    use helium_moe::gpu::HostBackend;

    let dir = tmp("deepseek_v4_multi_lora_vision_serve");
    let hf_dir = dir.join("v4_hf");
    let hsfq = dir.join("v4_mxfp4.hsfq");
    let path_a = dir.join("adapter_a.safetensors");
    let path_b = dir.join("adapter_b.safetensors");
    let vision_path = dir.join("vision.safetensors");

    // 1. Create tiny DeepSeek-V4 fixture + MXFP4 .hsfq
    super::write_deepseek_v4_fixture(&hf_dir, 41).unwrap();
    super::cmd_moe(&[
        "convert".into(),
        "--model".into(),
        hf_dir.display().to_string(),
        "--out".into(),
        hsfq.display().to_string(),
        "--quant".into(),
        "mxfp4".into(),
    ])
    .unwrap();
    assert!(hsfq.is_file());

    // 2. Create 2 distinct non-zero DeepSeek-V4 LoRA adapters
    let mut runner = DeepSeekV4BackendRunner::load_hsfq(HostBackend::new(1), &hsfq).unwrap();
    let lm_dim = runner.cfg.hidden_size;
    let save_v4_adapter = |runner: &mut DeepSeekV4BackendRunner<HostBackend>, seed: u64, scale: f32, out: &std::path::Path| {
        runner.init_lora(4, 8.0, seed);
        let mut rng = helium_core::Rng::new(seed ^ 0x5A5A_A5A5);
        if let Some(ref mut lora) = runner.lora {
            for l in &mut lora.layers {
                for opt in [&mut l.q_a, &mut l.q_b, &mut l.kv_a, &mut l.o_b] {
                    if let Some(ad) = opt.as_mut() {
                        for x in &mut ad.b {
                            *x = (rng.next_f32() * 2.0 - 1.0) * scale;
                        }
                    }
                }
            }
        }
        runner.save_lora(out).unwrap();
    };
    save_v4_adapter(&mut runner, 101, 0.55, &path_a);
    save_v4_adapter(&mut runner, 202, 0.55, &path_b);
    drop(runner);

    // 3. Save a tiny VisionEncoder safetensors file matching lm_dim
    let mut vcfg = VisionConfig::tiny_fixture();
    vcfg.lm_hidden_size = lm_dim;
    let venc = VisionEncoder::new(vcfg, 77).unwrap();
    venc.save_safetensors(&vision_path).unwrap();

    // 4. Spin up `start_deepseek_serve_engine` + `serve_deepseek_engine_listener`
    let adapters_arg = format!("a={},b={}", path_a.display(), path_b.display());
    let a = Args(vec![
        "--model".into(),
        hsfq.display().to_string(),
        "--tokenizer".into(),
        hf_dir.display().to_string(),
        "--model-id".into(),
        "ds-v4-mxfp4".into(),
        "--max-ctx".into(),
        "256".into(),
        "--adapters".into(),
        adapters_arg,
        "--vision-weights".into(),
        vision_path.display().to_string(),
    ]);
    let engine = super::start_deepseek_serve_engine(&a).unwrap();
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap().to_string();
    // 9 HTTP requests: /v1/models, /health, base, a, b, ds-v4-mxfp4:a, base:b, bad-model, vision image_url
    let th = std::thread::spawn(move || super::serve::serve_deepseek_engine_listener(l, engine, Some(9)).unwrap());

    let get = |path: &str| -> String {
        let mut s = std::net::TcpStream::connect(&addr).unwrap();
        s.write_all(format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes()).unwrap();
        let mut o = String::new();
        s.read_to_string(&mut o).unwrap();
        o
    };
    let post = |path: &str, body: &str| -> String {
        let mut s = std::net::TcpStream::connect(&addr).unwrap();
        s.write_all(
            format!(
                "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .unwrap();
        let mut o = String::new();
        s.read_to_string(&mut o).unwrap();
        o
    };

    // 5. GET /v1/models lists base + both adapters
    let r_models = get("/v1/models");
    assert!(r_models.starts_with("HTTP/1.1 200 OK"), "{r_models}");
    let jm = parse_json(&r_models[r_models.find("\r\n\r\n").unwrap() + 4..]).unwrap();
    let model_ids: Vec<String> = jm
        .get("data")
        .and_then(JsonValue::as_arr)
        .unwrap()
        .iter()
        .filter_map(|m| m.get("id").and_then(JsonValue::as_str).map(|s| s.to_string()))
        .collect();
    for expected in ["ds-v4-mxfp4", "ds-v4-mxfp4:a", "a", "ds-v4-mxfp4:b", "b"] {
        assert!(model_ids.iter().any(|id| id == expected), "missing '{expected}' in /v1/models: {model_ids:?}");
    }

    // 6. GET /health reports adapters + vision=true
    let r_health = get("/health");
    assert!(r_health.starts_with("HTTP/1.1 200 OK"), "{r_health}");
    let jh = parse_json(&r_health[r_health.find("\r\n\r\n").unwrap() + 4..]).unwrap();
    assert_eq!(jh.get("vision").and_then(JsonValue::as_bool), Some(true));

    // 7. Per-request adapter routing across base, a, b, ds-v4-mxfp4:a, base:b
    let chat_content = |model: &str| -> String {
        let body = format!(
            r#"{{"model":"{model}","messages":[{{"role":"user","content":"deepseek v4 multi lora routing"}}],"max_tokens":10,"temperature":0,"chat_template_kwargs":{{"enable_thinking":false}}}}"#
        );
        let r = post("/v1/chat/completions", &body);
        assert!(r.starts_with("HTTP/1.1 200 OK"), "model={model}: {r}");
        let j = parse_json(&r[r.find("\r\n\r\n").unwrap() + 4..]).unwrap();
        assert_eq!(j.get("model").and_then(JsonValue::as_str), Some(model));
        j.get("choices").and_then(JsonValue::as_arr).unwrap()[0]
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(JsonValue::as_str)
            .unwrap()
            .to_string()
    };

    let out_base = chat_content("base");
    let out_a_1 = chat_content("a");
    let out_b_1 = chat_content("b");
    let out_a_2 = chat_content("ds-v4-mxfp4:a");
    let out_b_2 = chat_content("base:b");
    assert_eq!(out_a_1, out_a_2, "DeepSeek-V4 adapter 'a' must be deterministic");
    assert_eq!(out_b_1, out_b_2, "DeepSeek-V4 adapter 'b' must be deterministic");
    assert_ne!(out_a_1, out_b_1, "DeepSeek-V4 adapter 'a' and 'b' must produce distinct outputs");
    assert_ne!(out_a_1, out_base, "DeepSeek-V4 adapter 'a' and base must produce distinct outputs");
    assert_ne!(out_b_1, out_base, "DeepSeek-V4 adapter 'b' and base must produce distinct outputs");

    // 8. Unknown model returns 400
    let r_bad = post(
        "/v1/chat/completions",
        r#"{"model":"nonexistent-adapter","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0}"#,
    );
    assert!(r_bad.starts_with("HTTP/1.1 400 Bad Request"), "{r_bad}");

    // 9. OpenAI multimodal `image_url` (BMP data-URI) request returns HTTP 200
    let mut pixels = Vec::with_capacity(4 * 4 * 3);
    for y in 0..4 {
        for x in 0..4 {
            pixels.push((x * 60) as u8);
            pixels.push((y * 60) as u8);
            pixels.push(180u8);
        }
    }
    let img = RgbImage::new(4, 4, pixels).unwrap();
    let data_uri = format!("data:image/bmp;base64,{}", encode_base64(&img.to_bmp()));
    let vis_body = format!(
        r#"{{"model":"a","messages":[{{"role":"user","content":[{{"type":"text","text":"Describe this image."}},{{"type":"image_url","image_url":{{"url":"{data_uri}","detail":"auto"}}}}]}}],"max_tokens":8,"temperature":0,"chat_template_kwargs":{{"enable_thinking":false}}}}"#
    );
    let r_vis = post("/v1/chat/completions", &vis_body);
    assert!(r_vis.starts_with("HTTP/1.1 200 OK"), "vision request failed: {r_vis}");
    let jv = parse_json(&r_vis[r_vis.find("\r\n\r\n").unwrap() + 4..]).unwrap();
    assert_eq!(jv.get("model").and_then(JsonValue::as_str), Some("a"));
    assert!(
        jv.get("choices")
            .and_then(JsonValue::as_arr)
            .and_then(|arr| arr.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(JsonValue::as_str)
            .is_some(),
        "missing assistant content in vision response: {r_vis}"
    );

    th.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn serve_moe_and_deepseek_responses_api_streaming_and_non_streaming() {
    // 1. Qwen3-MoE via serve_moe_engine_listener
    let a = args(&["--max-ctx", "256", "--stream-chunk", "3", "--max-seq", "64", "--model-id", "tiny-moe"]);
    let (engine, _worker) = start_serve_engine(&a).unwrap();
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap().to_string();
    let th = std::thread::spawn(move || super::serve::serve_moe_engine_listener(l, engine, Some(3)).unwrap());

    let post = |target_addr: &str, path: &str, body: &str| -> String {
        let mut s = std::net::TcpStream::connect(target_addr).unwrap();
        s.write_all(
            format!(
                "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .unwrap();
        let mut o = String::new();
        s.read_to_string(&mut o).unwrap();
        o
    };

    // 1a. Non-streaming JSON POST /v1/responses
    let r_json = post(
        &addr,
        "/v1/responses",
        r#"{"model":"tiny-moe","instructions":"You are concise.","input":"hello","max_output_tokens":6,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#,
    );
    assert!(r_json.starts_with("HTTP/1.1 200 OK"), "{r_json}");
    let j = parse_json(&r_json[r_json.find("\r\n\r\n").unwrap() + 4..]).unwrap();
    assert_eq!(j.get("object").and_then(JsonValue::as_str), Some("response"));
    assert_eq!(j.get("status").and_then(JsonValue::as_str), Some("completed"));
    assert_eq!(j.get("model").and_then(JsonValue::as_str), Some("tiny-moe"));
    assert!(j.get("output").and_then(JsonValue::as_arr).is_some_and(|arr| !arr.is_empty()));
    let u = j.get("usage").unwrap();
    assert!(u.get("input_tokens").and_then(JsonValue::as_usize).unwrap() > 0);
    assert!((1..=6).contains(&u.get("output_tokens").and_then(JsonValue::as_usize).unwrap()));

    // 1b. Streaming SSE POST /v1/responses
    let r_sse = post(
        &addr,
        "/v1/responses",
        r#"{"model":"tiny-moe","stream":true,"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"hello"}]}],"max_output_tokens":6,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#,
    );
    assert!(r_sse.starts_with("HTTP/1.1 200 OK"), "{r_sse}");
    assert!(r_sse.contains("text/event-stream"), "{r_sse}");
    assert!(r_sse.contains("event: response.created"), "{r_sse}");
    assert!(r_sse.contains("event: response.output_item.added"), "{r_sse}");
    assert!(r_sse.contains("event: response.content_part.added"), "{r_sse}");
    assert!(r_sse.contains("event: response.output_text.done"), "{r_sse}");
    assert!(r_sse.contains("event: response.content_part.done"), "{r_sse}");
    assert!(r_sse.contains("event: response.output_item.done"), "{r_sse}");
    assert!(r_sse.contains("event: response.completed"), "{r_sse}");

    // 1c. /v1/v1/responses path normalization
    let r_norm = post(
        &addr,
        "/v1/v1/responses",
        r#"{"model":"tiny-moe","input":"hi","max_output_tokens":4,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#,
    );
    assert!(r_norm.starts_with("HTTP/1.1 200 OK"), "{r_norm}");
    let jn = parse_json(&r_norm[r_norm.find("\r\n\r\n").unwrap() + 4..]).unwrap();
    assert_eq!(jn.get("object").and_then(JsonValue::as_str), Some("response"));
    th.join().unwrap();

    // 2. DeepSeek via serve_deepseek_engine_listener
    let ds_dir = tmp("ds_responses_api");
    super::cmd_moe(&[
        "fixture".into(),
        "--deepseek".into(),
        "--out".into(),
        ds_dir.display().to_string(),
        "--seed".into(),
        "7".into(),
    ])
    .unwrap();
    let ds_args = Args(vec![
        "--model".into(),
        ds_dir.display().to_string(),
        "--model-id".into(),
        "tiny-ds-resp".into(),
        "--max-ctx".into(),
        "256".into(),
    ]);
    let ds_engine = super::start_deepseek_serve_engine(&ds_args).unwrap();
    let l2 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr2 = l2.local_addr().unwrap().to_string();
    let th2 = std::thread::spawn(move || super::serve::serve_deepseek_engine_listener(l2, ds_engine, Some(2)).unwrap());

    let ds_json = post(
        &addr2,
        "/v1/responses",
        r#"{"model":"tiny-ds-resp","input":"hello","max_output_tokens":5,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#,
    );
    assert!(ds_json.starts_with("HTTP/1.1 200 OK"), "{ds_json}");
    let jds = parse_json(&ds_json[ds_json.find("\r\n\r\n").unwrap() + 4..]).unwrap();
    assert_eq!(jds.get("object").and_then(JsonValue::as_str), Some("response"));
    assert_eq!(jds.get("model").and_then(JsonValue::as_str), Some("tiny-ds-resp"));

    let ds_sse = post(
        &addr2,
        "/v1/v1/responses",
        r#"{"model":"tiny-ds-resp","stream":true,"input":"hello","max_output_tokens":5,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}"#,
    );
    assert!(ds_sse.starts_with("HTTP/1.1 200 OK"), "{ds_sse}");
    assert!(ds_sse.contains("event: response.completed"), "{ds_sse}");

    th2.join().unwrap();
    let _ = std::fs::remove_dir_all(&ds_dir);
}

#[test]
fn gemma_cli_full_e2e_convert_plan_eval_generate_serve_sft_dpo_grpo() {
    let d = tmp("gemma4_cli_e2e");
    let hf_dir = d.join("g4_moe_hf");
    let hsfq = d.join("g4_moe.hsfq");

    // 1. fixture --gemma4-moe
    super::cmd_moe(&[
        "fixture".into(),
        "--gemma4-moe".into(),
        "--out".into(),
        hf_dir.display().to_string(),
        "--seed".into(),
        "17".into(),
    ])
    .unwrap();
    assert!(super::is_gemma_dir(&hf_dir));

    // 2. convert -> MXFP4 .hsfq
    super::cmd_moe(&[
        "convert".into(),
        "--model".into(),
        hf_dir.display().to_string(),
        "--out".into(),
        hsfq.display().to_string(),
        "--quant".into(),
        "mxfp4".into(),
    ])
    .unwrap();
    assert!(hsfq.is_file());
    assert!(super::is_gemma_dir(&hsfq));

    // 3. inspect & plan (both .hsfq and official preset)
    super::cmd_moe(&["inspect".into(), "--model".into(), hsfq.display().to_string()]).unwrap();
    super::cmd_moe(&[
        "plan".into(),
        "--preset".into(),
        "gemma-4-26b-a4b".into(),
        "--quant".into(),
        "mxfp4".into(),
        "--gpu-mem-gb".into(),
        "32".into(),
        "--seq".into(),
        "4096".into(),
    ])
    .unwrap();

    // 4. eval (--text and --prompt) & generate
    let txt_path = d.join("eval.txt");
    std::fs::write(&txt_path, "hello gemma four moe world hello gemma").unwrap();
    super::cmd_moe(&[
        "eval".into(),
        "--backend".into(),
        "cpu".into(),
        "--model".into(),
        hsfq.display().to_string(),
        "--text".into(),
        txt_path.display().to_string(),
        "--ctx".into(),
        "32".into(),
        "--prompt".into(),
        "hello".into(),
        "--max-new".into(),
        "4".into(),
    ])
    .unwrap();
    super::cmd_moe(&[
        "generate".into(),
        "--backend".into(),
        "cpu".into(),
        "--model".into(),
        hsfq.display().to_string(),
        "--prompt".into(),
        "hello".into(),
        "--max-new".into(),
        "4".into(),
        "--temperature".into(),
        "0".into(),
    ])
    .unwrap();

    // 5. SFT -> adapter_model.safetensors (single-device + 2-device GPipe)
    let sft_data = d.join("sft.jsonl");
    std::fs::write(
        &sft_data,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"hello world\"}]}\n\
         {\"messages\":[{\"role\":\"user\",\"content\":\"bye\"},{\"role\":\"assistant\",\"content\":\"goodbye friend\"}]}\n",
    )
    .unwrap();
    let sft_out = d.join("sft_out");
    super::cmd_moe(&[
        "sft".into(),
        "--backend".into(),
        "cpu".into(),
        "--model".into(),
        hsfq.display().to_string(),
        "--data".into(),
        sft_data.display().to_string(),
        "--out".into(),
        sft_out.display().to_string(),
        "--steps".into(),
        "2".into(),
        "--batch".into(),
        "1".into(),
        "--seq".into(),
        "48".into(),
        "--lora-r".into(),
        "4".into(),
        "--devices".into(),
        "0,1".into(),
    ])
    .unwrap();
    let adapter_path = sft_out.join("adapter_model.safetensors");
    assert!(adapter_path.is_file());

    // 6. DPO
    let dpo_data = d.join("dpo.jsonl");
    std::fs::write(
        &dpo_data,
        "{\"prompt\":\"hi\",\"chosen\":\"hello\",\"rejected\":\"bad\"}\n",
    )
    .unwrap();
    let dpo_out = d.join("dpo_out");
    super::cmd_moe(&[
        "dpo".into(),
        "--backend".into(),
        "cpu".into(),
        "--model".into(),
        hsfq.display().to_string(),
        "--data".into(),
        dpo_data.display().to_string(),
        "--out".into(),
        dpo_out.display().to_string(),
        "--steps".into(),
        "1".into(),
        "--pairs".into(),
        "1".into(),
        "--seq".into(),
        "48".into(),
        "--lora-r".into(),
        "4".into(),
    ])
    .unwrap();
    assert!(dpo_out.join("adapter_model.safetensors").is_file());

    // 7. GRPO
    let grpo_prompts = d.join("grpo.jsonl");
    std::fs::write(&grpo_prompts, "{\"prompt\":\"hi\",\"answer\":\"hello\"}\n").unwrap();
    let grpo_out = d.join("grpo_out");
    super::cmd_moe(&[
        "grpo".into(),
        "--backend".into(),
        "cpu".into(),
        "--model".into(),
        hsfq.display().to_string(),
        "--prompts".into(),
        grpo_prompts.display().to_string(),
        "--out".into(),
        grpo_out.display().to_string(),
        "--steps".into(),
        "1".into(),
        "--prompts-per-step".into(),
        "1".into(),
        "--group".into(),
        "2".into(),
        "--max-new".into(),
        "4".into(),
        "--lora-r".into(),
        "4".into(),
    ])
    .unwrap();
    assert!(grpo_out.join("adapter_model.safetensors").is_file());

    // 8. Serve with multi-LoRA adapter hot-swapping & /v1/chat/completions
    let serve_args = Args(vec![
        "--backend".into(),
        "cpu".into(),
        "--model".into(),
        hsfq.display().to_string(),
        "--model-id".into(),
        "tiny-gemma4".into(),
        "--adapters".into(),
        format!("tuned={}", adapter_path.display()),
        "--max-ctx".into(),
        "128".into(),
    ]);
    let engine = super::start_deepseek_serve_engine(&serve_args).unwrap();
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap().to_string();
    let th = std::thread::spawn(move || super::serve::serve_deepseek_engine_listener(l, engine, Some(2)).unwrap());
    let post = |path: &str, body: &str| -> String {
        let mut s = std::net::TcpStream::connect(&addr).unwrap();
        s.write_all(
            format!(
                "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .unwrap();
        let mut o = String::new();
        s.read_to_string(&mut o).unwrap();
        o
    };
    let r_base = post(
        "/v1/chat/completions",
        r#"{"model":"tiny-gemma4","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0}"#,
    );
    assert!(r_base.starts_with("HTTP/1.1 200 OK"), "{r_base}");
    let r_tuned = post(
        "/v1/chat/completions",
        r#"{"model":"tiny-gemma4:tuned","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0}"#,
    );
    assert!(r_tuned.starts_with("HTTP/1.1 200 OK"), "{r_tuned}");
    th.join().unwrap();

    // 9. Verify ThinkSplitter handles Gemma 4 <|channel>thought\n...<channel|> streaming chunks
    let mut sp = super::chat::ThinkSplitter::new(false, true);
    let mut pieces = sp.feed("<|chan");
    pieces.extend(sp.feed("nel>thought\nstep 1"));
    pieces.extend(sp.feed("<chan"));
    pieces.extend(sp.feed("nel|>\nfinal answer"));
    pieces.extend(sp.finish());
    let r_txt: String = pieces.iter().filter(|(r, _)| *r).map(|(_, s)| s.as_str()).collect();
    let c_txt: String = pieces.iter().filter(|(r, _)| !*r).map(|(_, s)| s.as_str()).collect();
    assert_eq!(r_txt, "step 1");
    assert_eq!(c_txt, "final answer");

    let _ = std::fs::remove_dir_all(&d);
}
