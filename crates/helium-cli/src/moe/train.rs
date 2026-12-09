//! SFT / DPO / GRPO training loops for Qwen3-MoE QLoRA (generic over the device backend).

use super::algo::{dpo_pair, group_advantages, grpo_loss_masked, lr_at, row_sums, GrpoConfig, SplitMix};
use super::chat::{ChatTemplate, Msg};
use super::data::{example_row, pack_examples, pad_rows, DpoPair, Example, GrpoPrompt, RowBatch};
use super::engine::Engine;
use super::reward::{Reward, RewardSample, ToolInput, ToolReply, ToolRunner};
use helium_core::SamplerConfig;
use helium_moe::gpu::{AdamWConfig, Backend, Batch, Input, PipeLoss, TokenLoss};
use helium_moe::LoraSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Optimizer / schedule / checkpoint settings shared by the three trainers.
#[derive(Clone, Debug)]
pub struct OptCfg {
    pub steps: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub warmup: usize,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub log_every: usize,
    pub save_every: usize,
    pub out_dir: Option<PathBuf>,
    pub base_model_name: String,
    pub seed: u64,
}

impl Default for OptCfg {
    fn default() -> Self {
        Self {
            steps: 100,
            lr: 1e-4,
            min_lr: 1e-5,
            warmup: 0,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
            beta1: 0.9,
            beta2: 0.999,
            log_every: 1,
            save_every: 0,
            out_dir: None,
            base_model_name: "base".into(),
            seed: 0,
        }
    }
}

impl OptCfg {
    fn adam(&self, step: usize) -> AdamWConfig {
        AdamWConfig {
            lr: lr_at(step, self.steps, self.warmup, self.lr, self.min_lr),
            beta1: self.beta1,
            beta2: self.beta2,
            eps: 1e-8,
            weight_decay: self.weight_decay,
            max_grad_norm: self.max_grad_norm,
        }
    }
}

/// Appends JSON lines to `<out_dir>/metrics.jsonl` and prints them.
pub struct Metrics {
    f: Option<std::fs::File>,
    tag: &'static str,
}

impl Metrics {
    pub fn new(out: Option<&Path>, tag: &'static str) -> Result<Self, String> {
        let f = match out {
            Some(d) => {
                std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
                Some(std::fs::OpenOptions::new().create(true).append(true).open(d.join("metrics.jsonl")).map_err(|e| e.to_string())?)
            }
            None => None,
        };
        Ok(Self { f, tag })
    }
    pub fn log(&mut self, fields: &[(&str, f64)], print: bool) {
        let body: Vec<String> = fields.iter().map(|(k, v)| if v.is_finite() { format!("\"{k}\":{v}") } else { format!("\"{k}\":null") }).collect();
        if let Some(f) = &mut self.f {
            let _ = writeln!(f, "{{\"phase\":\"{}\",{}}}", self.tag, body.join(","));
        }
        if print {
            let txt: Vec<String> = fields
                .iter()
                .map(|(k, v)| if v.fract() == 0.0 && v.abs() < 1e9 { format!("{k}={v}") } else { format!("{k}={v:.5}") })
                .collect();
            println!("[{}] {}", self.tag, txt.join(" "));
        }
    }
}

fn save_ckpt<B: Backend>(eng: &Engine<B>, o: &OptCfg, step: usize) -> Result<(), String> {
    if let Some(d) = &o.out_dir {
        let p = d.join(format!("checkpoint-{step}.safetensors"));
        eng.model.save_adapter(&p)?;
        println!("[moe] saved {}", p.display());
    }
    Ok(())
}

fn save_final<B: Backend>(eng: &Engine<B>, o: &OptCfg) -> Result<(), String> {
    if let Some(d) = &o.out_dir {
        let p = d.join("adapter.safetensors");
        eng.model.save_adapter(&p)?;
        eng.model.export_peft(&d.join("peft"), &o.base_model_name)?;
        println!("[moe] saved {} and PEFT export {}", p.display(), d.join("peft").display());
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ SFT

#[derive(Clone, Debug)]
pub struct SftCfg {
    pub opt: OptCfg,
    /// Rows per micro-batch.
    pub batch: usize,
    pub grad_accum: usize,
    pub seq: usize,
    pub pack: bool,
    pub eval_every: usize,
    pub eval_max_batches: usize,
}

#[derive(Clone, Debug, Default)]
pub struct SftReport {
    pub losses: Vec<f32>,
    pub evals: Vec<(usize, f64)>,
}

/// Mean cross-entropy over all target tokens of `rows`.
pub fn eval_rows<B: Backend>(eng: &mut Engine<B>, rows: &[(Vec<u32>, Vec<i32>)], batch: usize, max_batches: usize) -> Result<f64, String> {
    let (mut nll, mut n) = (0.0f64, 0usize);
    for (bi, chunk) in rows.chunks(batch.max(1)).enumerate() {
        if max_batches > 0 && bi >= max_batches {
            break;
        }
        let b = pad_rows(chunk, eng.pad_id, None);
        let lp = eng.logprobs(&b.tokens, &b.targets, b.rows, b.seq)?;
        for (l, t) in lp.iter().zip(&b.targets) {
            if *t != -100 {
                nll -= *l as f64;
                n += 1;
            }
        }
    }
    Ok(if n > 0 { nll / n as f64 } else { f64::NAN })
}

pub fn rows_of(exs: &[Example], seq: usize, pack: bool) -> Vec<(Vec<u32>, Vec<i32>)> {
    if pack {
        pack_examples(exs, seq)
    } else {
        exs.iter().map(|e| example_row(e, seq)).filter(|r| r.1.iter().any(|&t| t != -100)).collect()
    }
}

pub fn sft<B: Backend>(eng: &mut Engine<B>, c: &SftCfg, train: &[Example], eval: &[Example]) -> Result<SftReport, String> {
    let mut rows = rows_of(train, c.seq, c.pack);
    let eval_rows_v = rows_of(eval, c.seq, c.pack);
    if rows.is_empty() {
        return Err("no trainable rows".into());
    }
    let truncated = train.iter().filter(|e| e.tokens.len() > c.seq + 1).count();
    println!(
        "[sft] {} examples -> {} rows ({}; {} truncated to {} tokens) | eval rows {} | micro {} x accum {} | steps {} | lr {:.2e} warmup {} cosine->{:.1e}",
        train.len(),
        rows.len(),
        if c.pack { "packed" } else { "padded" },
        truncated,
        c.seq,
        eval_rows_v.len(),
        c.batch,
        c.grad_accum,
        c.opt.steps,
        c.opt.lr,
        c.opt.warmup,
        c.opt.min_lr
    );
    let mut rng = SplitMix(c.opt.seed ^ 0x5F7);
    rng.shuffle(&mut rows);
    let mut cursor = 0usize;
    let mut metrics = Metrics::new(c.opt.out_dir.as_deref(), "sft")?;
    let mut rep = SftReport::default();
    let t0 = Instant::now();
    let mut tokens_seen = 0usize;
    for step in 0..c.opt.steps {
        let mut micro: Vec<RowBatch> = Vec::with_capacity(c.grad_accum);
        for _ in 0..c.grad_accum.max(1) {
            let mut chunk = Vec::with_capacity(c.batch);
            for _ in 0..c.batch.max(1) {
                if cursor >= rows.len() {
                    cursor = 0;
                    rng.shuffle(&mut rows);
                }
                chunk.push(rows[cursor].clone());
                cursor += 1;
            }
            micro.push(pad_rows(&chunk, eng.pad_id, if c.pack { Some(c.seq) } else { None }));
        }
        let batches: Vec<Batch> = micro.iter().map(|b| Batch { tokens: &b.tokens, targets: &b.targets, batch: b.rows, seq: b.seq }).collect();
        let a = c.opt.adam(step);
        let out = eng.model.train_step(&batches, &a)?;
        tokens_seen += micro.iter().map(|b| b.rows * b.seq).sum::<usize>();
        rep.losses.push(out.loss);
        let last = step + 1 == c.opt.steps;
        if c.opt.log_every > 0 && (step % c.opt.log_every == 0 || last) || last {
            let el = t0.elapsed().as_secs_f64();
            metrics.log(
                &[
                    ("step", (step + 1) as f64),
                    ("loss", out.loss as f64),
                    ("grad_norm", out.grad_norm as f64),
                    ("lr", a.lr as f64),
                    ("targets", out.n_valid as f64),
                    ("tok_s", tokens_seen as f64 / el.max(1e-9)),
                ],
                true,
            );
        }
        if !eval_rows_v.is_empty() && c.eval_every > 0 && ((step + 1) % c.eval_every == 0 || last) {
            let l = eval_rows(eng, &eval_rows_v, c.batch, c.eval_max_batches)?;
            rep.evals.push((step + 1, l));
            metrics.log(&[("step", (step + 1) as f64), ("eval_loss", l), ("eval_ppl", l.exp())], true);
        }
        if c.opt.save_every > 0 && (step + 1) % c.opt.save_every == 0 && !last {
            save_ckpt(eng, &c.opt, step + 1)?;
        }
    }
    save_final(eng, &c.opt)?;
    Ok(rep)
}

// ------------------------------------------------------------------------------------------------ DPO

#[derive(Clone, Debug)]
pub struct DpoCfg {
    pub opt: OptCfg,
    /// Pairs per micro-batch (2 rows each).
    pub pairs: usize,
    pub grad_accum: usize,
    pub seq: usize,
    pub beta: f64,
    pub label_smoothing: f64,
    /// Reference = LoRA disabled (`true`) or the initial policy (`false`, equals the base model for fresh
    /// adapters and the SFT model when resuming from an SFT adapter).
    pub ref_base: bool,
}

#[derive(Clone, Debug, Default)]
pub struct DpoReport {
    pub losses: Vec<f64>,
    /// Mean implicit reward margin `beta * ((pi_c - ref_c) - (pi_r - ref_r))` per step.
    pub margins: Vec<f64>,
    pub accuracies: Vec<f64>,
}

fn pair_rows(p: &[&DpoPair], seq: usize) -> Vec<(Vec<u32>, Vec<i32>)> {
    let mut rows = Vec::with_capacity(p.len() * 2);
    for x in p {
        rows.push(example_row(&x.chosen, seq));
        rows.push(example_row(&x.rejected, seq));
    }
    rows
}

/// Sequence log-probs (sums over response targets) of each row, `[2*pairs]`, with the current model state.
fn seq_logps<B: Backend>(eng: &mut Engine<B>, b: &RowBatch) -> Result<Vec<f64>, String> {
    let lp = eng.logprobs(&b.tokens, &b.targets, b.rows, b.seq)?;
    Ok(row_sums(&lp, b.rows, b.seq))
}

pub fn dpo<B: Backend>(eng: &mut Engine<B>, c: &DpoCfg, pairs: &[DpoPair]) -> Result<DpoReport, String> {
    if pairs.is_empty() {
        return Err("no DPO pairs".into());
    }
    // reference sequence log-probs, computed once
    let t0 = Instant::now();
    if c.ref_base {
        eng.model.set_lora_enabled(false);
    }
    let mut ref_lp: Vec<(f64, f64)> = Vec::with_capacity(pairs.len());
    let refs: Vec<&DpoPair> = pairs.iter().collect();
    for chunk in refs.chunks(c.pairs.max(1)) {
        let b = pad_rows(&pair_rows(chunk, c.seq), eng.pad_id, None);
        let s = seq_logps(eng, &b)?;
        for k in 0..chunk.len() {
            ref_lp.push((s[2 * k], s[2 * k + 1]));
        }
    }
    eng.model.set_lora_enabled(true);
    println!(
        "[dpo] {} pairs | reference = {} ({:.1}s) | beta {} | {} pairs x accum {} | steps {}",
        pairs.len(),
        if c.ref_base { "LoRA disabled" } else { "initial policy" },
        t0.elapsed().as_secs_f64(),
        c.beta,
        c.pairs,
        c.grad_accum,
        c.opt.steps
    );
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    let mut rng = SplitMix(c.opt.seed ^ 0xD90);
    rng.shuffle(&mut order);
    let mut cursor = 0;
    let mut metrics = Metrics::new(c.opt.out_dir.as_deref(), "dpo")?;
    let mut rep = DpoReport::default();
    for step in 0..c.opt.steps {
        eng.model.zero_grad()?;
        let total_pairs = (c.pairs.max(1) * c.grad_accum.max(1)) as f64;
        let (mut loss_sum, mut margin_sum, mut acc, mut ch_r, mut rj_r) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for _ in 0..c.grad_accum.max(1) {
            let mut idx = Vec::with_capacity(c.pairs);
            for _ in 0..c.pairs.max(1) {
                if cursor >= order.len() {
                    cursor = 0;
                    rng.shuffle(&mut order);
                }
                idx.push(order[cursor]);
                cursor += 1;
            }
            let ps: Vec<&DpoPair> = idx.iter().map(|&i| &pairs[i]).collect();
            let b = pad_rows(&pair_rows(&ps, c.seq), eng.pad_id, None);
            let (rows, seq) = (b.rows, b.seq);
            let refs: Vec<(f64, f64)> = idx.iter().map(|&i| ref_lp[i]).collect();
            let (beta, ls) = (c.beta, c.label_smoothing);
            let mut stats = (0.0, 0.0, 0.0, 0.0, 0.0);
            let mut hook = |lp: &[f32]| -> (f32, Vec<f32>) {
                let sums = row_sums(lp, rows, seq);
                let mut g = vec![0.0f32; lp.len()];
                let mut loss = 0.0;
                for (k, &(rc, rr)) in refs.iter().enumerate() {
                    let (pc, pr) = (sums[2 * k], sums[2 * k + 1]);
                    let (l, gc, gr) = dpo_pair(pc, pr, rc, rr, beta, ls);
                    loss += l / total_pairs;
                    for t in 0..seq {
                        g[(2 * k) * seq + t] = (gc / total_pairs) as f32;
                        g[(2 * k + 1) * seq + t] = (gr / total_pairs) as f32;
                    }
                    let (cr, rjr) = (beta * (pc - rc), beta * (pr - rr));
                    stats.0 += l;
                    stats.1 += cr - rjr;
                    stats.2 += ((cr - rjr) > 0.0) as u8 as f64;
                    stats.3 += cr;
                    stats.4 += rjr;
                }
                (loss as f32, g)
            };
            // the runtime zeroes the gradient at ignored (-100) targets, so prompt / padding get none
            eng.model.forward_backward(Input::Tokens(&b.tokens), Some(&b.targets), rows, seq, TokenLoss::Logprob(&mut hook), false)?;
            loss_sum += stats.0;
            margin_sum += stats.1;
            acc += stats.2;
            ch_r += stats.3;
            rj_r += stats.4;
        }
        let a = c.opt.adam(step);
        let gn = eng.model.optimizer_step(&a)?;
        let (l, m, ac) = (loss_sum / total_pairs, margin_sum / total_pairs, acc / total_pairs);
        rep.losses.push(l);
        rep.margins.push(m);
        rep.accuracies.push(ac);
        let last = step + 1 == c.opt.steps;
        if c.opt.log_every > 0 && step % c.opt.log_every == 0 || last {
            metrics.log(
                &[
                    ("step", (step + 1) as f64),
                    ("loss", l),
                    ("margin", m),
                    ("acc", ac),
                    ("chosen_reward", ch_r / total_pairs),
                    ("rejected_reward", rj_r / total_pairs),
                    ("grad_norm", gn as f64),
                    ("lr", a.lr as f64),
                ],
                true,
            );
        }
        if c.opt.save_every > 0 && (step + 1) % c.opt.save_every == 0 && !last {
            save_ckpt(eng, &c.opt, step + 1)?;
        }
    }
    save_final(eng, &c.opt)?;
    Ok(rep)
}

// ------------------------------------------------------------------------------------------------ GRPO

/// A single- or multi-turn rollout trajectory: full token sequence plus per-token assistant mask.
/// `train[i] == true` iff `tokens[i]` was generated by the assistant (prompt & tool-feedback tokens are `false`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Trajectory {
    pub tokens: Vec<i32>,
    pub train: Vec<bool>,
}

impl Trajectory {
    pub fn from_prompt(prompt: &[i32]) -> Self {
        Self { tokens: prompt.to_vec(), train: vec![false; prompt.len()] }
    }

    pub fn push_assistant(&mut self, toks: &[i32]) {
        self.tokens.extend_from_slice(toks);
        self.train.extend(std::iter::repeat_n(true, toks.len()));
    }

    pub fn push_tool_feedback(&mut self, toks: &[i32]) {
        self.tokens.extend_from_slice(toks);
        self.train.extend(std::iter::repeat_n(false, toks.len()));
    }

    /// Number of assistant target positions surviving truncation to `max_seq` input/target pairs.
    pub fn n_targets(&self, max_seq: usize) -> usize {
        let n = self.tokens.len().min(max_seq + 1);
        if n <= 1 {
            return 0;
        }
        self.train[1..n].iter().filter(|&&t| t).count()
    }

    /// Build `(input_tokens, target_tokens)` shifted by 1 and truncated to `max_seq` positions.
    /// Every prompt and tool-feedback token gets target `-100`; every assistant token `tokens[i+1]`
    /// is unmasked at `targets[i] = tokens[i+1]`.
    pub fn to_row(&self, max_seq: usize) -> (Vec<u32>, Vec<i32>) {
        let n = self.tokens.len().min(max_seq + 1);
        let len = n.saturating_sub(1);
        let mut inp = Vec::with_capacity(len);
        let mut tg = Vec::with_capacity(len);
        for i in 0..len {
            inp.push(self.tokens[i] as u32);
            tg.push(if self.train[i + 1] { self.tokens[i + 1] } else { -100 });
        }
        (inp, tg)
    }
}

/// Format tool feedback to append after an assistant turn in multi-turn GRPO using the model's ChatTemplate.
pub fn format_tool_feedback(tmpl: &ChatTemplate, feedback: &str, prev_ended_with_im_end: bool, enable_thinking: bool, raw: bool) -> String {
    if raw {
        return format!("\n[Tool Feedback]\n{feedback}\n");
    }
    let prefix = if prev_ended_with_im_end { "\n" } else { "<|im_end|>\n" };
    let msg = Msg::new("user", &format!("[Tool Feedback]\n{feedback}"));
    format!("{prefix}{}", tmpl.prompt(&[msg], enable_thinking))
}

#[derive(Clone, Debug)]
pub struct GrpoCfg {
    pub opt: OptCfg,
    pub prompts_per_step: usize,
    pub group: usize,
    pub max_new: usize,
    pub sampler: SamplerConfig,
    /// Policy-gradient epochs per rollout batch (mu); > 1 makes the ratio clipping active.
    pub ppo_epochs: usize,
    /// Rows per training micro-batch.
    pub micro: usize,
    pub algo: GrpoConfig,
    pub scale_std: bool,
    pub reward_jobs: usize,
    /// KL reference = LoRA disabled (else the initial adapters, swapped in for the reference pass).
    pub ref_base: bool,
    /// Print one sampled completion every N steps (0 = never).
    pub show_every: usize,
    /// Maximum assistant turns per rollout (1 = single-turn).
    pub max_turns: usize,
    /// Optional external tool command invoked between turns when `max_turns > 1`.
    pub tool: Option<ToolRunner>,
    /// Whether thinking is enabled in chat-template formatting of tool feedback turns.
    pub enable_thinking: bool,
    /// Raw mode (no chat template) for tool feedback turns.
    pub raw: bool,
}

#[derive(Clone, Debug, Default)]
pub struct GrpoReport {
    pub mean_rewards: Vec<f64>,
    pub kls: Vec<f64>,
    pub mean_turns: Vec<f64>,
}

struct RolloutState {
    prompt_idx: usize,
    traj: Trajectory,
    turns_text: Vec<String>,
    last_ended_with_im_end: bool,
    done: bool,
}

struct Rollout {
    traj: Trajectory,
    adv: f32,
}

pub fn grpo<B: Backend>(eng: &mut Engine<B>, c: &GrpoCfg, prompts: &[GrpoPrompt], reward: &Reward) -> Result<GrpoReport, String> {
    if prompts.is_empty() {
        return Err("no GRPO prompts".into());
    }
    let init_lora: Option<LoraSet> = if c.ref_base || c.algo.beta == 0.0 { None } else { Some(eng.model.lora()?) };
    let max_turns = c.max_turns.max(1);
    let multi_turn = max_turns > 1 && c.tool.is_some();
    let im_end_id = eng.tok.token_id("<|im_end|>");
    let pipe_mb = eng.model.geometry().micro_batches.max(1);
    println!(
        "[grpo] {} prompts | {} prompts x group {} per step | max_new {} | temp {} | mu {} | clip [{}, {}] | beta {} ({}) | loss norm {:?} | adv {}{}{}",
        prompts.len(),
        c.prompts_per_step,
        c.group,
        c.max_new,
        c.sampler.temperature,
        c.ppo_epochs,
        1.0 - c.algo.eps_lo,
        1.0 + c.algo.eps_hi,
        c.algo.beta,
        if c.ref_base { "ref = LoRA disabled" } else { "ref = initial adapters" },
        c.algo.norm,
        if c.scale_std { "(r-mean)/std" } else { "r-mean" },
        if multi_turn { format!(" | max_turns {max_turns}") } else { String::new() },
        if pipe_mb > 1 { format!(" | pipe_mb {pipe_mb}") } else { String::new() },
    );
    let mut order: Vec<usize> = (0..prompts.len()).collect();
    let mut rng = SplitMix(c.opt.seed ^ 0x6A0);
    rng.shuffle(&mut order);
    let mut cursor = 0;
    let mut metrics = Metrics::new(c.opt.out_dir.as_deref(), "grpo")?;
    let mut rep = GrpoReport::default();
    for step in 0..c.opt.steps {
        let t0 = Instant::now();
        // ---- rollouts (turn 1 uses generate_n for prompt-prefix sharing)
        let mut picked = Vec::with_capacity(c.prompts_per_step);
        for _ in 0..c.prompts_per_step.max(1) {
            if cursor >= order.len() {
                cursor = 0;
                rng.shuffle(&mut order);
            }
            picked.push(order[cursor]);
            cursor += 1;
        }
        let mut states: Vec<RolloutState> = Vec::with_capacity(picked.len() * c.group);
        for (k, &pi) in picked.iter().enumerate() {
            let seed = c.opt.seed.wrapping_mul(1_000_003).wrapping_add((step * 7919 + k) as u64);
            let outs = eng.generate_n(&prompts[pi].tokens, c.group, c.max_new, &c.sampler, seed)?;
            for g in outs {
                let mut traj = Trajectory::from_prompt(&prompts[pi].tokens);
                traj.push_assistant(&g.tokens);
                let text = eng.decode_completion(&g.tokens);
                let last_ended_with_im_end = im_end_id.is_some() && g.tokens.last().copied() == im_end_id;
                let done = !multi_turn || g.tokens.is_empty();
                states.push(RolloutState { prompt_idx: pi, traj, turns_text: vec![text], last_ended_with_im_end, done });
            }
        }
        // ---- multi-turn tool loop (turns 2..=max_turns batched across ALL active rollouts in one generate_batch)
        if let Some(tool) = c.tool.as_ref().filter(|_| max_turns > 1) {
            for turn in 1..max_turns {
                let active_idx: Vec<usize> = states.iter().enumerate().filter(|(_, s)| !s.done).map(|(i, _)| i).collect();
                if active_idx.is_empty() {
                    break;
                }
                let histories: Vec<String> = active_idx.iter().map(|&i| states[i].turns_text.join("\n---\n")).collect();
                let tool_inputs: Vec<ToolInput<'_>> = active_idx
                    .iter()
                    .zip(&histories)
                    .map(|(&i, hist)| ToolInput {
                        completion: states[i].turns_text.last().map(String::as_str).unwrap_or(""),
                        sample: &prompts[states[i].prompt_idx].sample,
                        turn,
                        history: hist.as_str(),
                    })
                    .collect();
                let replies = tool.run_all(&tool_inputs, c.reward_jobs);
                let mut next_idx: Vec<usize> = Vec::new();
                let mut next_prompts: Vec<Vec<i32>> = Vec::new();
                for (&i, reply) in active_idx.iter().zip(replies) {
                    match reply {
                        ToolReply::Done => {
                            states[i].done = true;
                        }
                        ToolReply::Feedback(fb) => {
                            let fb_str = format_tool_feedback(&eng.tmpl, &fb, states[i].last_ended_with_im_end, c.enable_thinking, c.raw);
                            let fb_toks = eng.tok.encode(&fb_str);
                            states[i].traj.push_tool_feedback(&fb_toks);
                            if states[i].traj.tokens.len() < eng.cfg.max_position_embeddings {
                                next_idx.push(i);
                                next_prompts.push(states[i].traj.tokens.clone());
                            } else {
                                states[i].done = true;
                            }
                        }
                    }
                }
                if next_idx.is_empty() {
                    break;
                }
                let turn_seed = c.opt.seed.wrapping_mul(1_000_003).wrapping_add((step * 7919 + turn * 131_071 + picked.len()) as u64);
                let outs = eng.generate(&next_prompts, c.max_new, &c.sampler, turn_seed)?;
                for (i, g) in next_idx.into_iter().zip(outs) {
                    if g.tokens.is_empty() {
                        states[i].done = true;
                        continue;
                    }
                    states[i].last_ended_with_im_end = im_end_id.is_some() && g.tokens.last().copied() == im_end_id;
                    states[i].traj.push_assistant(&g.tokens);
                    states[i].turns_text.push(eng.decode_completion(&g.tokens));
                }
            }
        }
        let t_gen = t0.elapsed().as_secs_f64();
        let texts: Vec<String> = states.iter().map(|s| s.turns_text.last().cloned().unwrap_or_default()).collect();
        let items: Vec<(String, &RewardSample, usize)> = states
            .iter()
            .zip(&texts)
            .map(|(s, t)| (t.clone(), &prompts[s.prompt_idx].sample, s.turns_text.len()))
            .collect();
        let rewards = reward.score_all_with_turns(&items, c.reward_jobs);
        let adv = group_advantages(&rewards, c.group, c.scale_std, 1e-4);
        let mean_r = rewards.iter().map(|&r| r as f64).sum::<f64>() / rewards.len() as f64;
        let mean_len = states.iter().map(|s| s.traj.train.iter().filter(|&&t| t).count() as f64).sum::<f64>() / states.len() as f64;
        let mean_turns = states.iter().map(|s| s.turns_text.len() as f64).sum::<f64>() / states.len() as f64;
        if c.show_every > 0 && step % c.show_every == 0 {
            let best = (0..rewards.len()).max_by(|&a, &b| rewards[a].total_cmp(&rewards[b])).unwrap_or(0);
            println!("[grpo] step {} sample (reward {}): {:?}", step + 1, rewards[best], texts[best].chars().take(300).collect::<String>());
        }
        // ---- training rows (ONLY assistant-generated tokens are unmasked targets; prompt & tool feedback are -100)
        let max_seq = eng.max_seq;
        let mut rolls: Vec<Rollout> = Vec::new();
        for (i, s) in states.into_iter().enumerate() {
            if s.traj.n_targets(max_seq) == 0 {
                continue;
            }
            rolls.push(Rollout { traj: s.traj, adv: adv[i] });
        }
        let denom = match c.algo.norm {
            super::algo::LossNorm::Seq => rolls.len() as f64,
            super::algo::LossNorm::Token => rolls.iter().map(|r| r.traj.n_targets(max_seq) as f64).sum(),
        }
        .max(1.0);
        // sequences with zero advantage only contribute through the KL term
        let active: Vec<&Rollout> = rolls.iter().filter(|r| c.algo.beta != 0.0 || r.adv != 0.0).collect();
        let mut micro: Vec<(RowBatch, Vec<f32>)> = Vec::new();
        for chunk in active.chunks(c.micro.max(1)) {
            let rows: Vec<(Vec<u32>, Vec<i32>)> = chunk.iter().map(|r| r.traj.to_row(max_seq)).collect();
            let b = pad_rows(&rows, eng.pad_id, None);
            let advs: Vec<f32> = chunk.iter().map(|r| r.adv).collect();
            micro.push((b, advs));
        }
        // ---- old-policy and reference log-probs
        let mut old: Vec<Option<Vec<f32>>> = vec![None; micro.len()];
        if c.ppo_epochs > 1 {
            for (k, (b, _)) in micro.iter().enumerate() {
                old[k] = Some(eng.logprobs(&b.tokens, &b.targets, b.rows, b.seq)?);
            }
        }
        let mut refs: Vec<Vec<f32>> = vec![Vec::new(); micro.len()];
        if c.algo.beta != 0.0 {
            let current = if init_lora.is_some() { Some(eng.model.lora()?) } else { None };
            match &init_lora {
                Some(init) => eng.model.set_lora(init)?,
                None => eng.model.set_lora_enabled(false),
            }
            for (k, (b, _)) in micro.iter().enumerate() {
                refs[k] = eng.logprobs(&b.tokens, &b.targets, b.rows, b.seq)?;
            }
            match current {
                Some(cur) => eng.model.set_lora(&cur)?,
                None => eng.model.set_lora_enabled(true),
            }
        }
        // ---- policy-gradient epochs (uses GPipe pipelining when --micro-batches > 1)
        let a = c.opt.adam(step);
        let (mut loss, mut kl, mut clipped, mut toks, mut gn) = (0.0, 0.0, 0usize, 0usize, 0.0f32);
        for _epoch in 0..c.ppo_epochs.max(1) {
            eng.model.zero_grad()?;
            let (mut el, mut ek, mut ec, mut et) = (0.0, 0.0, 0usize, 0usize);
            if pipe_mb > 1 && micro.len() > 1 {
                let mut g_start = 0usize;
                while g_start < micro.len() {
                    let g_end = (g_start + pipe_mb).min(micro.len());
                    let group = &micro[g_start..g_end];
                    let batches: Vec<Batch> = group.iter().map(|(b, _)| Batch { tokens: &b.tokens, targets: &b.targets, batch: b.rows, seq: b.seq }).collect();
                    let old_slice = &old[g_start..g_end];
                    let ref_slice = &refs[g_start..g_end];
                    let algo = c.algo;
                    let mut g_st = super::algo::GrpoStats::default();
                    let mut hook = |cat_lp: &[f32]| -> (f32, Vec<f32>) {
                        let mut cat_grad = Vec::with_capacity(cat_lp.len());
                        let mut off = 0usize;
                        let mut total_loss = 0.0f64;
                        for (m, (b, advs)) in group.iter().enumerate() {
                            let n = b.rows * b.seq;
                            let lp = &cat_lp[off..off + n];
                            let o: &[f32] = old_slice[m].as_deref().unwrap_or(lp);
                            let rf: &[f32] = &ref_slice[m];
                            let (s, g) = grpo_loss_masked(advs, &b.targets, b.seq, lp, o, rf, &algo, denom);
                            total_loss += s.loss;
                            g_st.loss += s.loss;
                            g_st.kl_sum += s.kl_sum;
                            g_st.clipped += s.clipped;
                            g_st.tokens += s.tokens;
                            cat_grad.extend_from_slice(&g);
                            off += n;
                        }
                        (total_loss as f32, cat_grad)
                    };
                    eng.model.forward_backward_pipelined(&batches, PipeLoss::Logprob(&mut hook))?;
                    el += g_st.loss;
                    ek += g_st.kl_sum;
                    ec += g_st.clipped;
                    et += g_st.tokens;
                    g_start = g_end;
                }
            } else {
                for (k, (b, advs)) in micro.iter().enumerate() {
                    let old_k = old[k].clone();
                    let ref_k = &refs[k];
                    let algo = c.algo;
                    let mut st = super::algo::GrpoStats::default();
                    let mut hook = |lp: &[f32]| -> (f32, Vec<f32>) {
                        let o: &[f32] = old_k.as_deref().unwrap_or(lp);
                        let (s, g) = grpo_loss_masked(advs, &b.targets, b.seq, lp, o, ref_k, &algo, denom);
                        st = s;
                        (s.loss as f32, g)
                    };
                    eng.model.forward_backward(Input::Tokens(&b.tokens), Some(&b.targets), b.rows, b.seq, TokenLoss::Logprob(&mut hook), false)?;
                    el += st.loss;
                    ek += st.kl_sum;
                    ec += st.clipped;
                    et += st.tokens;
                }
            }
            if !micro.is_empty() {
                gn = eng.model.optimizer_step(&a)?;
            }
            (loss, kl, clipped, toks) = (el, ek, ec, et);
        }
        rep.mean_rewards.push(mean_r);
        let kl_mean = if toks > 0 { kl / toks as f64 } else { 0.0 };
        rep.kls.push(kl_mean);
        rep.mean_turns.push(mean_turns);
        let last = step + 1 == c.opt.steps;
        if c.opt.log_every > 0 && step % c.opt.log_every == 0 || last {
            let solved = rewards.chunks(c.group).filter(|g| g.iter().any(|&r| r > 0.0)).count() as f64 / picked.len() as f64;
            let mut fields: Vec<(&str, f64)> = vec![
                ("step", (step + 1) as f64),
                ("reward", mean_r),
                ("reward_std", (rewards.iter().map(|&r| (r as f64 - mean_r).powi(2)).sum::<f64>() / rewards.len() as f64).sqrt()),
                ("groups_with_reward", solved),
                ("loss", loss),
                ("kl", kl_mean),
                ("clip_frac", if toks > 0 { clipped as f64 / toks as f64 } else { 0.0 }),
                ("completion_len", mean_len),
            ];
            if max_turns > 1 {
                fields.push(("turns", mean_turns));
            }
            fields.extend_from_slice(&[
                ("grad_norm", gn as f64),
                ("lr", a.lr as f64),
                ("gen_s", t_gen),
                ("step_s", t0.elapsed().as_secs_f64()),
            ]);
            metrics.log(&fields, true);
        }
        if c.opt.save_every > 0 && (step + 1) % c.opt.save_every == 0 && !last {
            save_ckpt(eng, &c.opt, step + 1)?;
        }
    }
    save_final(eng, &c.opt)?;
    Ok(rep)
}
