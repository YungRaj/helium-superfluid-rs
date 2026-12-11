//! `helium moe serve`: OpenAI-compatible server backed by the Qwen3-MoE runtime.
//!
//! The device model lives on ONE worker thread (GPU state is not shared across threads); HTTP threads
//! (helium-serve's `serve_engine`) format the prompt with the model's chat template, send a job to the worker
//! and receive generated tokens in chunks of `stream_chunk` tokens. When multiple requests are queued at once
//! (up to `eng.max_batch`, non-speculative), the worker dynamically batches them into a single `generate_batch`
//! pass and dispatches tokens/finish reasons back to each request's channel cleanly.

use super::chat::{render_tools_system_block, ChatTemplate, MoeTokenizer, Msg, ThinkMode, ThinkSplitter};
use super::data::augment_with_rag;
use super::engine::Engine;
use helium_core::{RagIndex, Rng, SamplerConfig};
use helium_moe::deepseek::DeepSeekV3Model;
use helium_moe::deepseek_gpu::{DeepSeekV3BackendRunner, DeepSeekV4BackendRunner};
use helium_moe::deepseek_v4::DeepSeekV4Model;
use helium_moe::gpu::{Backend, HostBackend, Input};
use helium_serve::{ChatEngine, ChatRequest, ChatResult, Delta, GenParams, JsonConstraint, ResponseFormat};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};

/// Atomic prefix-cache counters shared between the model worker thread and HTTP `/health` handlers.
#[derive(Default)]
pub struct PrefixCacheCounters {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub saved_prefill_tokens: AtomicU64,
    pub total_prefill_tokens: AtomicU64,
}

fn sync_prefix_stats<B: Backend>(eng: &Engine<B>, counters: Option<&PrefixCacheCounters>) {
    if let Some(c) = counters {
        let (hits, misses, saved, total) = eng.model.prefix_cache_stats();
        c.hits.store(hits, Ordering::Relaxed);
        c.misses.store(misses, Ordering::Relaxed);
        c.saved_prefill_tokens.store(saved, Ordering::Relaxed);
        c.total_prefill_tokens.store(total, Ordering::Relaxed);
    }
}

pub enum Ev {
    Toks(Vec<i32>),
    Done { finished: bool },
    Err(String),
}

pub struct Job {
    pub prompt: Vec<i32>,
    pub max_new: usize,
    pub sampler: SamplerConfig,
    pub seed: u64,
    pub response_format: ResponseFormat,
    pub events: Sender<Ev>,
}

struct ActiveJob {
    ctx: Vec<i32>,
    max_new: usize,
    produced: usize,
    sampler: SamplerConfig,
    seed: u64,
    iter: u64,
    response_format: ResponseFormat,
    events: Sender<Ev>,
}

impl ActiveJob {
    fn left(&self) -> usize {
        self.max_new.saturating_sub(self.produced)
    }
}

fn sampler_eq(a: &SamplerConfig, b: &SamplerConfig) -> bool {
    a.temperature.to_bits() == b.temperature.to_bits()
        && a.top_k == b.top_k
        && a.top_p.to_bits() == b.top_p.to_bits()
        && a.min_p.to_bits() == b.min_p.to_bits()
        && a.repetition_penalty.to_bits() == b.repetition_penalty.to_bits()
}

/// Validate a queued job before admitting it to the active batch so a bad or oversized prompt
/// returns an error cleanly without failing the rest of the batch.
fn admit_job<B: Backend>(eng: &Engine<B>, job: Job) -> Option<ActiveJob> {
    if job.prompt.is_empty() {
        let _ = job.events.send(Ev::Err("empty prompt".into()));
        return None;
    }
    let max_ctx = eng.cfg.max_position_embeddings;
    if job.prompt.len() >= max_ctx {
        let _ = job.events.send(Ev::Err(format!(
            "prompt has {} tokens; context limit is {}",
            job.prompt.len(),
            max_ctx
        )));
        return None;
    }
    let vocab = eng.cfg.vocab_size as i32;
    if let Some(&bad) = job.prompt.iter().find(|&&t| t < 0 || t >= vocab) {
        let _ = job.events.send(Ev::Err(format!("prompt token {bad} out of range (vocab {vocab})")));
        return None;
    }
    let max_new = job.max_new.min(max_ctx - job.prompt.len());
    if max_new == 0 {
        let _ = job.events.send(Ev::Done { finished: false });
        return None;
    }
    Some(ActiveJob {
        ctx: job.prompt,
        max_new,
        produced: 0,
        sampler: job.sampler,
        seed: job.seed,
        iter: 0,
        response_format: job.response_format,
        events: job.events,
    })
}

fn build_vocab_table(tok: &MoeTokenizer, vocab_size: usize) -> Vec<String> {
    let n = tok.vocab_size().min(vocab_size);
    let mut v: Vec<String> = (0..n).map(|id| tok.decode(&[id as i32])).collect();
    if v.len() < vocab_size {
        v.resize(vocab_size, String::new());
    }
    v
}

/// Run constrained JSON decoding step-by-step on `Engine<B>` using `forward_logits` + `JsonConstraint`.
fn run_constrained_job<B: Backend>(eng: &mut Engine<B>, job: &mut ActiveJob) {
    let Some(mut constraint) = JsonConstraint::from_response_format(&job.response_format) else {
        return;
    };
    let vocab = build_vocab_table(&eng.tok, eng.cfg.vocab_size);
    let mut rng = Rng::new(job.seed);
    let mut finished = false;

    for _ in 0..job.max_new {
        let seq = job.ctx.len();
        if seq > eng.max_seq || seq >= eng.cfg.max_position_embeddings {
            break;
        }
        let toks_u32: Vec<u32> = job.ctx.iter().map(|&t| t as u32).collect();
        let logits = match eng.model.forward_logits(Input::Tokens(&toks_u32), 1, seq) {
            Ok(l) => l,
            Err(e) => {
                let _ = job.events.send(Ev::Err(e));
                return;
            }
        };
        let v = eng.cfg.vocab_size;
        let mut last = logits[logits.len() - v..].to_vec();
        constraint.mask_logits(&vocab, &mut last);
        let next = helium_core::sample_token(&last, &job.ctx, &job.sampler, &mut rng);
        job.ctx.push(next);
        job.produced += 1;
        if job.events.send(Ev::Toks(vec![next])).is_err() {
            return;
        }
        if eng.stops.contains(&next) {
            finished = true;
            break;
        }
        if let Some(tok_str) = vocab.get(next as usize) {
            constraint.advance(tok_str);
        }
        if constraint.is_finished_delimited() {
            finished = true;
            break;
        }
    }
    let _ = job.events.send(Ev::Done { finished });
}

/// Worker loop: runs jobs with continuous / dynamic request batching until every sender is dropped.
#[allow(dead_code)]
pub fn worker_loop<B: Backend>(eng: &mut Engine<B>, jobs: Receiver<Job>, stream_chunk: usize) {
    worker_loop_with_stats(eng, jobs, stream_chunk, None);
}

/// Worker loop with optional shared prefix-cache observability counters.
pub fn worker_loop_with_stats<B: Backend>(
    eng: &mut Engine<B>, jobs: Receiver<Job>, stream_chunk: usize, stats: Option<&PrefixCacheCounters>,
) {
    let max_batch = eng.max_batch.max(1);
    let mut active: Vec<ActiveJob> = Vec::with_capacity(max_batch);
    let mut disconnected = false;

    loop {
        // Block for the first request when idle.
        while active.is_empty() {
            match jobs.recv() {
                Ok(job) => {
                    if let Some(aj) = admit_job(eng, job) {
                        active.push(aj);
                    }
                }
                Err(_) => return,
            }
        }

        // Immediately drain up to `max_batch - active.len()` additional ready requests (non-speculative only).
        if eng.draft.is_none() && !disconnected {
            while active.len() < max_batch {
                match jobs.try_recv() {
                    Ok(job) => {
                        if let Some(aj) = admit_job(eng, job) {
                            active.push(aj);
                        }
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }

        // Constrained JSON jobs run individually through logits masking + JsonConstraint
        if let Some(cidx) = active.iter().position(|j| !matches!(j.response_format, ResponseFormat::Text)) {
            let mut job = active.remove(cidx);
            run_constrained_job(eng, &mut job);
            continue;
        }

        // Single-request path (zero extra latency; also used when speculative decoding is active).
        if active.len() == 1 || eng.draft.is_some() {
            let mut keep = true;
            {
                let job = &mut active[0];
                let left = job.left();
                let n = if stream_chunk == 0 { left } else { stream_chunk.min(left) };
                let seed = job.seed.wrapping_add(job.iter.wrapping_mul(0x9E37_79B9));
                let res = if eng.draft.is_some() {
                    eng.generate_speculative(&job.ctx, n, &job.sampler, seed).map(|(g, _)| g)
                } else {
                    let out = eng.generate(std::slice::from_ref(&job.ctx), n, &job.sampler, seed).map(|mut v| v.remove(0));
                    sync_prefix_stats(eng, stats);
                    out
                };
                job.iter += 1;
                match res {
                    Ok(g) => {
                        job.produced += g.tokens.len();
                        job.ctx.extend_from_slice(&g.tokens);
                        let done = g.finished || job.produced >= job.max_new || g.tokens.is_empty();
                        if job.events.send(Ev::Toks(g.tokens)).is_err() {
                            keep = false; // client went away
                        } else if done {
                            let _ = job.events.send(Ev::Done { finished: g.finished });
                            keep = false;
                        }
                    }
                    Err(e) => {
                        let _ = job.events.send(Ev::Err(e));
                        keep = false;
                    }
                }
            }
            if !keep {
                active.remove(0);
            }
            continue;
        }

        // Batched path (`active.len() >= 2`, non-speculative):
        // Group active requests by compatible `SamplerConfig` so every request honors its own sampling params.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (idx, job) in active.iter().enumerate() {
            if let Some(g) = groups.iter_mut().find(|g| sampler_eq(&active[g[0]].sampler, &job.sampler)) {
                g.push(idx);
            } else {
                groups.push(vec![idx]);
            }
        }

        let mut keep = vec![true; active.len()];
        for group in groups {
            let sampler = active[group[0]].sampler.clone();
            let longest = group.iter().map(|&i| active[i].ctx.len()).max().unwrap_or(0);
            let ctx_headroom = eng.cfg.max_position_embeddings.saturating_sub(longest).max(1);
            let batch_n = group
                .iter()
                .map(|&i| {
                    let left = active[i].left();
                    if stream_chunk == 0 { left } else { stream_chunk.min(left) }
                })
                .max()
                .unwrap_or(0)
                .min(ctx_headroom);
            if batch_n == 0 {
                for &i in &group {
                    let _ = active[i].events.send(Ev::Done { finished: false });
                    keep[i] = false;
                }
                continue;
            }
            let seed = active[group[0]].seed.wrapping_add(active[group[0]].iter.wrapping_mul(0x9E37_79B9));
            let prompts: Vec<Vec<i32>> = group.iter().map(|&i| active[i].ctx.clone()).collect();
            let res = eng.generate(&prompts, batch_n, &sampler, seed);
            sync_prefix_stats(eng, stats);
            for &i in &group {
                active[i].iter += 1;
            }
            match res {
                Ok(outs) => {
                    for (&i, mut g) in group.iter().zip(outs) {
                        let job = &mut active[i];
                        let left = job.left();
                        let truncated = g.tokens.len() > left;
                        if truncated {
                            g.tokens.truncate(left);
                        }
                        let finished = if truncated {
                            g.tokens.last().is_some_and(|t| eng.stops.contains(t))
                        } else {
                            g.finished
                        };
                        job.produced += g.tokens.len();
                        job.ctx.extend_from_slice(&g.tokens);
                        let done = finished || job.produced >= job.max_new || g.tokens.is_empty();
                        if job.events.send(Ev::Toks(g.tokens)).is_err() {
                            keep[i] = false; // client went away
                        } else if done {
                            let _ = job.events.send(Ev::Done { finished });
                            keep[i] = false;
                        }
                    }
                }
                Err(e) => {
                    for &i in &group {
                        let _ = active[i].events.send(Ev::Err(e.clone()));
                        keep[i] = false;
                    }
                }
            }
        }

        let mut idx = 0;
        active.retain(|_| {
            let k = keep[idx];
            idx += 1;
            k
        });
    }
}

/// HTTP-side handle implementing [`ChatEngine`].
pub struct MoeChat {
    pub tx: Mutex<Sender<Job>>,
    pub tok: MoeTokenizer,
    pub tmpl: ChatTemplate,
    pub stops: Vec<i32>,
    pub model_id: String,
    pub backend: String,
    pub max_ctx: usize,
    pub default_think: bool,
    pub rag: Option<RagIndex>,
    pub rag_top_k: usize,
    pub system: Option<String>,
    pub prefix_stats: Arc<PrefixCacheCounters>,
}

impl MoeChat {
    fn run(
        &self,
        prompt_ids: Vec<i32>,
        p: &GenParams,
        think: Option<(bool, bool)>,
        response_format: ResponseFormat,
        on_delta: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatResult, String> {
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt_ids.len() >= self.max_ctx {
            return Err(format!("prompt has {} tokens; context limit is {}", prompt_ids.len(), self.max_ctx));
        }
        let max_new = p.max_tokens.max(1).min(self.max_ctx - prompt_ids.len());
        let sampler = SamplerConfig { temperature: p.temperature, top_k: p.top_k, top_p: p.top_p, min_p: 0.0, repetition_penalty: 1.0 };
        let (etx, erx) = channel();
        self.tx
            .lock()
            .map_err(|_| "worker lock poisoned")?
            .send(Job { prompt: prompt_ids.clone(), max_new, sampler, seed: p.seed, response_format, events: etx })
            .map_err(|_| "model worker is not running")?;
        let (starts_in, enabled) = think.unwrap_or((false, false));
        let mut split = ThinkSplitter::new(starts_in, enabled);
        let mut toks: Vec<i32> = Vec::new();
        let mut emitted = 0usize; // bytes of decoded text already pushed through the splitter
        let (mut content, mut reasoning) = (String::new(), String::new());
        let hold = p.stop.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut pending = String::new(); // content held back for stop-string detection
        let mut finish = "length".to_string();
        let mut alive = true;
        let mut stop_hit = false;
        let mut emit = |pieces: Vec<(bool, String)>, flush: bool, content: &mut String, reasoning: &mut String, pending: &mut String, stop_hit: &mut bool, alive: &mut bool| {
            for (is_r, t) in pieces {
                if is_r {
                    reasoning.push_str(&t);
                    if *alive {
                        *alive = on_delta(Delta::Reasoning(&t));
                    }
                } else {
                    pending.push_str(&t);
                }
            }
            if let Some(pos) = p.stop.iter().filter_map(|s| pending.find(s.as_str())).min() {
                pending.truncate(pos);
                *stop_hit = true;
            }
            let keep = if *stop_hit || flush { 0 } else { hold.saturating_sub(1) };
            let mut cut = pending.len().saturating_sub(keep);
            while cut > 0 && !pending.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut > 0 {
                let out: String = pending.drain(..cut).collect();
                content.push_str(&out);
                if *alive {
                    *alive = on_delta(Delta::Content(&out));
                }
            }
        };
        loop {
            let ev = erx.recv().map_err(|_| "model worker stopped")?;
            match ev {
                Ev::Toks(t) => {
                    toks.extend_from_slice(&t);
                    let end = if toks.last().is_some_and(|x| self.stops.contains(x)) { toks.len() - 1 } else { toks.len() };
                    let text = self.tok.decode(&toks[..end]);
                    // hold back an incomplete UTF-8 sequence (decoded as U+FFFD)
                    let mut safe = text.len();
                    if text.ends_with('\u{FFFD}') {
                        safe = text.trim_end_matches('\u{FFFD}').len();
                    }
                    if safe > emitted && text.is_char_boundary(emitted) {
                        let pieces = split.feed(&text[emitted..safe]);
                        emitted = safe;
                        emit(pieces, false, &mut content, &mut reasoning, &mut pending, &mut stop_hit, &mut alive);
                    }
                    if stop_hit || !alive {
                        finish = "stop".into();
                        break; // dropping the receiver stops the worker at its next chunk
                    }
                }
                Ev::Done { finished } => {
                    if finished {
                        finish = "stop".into();
                    }
                    break;
                }
                Ev::Err(e) => return Err(e),
            }
        }
        if !stop_hit {
            let pieces = split.finish();
            emit(pieces, true, &mut content, &mut reasoning, &mut pending, &mut stop_hit, &mut alive);
        }
        let reasoning = if enabled && !reasoning.trim().is_empty() { Some(reasoning.trim_matches('\n').to_string()) } else { None };
        Ok(ChatResult { content, reasoning, prompt_tokens: prompt_ids.len(), completion_tokens: toks.len(), finish_reason: finish })
    }
}

fn build_chat_prompt(
    req: &ChatRequest,
    system: Option<&str>,
    rag: Option<&RagIndex>,
    rag_top_k: usize,
    tmpl: &ChatTemplate,
    default_think: bool,
) -> String {
    let mut msgs: Vec<Msg> = req
        .messages
        .iter()
        .map(|m| {
            let mut content = m.content.clone();
            if m.role == "assistant" && !m.tool_calls.is_empty() {
                for tc in &m.tool_calls {
                    if !content.is_empty() {
                        content.push('\n');
                    }
                    let args_val = if helium_core::json::parse_json(&tc.arguments).is_ok() {
                        tc.arguments.clone()
                    } else {
                        format!(
                            "\"{}\"",
                            tc.arguments.replace('\\', "\\\\").replace('"', "\\\"")
                        )
                    };
                    content.push_str(&format!(
                        "<tool_call>\n{{\"name\": \"{}\", \"arguments\": {}}}\n</tool_call>",
                        tc.name.replace('\\', "\\\\").replace('"', "\\\""),
                        args_val
                    ));
                }
            }
            Msg { role: m.role.clone(), content, reasoning: m.reasoning.clone() }
        })
        .collect();
    if let Some(s) = system {
        if msgs.first().is_none_or(|m| m.role != "system") {
            msgs.insert(0, Msg::new("system", s));
        }
    }
    if !req.tools.is_empty() {
        let tools_block = render_tools_system_block(&req.tools);
        if !tools_block.is_empty() {
            if let Some(sys) = msgs.first_mut().filter(|m| m.role == "system") {
                if !sys.content.is_empty() {
                    sys.content.push_str("\n\n");
                }
                sys.content.push_str(&tools_block);
            } else {
                msgs.insert(0, Msg::new("system", &tools_block));
            }
        }
    }
    if let Some(guidance) = req.response_format.prompt_guidance() {
        if let Some(sys) = msgs.first_mut().filter(|m| m.role == "system") {
            if !sys.content.is_empty() {
                sys.content.push_str("\n\n");
            }
            sys.content.push_str(&guidance);
        } else {
            msgs.insert(0, Msg::new("system", &guidance));
        }
    }
    augment_with_rag(&mut msgs, rag, rag_top_k, 1500);
    let think = if matches!(req.response_format, ResponseFormat::Text) {
        req.enable_thinking.unwrap_or(default_think)
    } else {
        false
    };
    tmpl.prompt(&msgs, think)
}

impl ChatEngine for MoeChat {
    fn model_id(&self) -> String {
        self.model_id.clone()
    }
    fn health_fields(&self) -> String {
        let hits = self.prefix_stats.hits.load(Ordering::Relaxed);
        let misses = self.prefix_stats.misses.load(Ordering::Relaxed);
        let saved = self.prefix_stats.saved_prefill_tokens.load(Ordering::Relaxed);
        format!(
            "\"backend\":\"{}\",\"family\":\"qwen3_moe\",\"max_context\":{},\"prefix_cache_hits\":{},\"prefix_cache_misses\":{},\"saved_prefill_tokens\":{}",
            self.backend, self.max_ctx, hits, misses, saved
        )
    }
    fn chat(&self, req: &ChatRequest, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        let prompt = build_chat_prompt(req, self.system.as_deref(), self.rag.as_ref(), self.rag_top_k, &self.tmpl, self.default_think);
        let ids = self.tok.encode(&prompt);
        let constrained = !matches!(req.response_format, ResponseFormat::Text);
        let enabled = !constrained && self.tmpl.mode != ThinkMode::Off;
        let think = if constrained { None } else { Some((self.tmpl.starts_in_think(), enabled)) };
        self.run(ids, &req.params, think, req.response_format.clone(), on_delta)
    }
    fn complete(&self, prompt: &str, params: &GenParams, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        self.run(self.tok.encode(prompt), params, None, ResponseFormat::Text, on_delta)
    }
}

struct DsQuantReq {
    prompt: Vec<u32>,
    max_new: usize,
    sampler: SamplerConfig,
    seed: u64,
    stops: Vec<u32>,
    response_format: ResponseFormat,
    vocab: Vec<String>,
    tx: Sender<Result<Option<u32>, String>>,
}

/// Thread-safe handle to a worker thread owning a quantized DeepSeek-V3 or DeepSeek-V4 `Backend` runner.
pub struct DsQuantHandle {
    tx: Mutex<Sender<DsQuantReq>>,
    vocab_size: usize,
    model_type: String,
    kv_compression: f64,
    max_pos: usize,
}

impl DsQuantHandle {
    pub fn spawn_v3(path: std::path::PathBuf) -> Result<Self, String> {
        let (rtx, rrx) = channel();
        let (jtx, jrx) = channel::<DsQuantReq>();
        std::thread::spawn(move || {
            let mut runner = match DeepSeekV3BackendRunner::load_hsfq(HostBackend::new(1), &path) {
                Ok(r) => {
                    let _ = rtx.send(Ok((
                        r.cfg.vocab_size,
                        r.cfg.model_type.clone(),
                        r.cfg.kv_compression_ratio(),
                        r.cfg.max_position_embeddings,
                    )));
                    r
                }
                Err(e) => {
                    let _ = rtx.send(Err(e));
                    return;
                }
            };
            while let Ok(req) = jrx.recv() {
                let constraint_cell = std::cell::RefCell::new(JsonConstraint::from_response_format(&req.response_format));
                let vocab = &req.vocab;
                let mut mask_fn = |logits: &mut [f32]| {
                    if let Some(ref c) = *constraint_cell.borrow() {
                        c.mask_logits(vocab, logits);
                    }
                };
                let on_logits: Option<&mut dyn FnMut(&mut [f32])> = if !vocab.is_empty() { Some(&mut mask_fn) } else { None };
                let mut done_delim = false;
                let res = runner.generate_with_sampler(&req.prompt, req.max_new, &req.sampler, req.seed, &req.stops, on_logits, |tok| {
                    if done_delim {
                        return;
                    }
                    if let Some(ref mut c) = *constraint_cell.borrow_mut() {
                        if let Some(ts) = vocab.get(tok as usize) {
                            c.advance(ts);
                        }
                        if c.is_finished_delimited() {
                            done_delim = true;
                        }
                    }
                    let _ = req.tx.send(Ok(Some(tok)));
                });
                match res {
                    Ok(_) => { let _ = req.tx.send(Ok(None)); }
                    Err(e) => { let _ = req.tx.send(Err(e)); }
                }
            }
        });
        let (vocab_size, model_type, kv_compression, max_pos) = rrx.recv().map_err(|_| "deepseek-v3 worker exited")??;
        Ok(Self { tx: Mutex::new(jtx), vocab_size, model_type, kv_compression, max_pos })
    }

    pub fn spawn_v4(path: std::path::PathBuf) -> Result<Self, String> {
        let (rtx, rrx) = channel();
        let (jtx, jrx) = channel::<DsQuantReq>();
        std::thread::spawn(move || {
            let mut runner = match DeepSeekV4BackendRunner::load_hsfq(HostBackend::new(1), &path) {
                Ok(r) => {
                    let _ = rtx.send(Ok((
                        r.cfg.vocab_size,
                        r.cfg.model_type.clone(),
                        r.cfg.kv_compression_ratio(),
                        r.cfg.max_position_embeddings,
                    )));
                    r
                }
                Err(e) => {
                    let _ = rtx.send(Err(e));
                    return;
                }
            };
            while let Ok(req) = jrx.recv() {
                let constraint_cell = std::cell::RefCell::new(JsonConstraint::from_response_format(&req.response_format));
                let vocab = &req.vocab;
                let mut mask_fn = |logits: &mut [f32]| {
                    if let Some(ref c) = *constraint_cell.borrow() {
                        c.mask_logits(vocab, logits);
                    }
                };
                let on_logits: Option<&mut dyn FnMut(&mut [f32])> = if !vocab.is_empty() { Some(&mut mask_fn) } else { None };
                let mut done_delim = false;
                let res = runner.generate_with_sampler(&req.prompt, req.max_new, &req.sampler, req.seed, &req.stops, on_logits, |tok| {
                    if done_delim {
                        return;
                    }
                    if let Some(ref mut c) = *constraint_cell.borrow_mut() {
                        if let Some(ts) = vocab.get(tok as usize) {
                            c.advance(ts);
                        }
                        if c.is_finished_delimited() {
                            done_delim = true;
                        }
                    }
                    let _ = req.tx.send(Ok(Some(tok)));
                });
                match res {
                    Ok(_) => { let _ = req.tx.send(Ok(None)); }
                    Err(e) => { let _ = req.tx.send(Err(e)); }
                }
            }
        });
        let (vocab_size, model_type, kv_compression, max_pos) = rrx.recv().map_err(|_| "deepseek-v4 worker exited")??;
        Ok(Self { tx: Mutex::new(jtx), vocab_size, model_type, kv_compression, max_pos })
    }

    #[allow(clippy::too_many_arguments)]
    fn generate(
        &self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stops: &[u32],
        response_format: &ResponseFormat,
        vocab: &[String],
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>, String> {
        let (tx, rx) = channel();
        self.tx
            .lock()
            .map_err(|_| "deepseek worker lock poisoned")?
            .send(DsQuantReq {
                prompt: prompt.to_vec(),
                max_new,
                sampler: sampler.clone(),
                seed,
                stops: stops.to_vec(),
                response_format: response_format.clone(),
                vocab: vocab.to_vec(),
                tx,
            })
            .map_err(|_| "deepseek worker stopped")?;
        let mut out = Vec::new();
        while let Ok(msg) = rx.recv() {
            match msg? {
                Some(tok) => {
                    out.push(tok);
                    on_token(tok);
                }
                None => break,
            }
        }
        Ok(out)
    }
}

/// DeepSeek model backend for HTTP serving (V2/V3/V4, FP32 HF dir or quantized `.hsfq`).
pub enum DeepSeekServeModel {
    V3Fp32(DeepSeekV3Model),
    V4Fp32(DeepSeekV4Model),
    Quant(DsQuantHandle),
}

impl DeepSeekServeModel {
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::V3Fp32(m) => m.cfg.vocab_size,
            Self::V4Fp32(m) => m.cfg.vocab_size,
            Self::Quant(q) => q.vocab_size,
        }
    }

    pub fn model_type(&self) -> String {
        match self {
            Self::V3Fp32(m) => m.cfg.model_type.clone(),
            Self::V4Fp32(m) => m.cfg.model_type.clone(),
            Self::Quant(q) => q.model_type.clone(),
        }
    }

    pub fn kv_compression_ratio(&self) -> f64 {
        match self {
            Self::V3Fp32(m) => m.cfg.kv_compression_ratio(),
            Self::V4Fp32(m) => m.cfg.kv_compression_ratio(),
            Self::Quant(q) => q.kv_compression,
        }
    }

    pub fn max_position_embeddings(&self) -> usize {
        match self {
            Self::V3Fp32(m) => m.cfg.max_position_embeddings,
            Self::V4Fp32(m) => m.cfg.max_position_embeddings,
            Self::Quant(q) => q.max_pos,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_format(
        &self,
        prompt: &[u32],
        max_new: usize,
        sampler: &SamplerConfig,
        seed: u64,
        stops: &[u32],
        response_format: &ResponseFormat,
        vocab: &[String],
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>, String> {
        match self {
            Self::Quant(q) => q.generate(prompt, max_new, sampler, seed, stops, response_format, vocab, on_token),
            Self::V3Fp32(_) | Self::V4Fp32(_) => {
                let constraint_cell = std::cell::RefCell::new(JsonConstraint::from_response_format(response_format));
                let mut mask_fn = |logits: &mut [f32]| {
                    if let Some(ref c) = *constraint_cell.borrow() {
                        c.mask_logits(vocab, logits);
                    }
                };
                let on_logits: Option<&mut dyn FnMut(&mut [f32])> = if !vocab.is_empty() { Some(&mut mask_fn) } else { None };
                let mut done_delim = false;
                let mut cb = |tok: u32| {
                    if done_delim {
                        return;
                    }
                    if let Some(ref mut c) = *constraint_cell.borrow_mut() {
                        if let Some(ts) = vocab.get(tok as usize) {
                            c.advance(ts);
                        }
                        if c.is_finished_delimited() {
                            done_delim = true;
                        }
                    }
                    on_token(tok);
                };
                match self {
                    Self::V3Fp32(m) => m.generate_with_sampler_constrained(prompt, max_new, sampler, seed, stops, on_logits, &mut cb),
                    Self::V4Fp32(m) => m.generate_with_sampler(prompt, max_new, sampler, seed, stops, on_logits, &mut cb),
                    Self::Quant(_) => unreachable!(),
                }
            }
        }
    }
}

/// HTTP-side handle implementing [`ChatEngine`] for DeepSeek-V2 / V3 / V4 models (HF dir or `.hsfq`).
pub struct DeepSeekChat {
    pub model: DeepSeekServeModel,
    pub tok: MoeTokenizer,
    pub tmpl: ChatTemplate,
    pub stops: Vec<i32>,
    pub model_id: String,
    pub max_ctx: usize,
    pub default_think: bool,
    pub rag: Option<RagIndex>,
    pub rag_top_k: usize,
    pub system: Option<String>,
}

impl DeepSeekChat {
    fn run(
        &self,
        prompt_ids: Vec<i32>,
        p: &GenParams,
        think: Option<(bool, bool)>,
        response_format: &ResponseFormat,
        on_delta: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<ChatResult, String> {
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt_ids.len() >= self.max_ctx {
            return Err(format!(
                "prompt has {} tokens; context limit is {}",
                prompt_ids.len(),
                self.max_ctx
            ));
        }
        let vocab_sz = self.model.vocab_size();
        let vocab = vocab_sz as i32;
        if let Some(&bad) = prompt_ids.iter().find(|&&t| t < 0 || t >= vocab) {
            return Err(format!("prompt token {bad} out of range (vocab {vocab})"));
        }
        let max_new = p.max_tokens.max(1).min(self.max_ctx - prompt_ids.len());
        let sampler = SamplerConfig {
            temperature: p.temperature,
            top_k: p.top_k,
            top_p: p.top_p,
            min_p: 0.0,
            repetition_penalty: 1.0,
        };
        let prompt_u32: Vec<u32> = prompt_ids.iter().map(|&t| t as u32).collect();
        let stops_u32: Vec<u32> = self.stops.iter().filter_map(|&t| u32::try_from(t).ok()).collect();

        let (starts_in, enabled) = think.unwrap_or((false, false));
        let mut split = ThinkSplitter::new(starts_in, enabled);
        let mut toks: Vec<i32> = Vec::new();
        let mut emitted = 0usize;
        let (mut content, mut reasoning) = (String::new(), String::new());
        let hold = p.stop.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut pending = String::new();
        let mut alive = true;
        let mut stop_hit = false;
        let mut finished_by_stop_tok = false;

        let mut emit = |pieces: Vec<(bool, String)>,
                        flush: bool,
                        content: &mut String,
                        reasoning: &mut String,
                        pending: &mut String,
                        stop_hit: &mut bool,
                        alive: &mut bool| {
            for (is_r, t) in pieces {
                if is_r {
                    reasoning.push_str(&t);
                    if *alive {
                        *alive = on_delta(Delta::Reasoning(&t));
                    }
                } else {
                    pending.push_str(&t);
                }
            }
            if let Some(pos) = p.stop.iter().filter_map(|s| pending.find(s.as_str())).min() {
                pending.truncate(pos);
                *stop_hit = true;
            }
            let keep = if *stop_hit || flush { 0 } else { hold.saturating_sub(1) };
            let mut cut = pending.len().saturating_sub(keep);
            while cut > 0 && !pending.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut > 0 {
                let out: String = pending.drain(..cut).collect();
                content.push_str(&out);
                if *alive {
                    *alive = on_delta(Delta::Content(&out));
                }
            }
        };

        let vocab_table = if !matches!(response_format, ResponseFormat::Text) {
            build_vocab_table(&self.tok, vocab_sz)
        } else {
            Vec::new()
        };

        self.model.generate_with_format(&prompt_u32, max_new, &sampler, p.seed, &stops_u32, response_format, &vocab_table, |tok| {
            if stop_hit || !alive {
                return;
            }
            let ti = tok as i32;
            toks.push(ti);
            if self.stops.contains(&ti) {
                finished_by_stop_tok = true;
                return;
            }
            let text = self.tok.decode(&toks);
            let mut safe = text.len();
            if text.ends_with('\u{FFFD}') {
                safe = text.trim_end_matches('\u{FFFD}').len();
            }
            if safe > emitted && text.is_char_boundary(emitted) {
                let pieces = split.feed(&text[emitted..safe]);
                emitted = safe;
                emit(pieces, false, &mut content, &mut reasoning, &mut pending, &mut stop_hit, &mut alive);
            }
        })?;

        if !stop_hit {
            let pieces = split.finish();
            emit(pieces, true, &mut content, &mut reasoning, &mut pending, &mut stop_hit, &mut alive);
        }
        let finish = if finished_by_stop_tok || stop_hit || !alive {
            "stop".to_string()
        } else {
            "length".to_string()
        };
        let reasoning = if enabled && !reasoning.trim().is_empty() {
            Some(reasoning.trim_matches('\n').to_string())
        } else {
            None
        };
        Ok(ChatResult {
            content,
            reasoning,
            prompt_tokens: prompt_ids.len(),
            completion_tokens: toks.len(),
            finish_reason: finish,
        })
    }
}

impl ChatEngine for DeepSeekChat {
    fn model_id(&self) -> String {
        self.model_id.clone()
    }
    fn health_fields(&self) -> String {
        format!(
            "\"backend\":\"cpu\",\"family\":\"{}\",\"max_context\":{},\"mla_kv_compression\":{:.2}",
            self.model.model_type(),
            self.max_ctx,
            self.model.kv_compression_ratio()
        )
    }
    fn chat(&self, req: &ChatRequest, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        let prompt = build_chat_prompt(req, self.system.as_deref(), self.rag.as_ref(), self.rag_top_k, &self.tmpl, self.default_think);
        let ids = self.tok.encode(&prompt);
        let constrained = !matches!(req.response_format, ResponseFormat::Text);
        let enabled = !constrained && self.tmpl.mode != ThinkMode::Off;
        let think = if constrained { None } else { Some((self.tmpl.starts_in_think(), enabled)) };
        self.run(ids, &req.params, think, &req.response_format, on_delta)
    }
    fn complete(&self, prompt: &str, params: &GenParams, on_delta: &mut dyn FnMut(Delta) -> bool) -> Result<ChatResult, String> {
        self.run(self.tok.encode(prompt), params, None, &ResponseFormat::Text, on_delta)
    }
}
